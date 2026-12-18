"""Unit tests for the challenger → champion promotion (promotion/main.py).

The registry is an in-memory ``FakeTracker``; scoring is patched
(``score_on_window``) to return synthetic long-format predictions, so the
gate, the alias moves and the promotion run are tested without MLflow or a
superset.
"""

from unittest import mock

import numpy as np
import pandas as pd
import pytest

from src.common.errors import TrackingUnavailableError
from src.config.models import PromotionConfig
from src.promotion import main as promote
from src.promotion.main import (
    CHALLENGER_PREDICTIONS,
    CHAMPION_PREDICTIONS,
    PromotionDecision,
    apply_promotion,
    decide,
    gate,
    log_promotion_run,
)
from tests.fakes.tracker import FakeTracker

HORIZON = 24
N_ORIGINS = 28


def _trajectories(error: float, noise: float = 1.0, seed: int = 0) -> pd.DataFrame:
    """Long-format predictions with absolute errors around ``error``."""
    rng = np.random.default_rng(seed)
    origins = pd.date_range("2026-11-01 11:00", periods=N_ORIGINS, freq="D", tz="UTC")
    rows = []
    for origin in origins:
        for step in range(1, HORIZON + 1):
            timestamp = origin + pd.Timedelta(hours=12 + step)
            y_true = 100.0 + step
            err = error + rng.normal(0.0, noise)
            rows.append(
                {
                    "origin_timestamp": origin,
                    "horizon_step": step,
                    "lead": 0,
                    "timestamp": timestamp,
                    "delivery_date": (origin + pd.Timedelta(days=1)).date(),
                    "y_true": y_true,
                    "y_pred": y_true + err,
                }
            )
    return pd.DataFrame(rows)


def _registry(
    name: str = "xgboost",
    *,
    champion: bool = True,
    challenger: bool = True,
    same: bool = False,
    challenger_tags: dict | None = None,
    **kwargs,
) -> FakeTracker:
    """A registry with champion v1 (``run-old``) and challenger v2 (``run-new``).

    ``same`` puts both aliases on v1; ``kwargs`` go to :class:`FakeTracker`.
    """
    tracker = FakeTracker(**kwargs)
    tracker.add_run("run-old")
    tracker.add_run("run-new")
    tracker.add_version(
        name,
        "run-old",
        aliases=(("champion",) if champion else ())
        + (("challenger",) if challenger and same else ()),
    )
    if not same:
        tracker.add_version(
            name,
            "run-new",
            tags=challenger_tags,
            aliases=("challenger",) if challenger else (),
        )
    return tracker


@pytest.fixture
def scored(monkeypatch):
    """Patch scoring; ``scored.set(challenger_err, champion_err)`` sets errors."""

    class _Scored:
        frames: tuple[pd.DataFrame, pd.DataFrame] | None = None

        def set(self, challenger_err, champion_err, noise=1.0):
            self.frames = (
                _trajectories(challenger_err, noise, seed=1),
                _trajectories(champion_err, noise, seed=2),
            )

    state = _Scored()
    patched = mock.MagicMock(side_effect=lambda *a, **k: state.frames)
    monkeypatch.setattr(promote, "score_on_window", patched)
    state.mock = patched
    return state


class TestGate:
    """The promotion rule as a truth table."""

    policy = PromotionConfig()

    def test_lower_mae_insignificant_dm_promotes(self):
        """Positive: lower MAE and no significant difference -> promote."""
        assert gate(9.9, 10.0, -0.5, 0.6, self.policy)[0] is True

    def test_lower_mae_significantly_better_promotes(self):
        """Positive: significantly better is promoted."""
        assert gate(8.0, 10.0, -4.0, 0.001, self.policy)[0] is True

    def test_higher_mae_keeps(self):
        """Negative: a higher MAE keeps the champion."""
        promote_, reason = gate(10.5, 10.0, 0.5, 0.6, self.policy)
        assert promote_ is False and "not lower" in reason

    def test_equal_mae_keeps(self):
        """Negative: a tie keeps the champion."""
        assert gate(10.0, 10.0, 0.0, 1.0, self.policy)[0] is False

    def test_significantly_worse_keeps_without_mae_rule(self):
        """Negative: significantly worse is kept even without the MAE rule."""
        policy = PromotionConfig(require_lower_mae=False)
        promote_, reason = gate(10.5, 10.0, 3.0, 0.01, policy)
        assert promote_ is False and "significantly worse" in reason

    def test_insignificantly_worse_promotes_without_mae_rule(self):
        """Positive: without the MAE rule, only significance blocks."""
        policy = PromotionConfig(require_lower_mae=False)
        assert gate(10.1, 10.0, 0.5, 0.6, policy)[0] is True

    def test_alpha_from_policy(self):
        """Positive: the p-value is compared with ``dm_alpha``."""
        policy = PromotionConfig(require_lower_mae=False, dm_alpha=0.01)
        assert gate(10.5, 10.0, 2.0, 0.03, policy)[0] is True


class TestScoreOnWindow:
    """Both runs are scored on the challenger's split."""

    def test_champion_scored_on_challenger_window(self, monkeypatch, sample_config):
        """Positive: the challenger run's split is used for both runs."""
        window = sample_config.data.model_copy(update={"test_end": None})
        monkeypatch.setattr(promote, "open_superset", lambda cfg: ("frame", "schema"))
        get_split = mock.MagicMock(return_value=window)
        monkeypatch.setattr(promote, "get_run_split", get_split)
        score = mock.MagicMock(side_effect=lambda cfg, f, s, run_id: run_id)
        monkeypatch.setattr(promote, "score_run_predictions", score)

        result = promote.score_on_window(sample_config, "run-new", "run-old")

        assert result == ("run-new", "run-old")
        get_split.assert_called_once_with(sample_config, "run-new", "frame")
        assert all(c.args[0].data is window for c in score.call_args_list)


class TestDecide:
    """Alias resolution and scoring around the gate."""

    def test_no_champion_bootstraps(self, sample_config, scored):
        """Positive: without a champion the challenger is promoted unscored."""
        tracker = _registry(champion=False)
        decision, predictions = decide(sample_config, tracker, "xgboost")
        assert decision.promote is True
        assert "bootstrap" in decision.reason
        assert predictions is None
        scored.mock.assert_not_called()

    def test_no_challenger_raises(self, sample_config, scored):
        """Negative: nothing to promote -> actionable error."""
        with pytest.raises(ValueError, match="make train"):
            decide(sample_config, _registry(challenger=False), "xgboost")

    def test_registry_outage_never_bootstraps(self, sample_config, scored):
        """Negative: a failed champion lookup is an error, not "no champion".

        Otherwise an outage between the two lookups would promote the
        challenger without the gate.
        """
        tracker = _registry(
            champion=False, unreachable_aliases=frozenset({"champion"})
        )
        with pytest.raises(TrackingUnavailableError):
            decide(sample_config, tracker, "xgboost")
        assert ("xgboost", "champion") not in tracker.aliases
        scored.mock.assert_not_called()

    def test_baseline_model_type_refused(self, sample_config, scored):
        """Negative: baselines are never candidates."""
        tracker = _registry("baseline_persistence", champion=False)
        with pytest.raises(ValueError, match="Baselines"):
            decide(sample_config, tracker, "baseline_persistence")

    def test_baseline_tagged_version_refused(self, sample_config, scored):
        """Negative: a version tagged is_baseline is refused too."""
        tracker = _registry(champion=False, challenger_tags={"is_baseline": "true"})
        with pytest.raises(ValueError, match="Baselines"):
            decide(sample_config, tracker, "xgboost")

    def test_same_version_is_a_no_op(self, sample_config, scored):
        """Negative: challenger == champion -> keep, nothing scored."""
        decision, predictions = decide(
            sample_config, _registry(same=True), "xgboost"
        )
        assert decision.promote is False and predictions is None
        scored.mock.assert_not_called()

    def test_better_challenger_promoted(self, sample_config, scored):
        """Positive: a clearly better challenger passes the gate."""
        scored.set(challenger_err=5.0, champion_err=10.0)
        decision, predictions = decide(sample_config, _registry(), "xgboost")
        assert decision.promote is True
        assert decision.mae_challenger < decision.mae_champion
        assert decision.dm_mode == "trajectory"
        assert decision.n_pairs == N_ORIGINS
        assert predictions is scored.frames
        scored.mock.assert_called_once_with(sample_config, "run-new", "run-old")

    def test_worse_challenger_kept(self, sample_config, scored):
        """Negative: a worse challenger keeps the champion."""
        scored.set(challenger_err=12.0, champion_err=10.0)
        decision, _ = decide(sample_config, _registry(), "xgboost")
        assert decision.promote is False
        assert decision.dm_statistic > 0

    def test_single_step_falls_back_to_one_step(self, sample_config, scored):
        """Positive: no comparable trajectory -> one_step comparison."""
        scored.set(challenger_err=5.0, champion_err=10.0)
        challenger, champion = scored.frames
        scored.frames = (
            challenger,
            champion.drop(columns=["origin_timestamp", "horizon_step", "lead"]),
        )
        decision, _ = decide(sample_config, _registry(), "xgboost")
        assert decision.dm_mode == "one_step"
        assert decision.n_pairs == N_ORIGINS * HORIZON


def _decision(promote_: bool, champion: str | None = "1") -> PromotionDecision:
    return PromotionDecision(
        model_type="xgboost",
        challenger_version="2",
        challenger_run_id="run-new",
        champion_version=champion,
        champion_run_id=None if champion is None else "run-old",
        promote=promote_,
        reason="test",
        mae_challenger=9.0,
        mae_champion=10.0,
        dm_statistic=-2.0,
        dm_p_value=0.04,
        dm_mode="trajectory",
        n_pairs=28,
    )


class TestApplyPromotion:
    """Alias move and version tags."""

    def test_moves_champion_and_tags(self, sample_config):
        """Positive: champion -> challenger version; old champion retired."""
        tracker = _registry()
        apply_promotion(sample_config, tracker, _decision(True))
        assert tracker.aliases[("xgboost", "champion")] == "2"
        new, old = tracker.version("xgboost", "2"), tracker.version("xgboost", "1")
        assert new.tags["promoted"] == "true" and "promoted_at" in new.tags
        assert "retired_at" in old.tags and "promoted" not in old.tags
        assert tracker.runs["run-new"].tags == {"promoted": "true"}

    def test_bootstrap_retires_nothing(self, sample_config):
        """Negative: without an old champion nothing is retired."""
        tracker = _registry(champion=False)
        apply_promotion(sample_config, tracker, _decision(True, champion=None))
        assert not any(
            "retired_at" in version.tags for version in tracker.versions["xgboost"]
        )


class TestLogPromotionRun:
    """The promotion run records the decision."""

    def test_logged(self, sample_config):
        """Positive: tags, params, metrics and both prediction sets."""
        tracker = FakeTracker()
        frames = (_trajectories(1.0), _trajectories(2.0))
        run_id = log_promotion_run(sample_config, tracker, _decision(True), frames)

        run = tracker.run
        assert run_id == run.run_id and run.run_name == "promote-xgboost"
        assert run.tags["kind"] == "promotion" and run.tags["decision"] == "promote"
        assert run.params["challenger_version"] == "2"
        assert run.params["champion_version"] == "1"
        assert run.metrics["dm_pvalue"] == 0.04 and run.metrics["mae_champion"] == 10.0
        assert run.metrics["promoted"] == 1.0
        assert sorted(run.artifacts) == sorted(
            [CHALLENGER_PREDICTIONS, CHAMPION_PREDICTIONS]
        )
        pd.testing.assert_frame_equal(run.artifacts[CHALLENGER_PREDICTIONS], frames[0])

    def test_bootstrap_has_no_predictions(self, sample_config):
        """Negative: nothing scored -> no prediction artifacts, no None metrics."""
        decision = PromotionDecision(
            model_type="xgboost",
            challenger_version="1",
            challenger_run_id="run-c",
            champion_version=None,
            champion_run_id=None,
            promote=True,
            reason="no champion yet (bootstrap)",
        )
        tracker = FakeTracker()
        log_promotion_run(sample_config, tracker, decision, None)
        assert tracker.run.metrics == {"promoted": 1.0}
        assert tracker.run.artifacts == {}


class TestMain:
    """End-to-end command flow with an in-memory registry."""

    @pytest.fixture
    def tracker(self, monkeypatch, sample_config):
        monkeypatch.setattr(promote, "load_config", lambda: sample_config)
        return _registry()

    @staticmethod
    def _logged_runs(tracker: FakeTracker) -> list[str]:
        return [r for r in tracker.runs if r not in {"run-old", "run-new"}]

    def test_dry_run_moves_nothing(self, tracker, scored):
        """Negative: dry run logs no run and moves no alias."""
        scored.set(challenger_err=5.0, champion_err=10.0)
        decision = promote.main(dry_run=True, tracker=tracker)
        assert decision.promote is True
        assert tracker.aliases[("xgboost", "champion")] == "1"
        assert all(not v.tags for v in tracker.versions["xgboost"])
        assert self._logged_runs(tracker) == []

    def test_promotes_and_logs(self, tracker, scored):
        """Positive: a passing challenger is promoted and the run logged."""
        scored.set(challenger_err=5.0, champion_err=10.0)
        promote.main(tracker=tracker)
        assert len(self._logged_runs(tracker)) == 1
        assert tracker.aliases[("xgboost", "champion")] == "2"

    def test_keep_logs_but_moves_nothing(self, tracker, scored):
        """Negative: a failing challenger is logged, the champion stays."""
        scored.set(challenger_err=12.0, champion_err=10.0)
        decision = promote.main(model_type="xgboost", tracker=tracker)
        assert decision.promote is False
        assert len(self._logged_runs(tracker)) == 1
        assert tracker.aliases[("xgboost", "champion")] == "1"

    def test_already_champion_logs_nothing(self, monkeypatch, sample_config, scored):
        """Negative: re-running after a promotion leaves no run behind."""
        monkeypatch.setattr(promote, "load_config", lambda: sample_config)
        tracker = _registry(same=True)
        promote.main(tracker=tracker)
        assert self._logged_runs(tracker) == []
        assert tracker.aliases[("xgboost", "champion")] == "1"

    def test_default_tracker_is_the_configured_server(
        self, monkeypatch, sample_config, scored
    ):
        """Positive: without a tracker the configured MLflow server is used."""
        monkeypatch.setattr(promote, "load_config", lambda: sample_config)
        built = mock.MagicMock(return_value=_registry(same=True))
        monkeypatch.setattr(promote, "MlflowTracker", built)
        promote.main()
        built.assert_called_once_with(sample_config.mlflow)
