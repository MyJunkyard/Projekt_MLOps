"""Unit tests for the challenger → champion promotion (training/promote.py).

The registry is a mocked ``MlflowClient``; scoring is patched
(``score_on_window``) to return synthetic long-format predictions, so the
gate, the alias moves and the promotion run are tested without MLflow or a
superset.
"""

from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
import pytest
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import INVALID_PARAMETER_VALUE

from src.common.errors import TrackingUnavailableError
from src.config.models import PromotionConfig
from src.training import promote
from src.training.promote import (
    CHALLENGER_PREDICTIONS,
    CHAMPION_PREDICTIONS,
    PromotionDecision,
    apply_promotion,
    decide,
    gate,
    log_promotion_run,
)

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


def _version(version: str, run_id: str, tags: dict | None = None):
    return SimpleNamespace(version=version, run_id=run_id, tags=tags or {})


def _client(challenger=None, champion=None):
    """A mocked client whose aliases resolve to the given versions."""
    client = mock.MagicMock()
    aliases = {"challenger": challenger, "champion": champion}

    def by_alias(name, alias):
        version = aliases.get(alias)
        if version is None:
            raise MlflowException(
                f"Registered model alias {alias} not found.",
                error_code=INVALID_PARAMETER_VALUE,
            )
        return version

    client.get_model_version_by_alias.side_effect = by_alias
    return client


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
        client = _client(challenger=_version("3", "run-c"))
        decision, predictions = decide(sample_config, client, "xgboost")
        assert decision.promote is True
        assert "bootstrap" in decision.reason
        assert predictions is None
        scored.mock.assert_not_called()

    def test_no_challenger_raises(self, sample_config, scored):
        """Negative: nothing to promote -> actionable error."""
        with pytest.raises(ValueError, match="make train"):
            decide(sample_config, _client(), "xgboost")

    def test_registry_outage_never_bootstraps(self, sample_config, scored):
        """Negative: a failed champion lookup is an error, not "no champion".

        Otherwise an outage between the two lookups would promote the
        challenger without the gate.
        """
        client = _client(challenger=_version("3", "run-c"))
        challenger_lookup = client.get_model_version_by_alias.side_effect

        def by_alias(name, alias):
            if alias == "champion":
                raise MlflowException("API request to http://mlflow:5000 failed")
            return challenger_lookup(name, alias)

        client.get_model_version_by_alias.side_effect = by_alias
        with pytest.raises(TrackingUnavailableError):
            decide(sample_config, client, "xgboost")
        client.set_registered_model_alias.assert_not_called()
        scored.mock.assert_not_called()

    def test_baseline_model_type_refused(self, sample_config, scored):
        """Negative: baselines are never candidates."""
        client = _client(challenger=_version("1", "run-b"))
        with pytest.raises(ValueError, match="Baselines"):
            decide(sample_config, client, "baseline_persistence")

    def test_baseline_tagged_version_refused(self, sample_config, scored):
        """Negative: a version tagged is_baseline is refused too."""
        client = _client(
            challenger=_version("1", "run-b", {"is_baseline": "true"})
        )
        with pytest.raises(ValueError, match="Baselines"):
            decide(sample_config, client, "xgboost")

    def test_same_version_is_a_no_op(self, sample_config, scored):
        """Negative: challenger == champion -> keep, nothing scored."""
        version = _version("4", "run-x")
        decision, predictions = decide(
            sample_config, _client(challenger=version, champion=version), "xgboost"
        )
        assert decision.promote is False and predictions is None
        scored.mock.assert_not_called()

    def test_better_challenger_promoted(self, sample_config, scored):
        """Positive: a clearly better challenger passes the gate."""
        scored.set(challenger_err=5.0, champion_err=10.0)
        client = _client(
            challenger=_version("5", "run-new"), champion=_version("4", "run-old")
        )
        decision, predictions = decide(sample_config, client, "xgboost")
        assert decision.promote is True
        assert decision.mae_challenger < decision.mae_champion
        assert decision.dm_mode == "trajectory"
        assert decision.n_pairs == N_ORIGINS
        assert predictions is scored.frames
        scored.mock.assert_called_once_with(sample_config, "run-new", "run-old")

    def test_worse_challenger_kept(self, sample_config, scored):
        """Negative: a worse challenger keeps the champion."""
        scored.set(challenger_err=12.0, champion_err=10.0)
        client = _client(
            challenger=_version("5", "run-new"), champion=_version("4", "run-old")
        )
        decision, _ = decide(sample_config, client, "xgboost")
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
        client = _client(
            challenger=_version("5", "run-new"), champion=_version("4", "run-old")
        )
        decision, _ = decide(sample_config, client, "xgboost")
        assert decision.dm_mode == "one_step"
        assert decision.n_pairs == N_ORIGINS * HORIZON


def _decision(promote_: bool, champion: str | None = "4") -> PromotionDecision:
    return PromotionDecision(
        model_type="xgboost",
        challenger_version="5",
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
        client = mock.MagicMock()
        apply_promotion(sample_config, client, _decision(True))
        client.set_registered_model_alias.assert_called_once_with(
            name="xgboost", alias="champion", version="5"
        )
        tags = {c.args[1:3] for c in client.set_model_version_tag.call_args_list}
        assert {("5", "promoted"), ("5", "promoted_at"), ("4", "retired_at")} <= tags
        client.set_tag.assert_called_once_with("run-new", "promoted", "true")

    def test_bootstrap_retires_nothing(self, sample_config):
        """Negative: without an old champion nothing is retired."""
        client = mock.MagicMock()
        apply_promotion(sample_config, client, _decision(True, champion=None))
        tags = {c.args[2] for c in client.set_model_version_tag.call_args_list}
        assert "retired_at" not in tags


class TestLogPromotionRun:
    """The promotion run records the decision."""

    @mock.patch("src.training.promote.log_predictions_artifact")
    @mock.patch("src.training.promote.mlflow")
    def test_logged(self, mock_mlflow, mock_log_preds, sample_config):
        """Positive: tags, params, metrics and both prediction sets."""
        mock_mlflow.start_run.return_value.__enter__.return_value.info.run_id = "p1"
        frames = (_trajectories(1.0), _trajectories(2.0))
        run_id = log_promotion_run(sample_config, _decision(True), frames)

        assert run_id == "p1"
        tags = mock_mlflow.set_tags.call_args.args[0]
        assert tags["kind"] == "promotion" and tags["decision"] == "promote"
        params = mock_mlflow.log_params.call_args.args[0]
        assert params["challenger_version"] == "5"
        assert params["champion_version"] == "4"
        metrics = mock_mlflow.log_metrics.call_args.args[0]
        assert metrics["dm_pvalue"] == 0.04 and metrics["mae_champion"] == 10.0
        mock_mlflow.log_metric.assert_called_once_with("promoted", 1.0)
        names = [c.args[1] for c in mock_log_preds.call_args_list]
        assert names == [CHALLENGER_PREDICTIONS, CHAMPION_PREDICTIONS]

    @mock.patch("src.training.promote.log_predictions_artifact")
    @mock.patch("src.training.promote.mlflow")
    def test_bootstrap_has_no_predictions(
        self, mock_mlflow, mock_log_preds, sample_config
    ):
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
        log_promotion_run(sample_config, decision, None)
        assert mock_mlflow.log_metrics.call_args.args[0] == {}
        mock_log_preds.assert_not_called()


class TestMain:
    """End-to-end command flow with a mocked registry."""

    @pytest.fixture
    def env(self, monkeypatch, sample_config, scored):
        monkeypatch.setattr(promote, "load_config", lambda: sample_config)
        client = _client(
            challenger=_version("5", "run-new"), champion=_version("4", "run-old")
        )
        mlflow_mock = mock.MagicMock()
        mlflow_mock.MlflowClient.return_value = client
        mlflow_mock.start_run.return_value.__enter__.return_value.info.run_id = "p1"
        monkeypatch.setattr(promote, "mlflow", mlflow_mock)
        monkeypatch.setattr(promote, "log_predictions_artifact", mock.MagicMock())
        return SimpleNamespace(client=client, mlflow=mlflow_mock, scored=scored)

    def test_dry_run_moves_nothing(self, env):
        """Negative: dry run logs no run and moves no alias."""
        env.scored.set(challenger_err=5.0, champion_err=10.0)
        decision = promote.main(dry_run=True)
        assert decision.promote is True
        env.client.set_registered_model_alias.assert_not_called()
        env.client.set_model_version_tag.assert_not_called()
        env.mlflow.start_run.assert_not_called()

    def test_promotes_and_logs(self, env):
        """Positive: a passing challenger is promoted and the run logged."""
        env.scored.set(challenger_err=5.0, champion_err=10.0)
        promote.main()
        env.mlflow.start_run.assert_called_once()
        env.client.set_registered_model_alias.assert_called_once_with(
            name="xgboost", alias="champion", version="5"
        )

    def test_keep_logs_but_moves_nothing(self, env):
        """Negative: a failing challenger is logged, the champion stays."""
        env.scored.set(challenger_err=12.0, champion_err=10.0)
        decision = promote.main(model_type="xgboost")
        assert decision.promote is False
        env.mlflow.start_run.assert_called_once()
        env.client.set_registered_model_alias.assert_not_called()

    def test_already_champion_logs_nothing(self, env, monkeypatch):
        """Negative: re-running after a promotion leaves no run behind."""
        version = _version("5", "run-new")
        client = _client(challenger=version, champion=version)
        env.mlflow.MlflowClient.return_value = client
        promote.main()
        env.mlflow.start_run.assert_not_called()
        client.set_registered_model_alias.assert_not_called()
