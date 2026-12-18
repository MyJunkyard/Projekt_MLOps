"""Unit tests for the training package.

Covers model loading, feature loading, git hash, training-run logging, params
hash and feature importances.
"""

import json
import subprocess
from datetime import date
from unittest import mock

import numpy as np
import pytest

from src.common.hashing import compute_params_hash
from src.common.selection import (
    open_superset,
    resolve_selection,
    resolve_superset_split,
)
from src.config.models import ModelConfig, SplitConfig
from src.modeling.bundle import resolve_naive_period
from src.tracking.training_runs import (
    RunRecord,
    log_feature_importances,
    log_training_run,
)
from src.training.loader import get_git_commit_hash, load_model, load_superset_features
from tests.fakes.tracker import FakeRun, FakeTracker


class TestLoadModel:
    def test_loads_dummy_regressor(self, sample_config):
        """Positive: instantiates model from fully-qualified name."""
        model, _ = load_model(sample_config.model)
        assert model.__class__.__name__ == "DummyRegressor"

    def test_loads_xgboost_regressor(self, sample_config_stage2):
        """Positive: loads xgboost.XGBRegressor from config."""
        model, _ = load_model(sample_config_stage2.model)
        assert model.__class__.__name__ == "XGBRegressor"

    def test_xgboost_params_passed(self, sample_config_stage2):
        """Positive: hyperparameters are passed to the constructor."""
        model, _ = load_model(sample_config_stage2.model)
        assert model.n_estimators == 10
        assert model.max_depth == 3
        assert model.learning_rate == 0.1

    def test_invalid_module_raises(self):
        """Negative: unknown module raises ImportError."""
        model_cfg = ModelConfig(type="no.such.module.Model", params={})
        with pytest.raises(ImportError):
            load_model(model_cfg)

    def test_invalid_class_raises(self):
        """Negative: unknown class raises AttributeError."""
        model_cfg = ModelConfig(type="sklearn.dummy.NoSuchClass", params={})
        with pytest.raises(AttributeError):
            load_model(model_cfg)

    def test_early_stopping_params_popped(self, sample_config_stage2):
        """Positive: early-stopping params are popped into FitOptions.

        early_stopping_rounds/eval_metric are popped from params and returned
        in FitOptions; remaining params reach the constructor. The input
        config's params dict is not mutated.
        """
        import copy

        params = copy.deepcopy(dict(sample_config_stage2.model.params))
        params["early_stopping_rounds"] = 50
        params["eval_metric"] = "mae"
        model_cfg = ModelConfig(type=sample_config_stage2.model.type, params=params)
        model, fit_options = load_model(model_cfg)
        # Input config is NOT mutated (load_model copies before popping).
        assert dict(model_cfg.params)["early_stopping_rounds"] == 50
        assert dict(model_cfg.params)["eval_metric"] == "mae"
        # Popped keys are returned in FitOptions.
        assert fit_options.early_stopping_rounds == 50
        assert fit_options.eval_metric == "mae"
        # Constructor received remaining params (n_estimators still present).
        assert model.n_estimators == 10
        assert model.max_depth == 3
        assert model.learning_rate == 0.1

    def test_fit_options_defaults_when_no_es_params(self, sample_config):
        """Positive: FitOptions defaults to None when no ES keys in params."""
        model, fit_options = load_model(sample_config.model)
        assert fit_options.early_stopping_rounds is None
        assert fit_options.eval_metric is None


class TestResolveNaivePeriod:
    """``resolve_naive_period``: the seasonal-naive season in origin periods.

    Pinned in isolation: the resolution-aware default and its guards.
    """

    def test_hourly_default_is_one_week(self):
        """Positive: hourly origins are days, so one week is 7."""
        assert resolve_naive_period("hourly") == 7

    def test_daily_default_is_one_week(self):
        """Positive: daily resolution defaults to 7 native steps (1 week)."""
        assert resolve_naive_period("daily") == 7

    def test_weekly_default_is_one_week(self):
        """Positive: weekly resolution defaults to 1 native step (1 week)."""
        assert resolve_naive_period("weekly") == 1

    def test_explicit_naive_period_wins_over_default(self):
        """Positive: an explicitly supplied lag overrides the resolution default."""
        assert resolve_naive_period("hourly", 24) == 24
        assert resolve_naive_period("daily", 3) == 3
        assert resolve_naive_period("weekly", 2) == 2

    def test_unknown_resolution_raises_without_explicit_period(self):
        """Negative: an unknown resolution with no explicit lag raises."""
        with pytest.raises(ValueError, match="Unknown temporal.resolution"):
            resolve_naive_period("quarterly")

    def test_unknown_resolution_is_allowed_with_explicit_period(self):
        """Positive: an unknown resolution is fine when a lag is given explicitly."""
        assert resolve_naive_period("quarterly", 5) == 5

    @pytest.mark.parametrize("bad", [0, -1, -168])
    def test_non_positive_naive_period_raises(self, bad):
        """Negative: a zero/negative lag raises."""
        with pytest.raises(ValueError, match="naive_period must be a positive int"):
            resolve_naive_period("hourly", bad)


class TestResolveSelection:
    def test_none_selects_every_feature(self, superset_dir, sample_config):
        """Positive: ``select: null`` resolves to every FEATURE-role column."""
        _, schema = open_superset(sample_config)
        names = resolve_selection(schema, None)
        assert "hour" in names
        assert "lag_1h" in names
        assert "price_eur_mwh" not in names
        assert "timestamp" not in names

    def test_explicit_columns(self, superset_dir, sample_config):
        """Positive: an explicit column list resolves to exactly those names."""
        from src.config.models import FeatureSelection

        _, schema = open_superset(sample_config)
        names = resolve_selection(schema, FeatureSelection(columns=["hour", "lag_1h"]))
        assert names == ["hour", "lag_1h"]

    def test_unknown_column_raises(self, superset_dir, sample_config):
        """Negative: a column absent from the superset is rejected."""
        from src.config.models import FeatureSelection

        _, schema = open_superset(sample_config)
        with pytest.raises(ValueError, match="not_in_superset"):
            resolve_selection(schema, FeatureSelection(columns=["not_in_superset"]))


class TestLoadSupersetFeatures:
    def test_returns_correct_shapes(self, superset_dir, sample_config):
        """Positive: X/y splits are row-aligned and cover the cleaned frame."""
        X_splits, y_splits, feature_cols, subset_schema, clean = load_superset_features(
            sample_config
        )
        for X, y in zip(X_splits, y_splits, strict=True):
            assert X.shape[0] == y.shape[0]
        assert sum(X.shape[0] for X in X_splits) == len(clean)
        assert feature_cols == subset_schema.feature_names()

    def test_excludes_target_and_timestamp(self, superset_dir, sample_config):
        """Positive: the feature matrix excludes target and timestamp."""
        X_splits, _, _, _, _ = load_superset_features(sample_config)
        assert X_splits[0].shape[1] == 9
        assert "price_eur_mwh" not in X_splits[0].columns
        assert "timestamp" not in X_splits[0].columns

    def test_missing_superset_raises(self, tmp_path, sample_config):
        """Negative: no superset on disk is an actionable FileNotFoundError."""
        sample_config.data.superset_dir = str(tmp_path / "absent") + "/"
        with pytest.raises(FileNotFoundError):
            load_superset_features(sample_config)


def _rolling(cfg, val_days: int = 1, test_days: int = 1):
    """``cfg`` with a rolling split (dates cleared)."""
    data = cfg.data.model_copy(
        update={
            "split": SplitConfig(
                mode="rolling", val_days=val_days, test_days=test_days
            ),
            "train_end": None,
            "val_end": None,
        }
    )
    return cfg.model_copy(update={"data": data})


class TestResolveSupersetSplit:
    def test_fixed_does_not_read_superset(self, tmp_path, sample_config):
        """Positive: a fixed split is returned as is, even with no superset."""
        sample_config.data.superset_dir = str(tmp_path / "absent") + "/"
        assert resolve_superset_split(sample_config) is sample_config

    def test_rolling_anchored_to_superset_end(self, superset_dir, sample_config):
        """Positive: the boundaries follow the superset's last complete day."""
        cfg = resolve_superset_split(_rolling(sample_config))
        assert (cfg.data.train_end, cfg.data.val_end, cfg.data.test_end) == (
            date(2023, 12, 31),
            date(2024, 1, 1),
            date(2024, 1, 2),
        )
        # Same boundaries as the fixture's fixed split -> same row sets.
        rolling_X, _, _, _, _ = load_superset_features(cfg)
        fixed_X, _, _, _, _ = load_superset_features(sample_config)
        assert [len(X) for X in rolling_X] == [len(X) for X in fixed_X]

    def test_rolling_missing_superset_raises(self, tmp_path, sample_config):
        """Negative: a rolling split needs the superset to resolve."""
        cfg = _rolling(sample_config)
        cfg.data.superset_dir = str(tmp_path / "absent") + "/"
        with pytest.raises(FileNotFoundError):
            resolve_superset_split(cfg)


class TestGetGitCommitHash:
    def test_returns_hash_string(self):
        """Positive: returns a non-empty string."""
        result = get_git_commit_hash()
        assert isinstance(result, str)
        assert len(result) > 0

    @mock.patch("src.common.hashing.subprocess.run", side_effect=FileNotFoundError)
    def test_returns_unknown_when_not_git(self, mock_run, monkeypatch):
        """Negative: returns 'unknown' when git is unavailable."""
        monkeypatch.delenv("GIT_COMMIT", raising=False)
        assert get_git_commit_hash() == "unknown"

    @mock.patch(
        "src.common.hashing.subprocess.run",
        side_effect=subprocess.CalledProcessError(1, "git"),
    )
    def test_returns_unknown_on_error(self, mock_run, monkeypatch):
        """Negative: returns 'unknown' when git command fails."""
        monkeypatch.delenv("GIT_COMMIT", raising=False)
        assert get_git_commit_hash() == "unknown"

    @mock.patch("src.common.hashing.subprocess.run", side_effect=FileNotFoundError)
    def test_image_commit_without_git(self, mock_run, monkeypatch):
        """Positive: in a container without git, the image's build commit."""
        monkeypatch.setenv("GIT_COMMIT", "abc123")
        assert get_git_commit_hash() == "abc123"


class TestComputeParamsHash:
    def test_returns_sha256_string(self, tmp_path):
        """Positive: returns a 64-char hex digest."""
        cfg_path = tmp_path / "params.yaml"
        cfg_path.write_text("data:\n  target_col: price_eur_mwh\n")
        result = compute_params_hash(str(cfg_path))
        assert len(result) == 64
        assert all(c in "0123456789abcdef" for c in result)

    def test_missing_file_returns_unknown(self, tmp_path):
        """Negative: missing file returns 'unknown'."""
        assert compute_params_hash(str(tmp_path / "nope.yaml")) == "unknown"

    def test_stable_hash_for_identical_bytes(self, tmp_path):
        """Positive: identical bytes yield identical hashes; distinct bytes differ."""
        a = tmp_path / "same_a.yaml"
        b = tmp_path / "same_b.yaml"
        c = tmp_path / "diff.yaml"
        content = "data:\n  target_col: price_eur_mwh\n"
        a.write_text(content)
        b.write_text(content)
        c.write_text("data:\n  target_col: load_mw\n")
        assert compute_params_hash(str(a)) == compute_params_hash(str(b))
        assert compute_params_hash(str(a)) != compute_params_hash(str(c))


def _log(cfg, tracker: FakeTracker | None = None, **fields) -> FakeRun:
    """Log one ``xgboost`` run of a stand-in model to an in-memory tracker."""
    tracker = tracker or FakeTracker()
    fields.setdefault("metrics", {"rmse": 1.0})
    fields.setdefault("registered_model_name", "xgboost")
    log_training_run(tracker, cfg, RunRecord(model=mock.MagicMock(), **fields))
    return tracker.run


class TestLogFeatureImportances:
    @staticmethod
    def _logged(model, names) -> dict:
        tracker = FakeTracker()
        with tracker.start_run():
            log_feature_importances(tracker, model, names)
        return tracker.run.artifacts

    def test_logs_json_artifact(self):
        """Positive: logs feature importances as JSON artifact."""
        model = mock.MagicMock()
        model.feature_importances_ = np.array([0.1, 0.7, 0.2])
        artifacts = self._logged(model, ["f1", "f2", "f3"])

        payload = artifacts["feature_importances/feature_importances.json"]
        assert list(payload) == ["f2", "f3", "f1"]  # sorted by importance
        assert payload["f2"] == pytest.approx(0.7)

    def test_handles_no_importances(self):
        """Negative: model without feature importances is handled gracefully."""

        class NoImportancesModel:
            def __init__(self):
                pass

        assert self._logged(NoImportancesModel(), ["f1", "f2"]) == {}

    def test_empty_importances_skipped(self):
        """Negative: empty importances array is not logged."""
        model = mock.MagicMock()
        model.feature_importances_ = np.array([])
        assert self._logged(model, ["f1", "f2"]) == {}

    def test_length_mismatch_skipped(self):
        """Negative: importances that do not match the names are not logged."""
        model = mock.MagicMock()
        model.feature_importances_ = np.array([0.5, 0.5])
        assert self._logged(model, ["f1", "f2", "f3"]) == {}


class TestLogTrainingRun:
    def test_returns_run_id(self, sample_config):
        """Positive: returns the id of the run it logged."""
        tracker = FakeTracker()
        run_id = log_training_run(
            tracker,
            sample_config,
            RunRecord(
                model=mock.MagicMock(),
                metrics={"rmse": 1.0},
                registered_model_name="xgboost",
                run_name="xgboost-single_step",
            ),
        )
        assert run_id == tracker.run.run_id
        assert tracker.run.run_name == "xgboost-single_step"

    def test_logs_params_and_metrics(self, sample_config):
        """Positive: logs model params, metrics, and tags."""
        run = _log(sample_config, metrics={"rmse": 1.0, "mae": 0.5})

        assert run.params["model.params.strategy"] == "mean"
        assert run.metrics == {"rmse": 1.0, "mae": 0.5}
        assert run.tags["stage"] == "5"

    @mock.patch("src.tracking.training_runs.compute_params_hash", return_value="abc123")
    def test_logs_params_hash(self, mock_params_hash, sample_config):
        """Positive: params_hash tag is logged."""
        assert _log(sample_config).tags["params_hash"] == "abc123"

    @mock.patch("src.tracking.training_runs.get_active_config_path")
    def test_logs_params_yaml_artifact(self, mock_config_path, sample_config, tmp_path):
        """Positive: the active config is logged as config/params.yaml.

        The file is named differently on purpose: whatever ``--config``
        points at, the artifact name stays stable.
        """
        config_file = tmp_path / "experiment.yaml"
        config_file.write_text("seed: 42\n", encoding="utf-8")
        mock_config_path.return_value = str(config_file)

        assert _log(sample_config).artifacts["config/params.yaml"] == "seed: 42\n"

    def test_model_logged_with_the_run(self, sample_config):
        """Positive: the registered version points at the run and its model."""
        tracker = FakeTracker()
        run = _log(sample_config, tracker)
        (version,) = tracker.versions["xgboost"]
        assert version.run_id == run.run_id and version.model is run.model


class TestLogTrainingRunPromotion:
    """Aliases: only a candidate becomes challenger (and champion)."""

    def test_promotes_when_flag_set(self, sample_config):
        """Positive: the candidate gets the challenger and champion aliases."""
        sample_config.mlflow.promote_to_production = True
        tracker = FakeTracker()
        tracker.add_version("xgboost", "run-old", aliases=("champion",))

        _log(sample_config, tracker, candidate=True)

        assert tracker.aliases == {
            ("xgboost", "champion"): "2",
            ("xgboost", "challenger"): "2",
        }
        assert tracker.version("xgboost", "2").tags["promoted"] == "true"

    def test_non_candidate_not_promoted(self, sample_config):
        """Negative: a non-candidate never gets an alias, even when registered."""
        sample_config.mlflow.promote_to_production = True
        tracker = FakeTracker()

        _log(sample_config, tracker)

        assert len(tracker.versions["xgboost"]) == 1
        assert tracker.aliases == {}

    def test_config_gate_disables_promotion(self, sample_config):
        """Negative: config gate off sets only the challenger alias."""
        sample_config.mlflow.promote_to_production = False
        tracker = FakeTracker()
        tracker.add_version("xgboost", "run-old", aliases=("champion",))

        _log(sample_config, tracker, candidate=True)

        assert tracker.aliases == {
            ("xgboost", "champion"): "1",
            ("xgboost", "challenger"): "2",
        }
        assert tracker.version("xgboost", "2").tags["promoted"] == "false"

    def test_unregistered_model_skips_aliases(self, sample_config):
        """Negative: no registered version, no alias assignment."""
        sample_config.mlflow.promote_to_production = True
        tracker = FakeTracker(register_models=False)

        _log(sample_config, tracker, candidate=True)

        assert tracker.aliases == {}

    def test_custom_alias_from_config(self, sample_config):
        """Positive: alias names come from mlflow.champion_alias / challenger_alias."""
        sample_config.mlflow.champion_alias = "prod"
        sample_config.mlflow.challenger_alias = "next"
        sample_config.mlflow.promote_to_production = True
        tracker = FakeTracker()

        _log(sample_config, tracker, candidate=True)

        assert tracker.aliases == {("xgboost", "next"): "1", ("xgboost", "prod"): "1"}

    def test_promotion_logged(self, sample_config, caplog):
        """Positive: promotion emits an INFO log record."""
        sample_config.mlflow.promote_to_production = True

        with caplog.at_level("INFO", logger="src.tracking.training_runs"):
            _log(sample_config, candidate=True)

        assert any(
            "set as 'champion' alias" in record.message for record in caplog.records
        )


class TestLogTrainingRunProvenance:
    """Every run links to an exact raw-data snapshot.

    Pins ``log_training_run`` to:
    - log ``data/raw/manifest.json`` as a ``config/`` artifact, and
    - set a ``manifest_sha256`` tag from the manifest's own ``sha256`` field,
    with graceful handling when the manifest is absent or malformed.
    """

    FAKE_SHA = "f" * 64

    def test_logs_manifest_artifact(self, sample_config, tmp_path):
        """Positive: manifest.json is logged as a config artifact."""
        sample_config.data.raw_path = str(tmp_path)
        text = json.dumps({"sha256": self.FAKE_SHA, "row_count": 1})
        (tmp_path / "manifest.json").write_text(text)

        assert _log(sample_config).artifacts["config/manifest.json"] == text

    def test_manifest_sha256_tag(self, sample_config, tmp_path):
        """Positive: the manifest's sha256 is recorded as a run tag."""
        sample_config.data.raw_path = str(tmp_path)
        (tmp_path / "manifest.json").write_text(json.dumps({"sha256": self.FAKE_SHA}))

        assert _log(sample_config).tags["manifest_sha256"] == self.FAKE_SHA

    def test_omits_manifest_tag_when_absent(self, sample_config, tmp_path):
        """Negative: no manifest on disk -> no manifest artifact or tag."""
        sample_config.data.raw_path = str(tmp_path)

        run = _log(sample_config)

        assert "manifest_sha256" not in run.tags
        assert "config/manifest.json" not in run.artifacts

    def test_malformed_manifest_skipped(self, sample_config, tmp_path, caplog):
        """Negative: malformed manifest.json is skipped with a warning, no crash."""
        sample_config.data.raw_path = str(tmp_path)
        (tmp_path / "manifest.json").write_text("{not valid json")

        with caplog.at_level("WARNING", logger="src.tracking.training_runs"):
            run = _log(sample_config)

        assert "manifest_sha256" not in run.tags
        assert "Could not read" in caplog.text
