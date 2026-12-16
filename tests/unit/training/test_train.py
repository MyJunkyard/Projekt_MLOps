"""Unit tests for the training package.

Covers model loading, feature loading, git hash, MLflow logging, params hash,
and feature importances.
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
from src.tracking.training_runs import log_feature_importances, log_to_mlflow
from src.training.loader import get_git_commit_hash, load_model, load_superset_features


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


class TestLogFeatureImportances:
    @mock.patch("src.tracking.training_runs.mlflow")
    def test_logs_json_artifact(self, mock_mlflow):
        """Positive: logs feature importances as JSON artifact."""
        model = mock.MagicMock()
        model.feature_importances_ = np.array([0.7, 0.2, 0.1])
        log_feature_importances(model, ["f1", "f2", "f3"])

        mock_mlflow.log_dict.assert_called_once()
        payload, name = mock_mlflow.log_dict.call_args[0]
        assert name == "feature_importances/feature_importances.json"
        assert list(payload) == ["f1", "f2", "f3"]  # sorted by importance

    @mock.patch("src.tracking.training_runs.mlflow")
    def test_handles_no_importances(self, mock_mlflow):
        """Negative: model without feature importances is handled gracefully."""

        class NoImportancesModel:
            def __init__(self):
                pass

        model = NoImportancesModel()
        log_feature_importances(model, ["f1", "f2"])
        mock_mlflow.log_dict.assert_not_called()

    @mock.patch("src.tracking.training_runs.mlflow")
    def test_empty_importances_skipped(self, mock_mlflow):
        """Negative: empty importances array is not logged."""
        model = mock.MagicMock()
        model.feature_importances_ = np.array([])
        log_feature_importances(model, ["f1", "f2"])
        assert mock_mlflow.log_dict.call_count == 0


class TestLogToMlflow:
    @mock.patch("src.tracking.training_runs.log_model")
    @mock.patch("src.tracking.training_runs.mlflow")
    def test_returns_run_id(self, mock_mlflow, mock_log_model, sample_config):
        """Positive: returns run_id from started run."""
        mock_run = mock.MagicMock()
        mock_run.info.run_id = "test-run-id"
        mock_mlflow.start_run.return_value.__enter__.return_value = mock_run
        mock_mlflow.MlflowClient.return_value = mock.MagicMock()
        mock_log_model.return_value = mock.MagicMock(registered_model_version=None)

        model = mock.MagicMock()
        run_id = log_to_mlflow(
            model,
            {"rmse": 1.0},
            sample_config,
            registered_model_name="xgboost",
        )
        assert run_id == "test-run-id"

    @mock.patch("src.tracking.training_runs.log_model")
    @mock.patch("src.tracking.training_runs.mlflow")
    def test_logs_params_and_metrics(self, mock_mlflow, mock_log_model, sample_config):
        """Positive: logs model params, metrics, and tags."""
        mock_run = mock.MagicMock()
        mock_run.info.run_id = "run-1"
        mock_mlflow.start_run.return_value.__enter__.return_value = mock_run
        mock_mlflow.MlflowClient.return_value = mock.MagicMock()
        mock_log_model.return_value = mock.MagicMock(registered_model_version=None)

        model = mock.MagicMock()
        log_to_mlflow(
            model,
            {"rmse": 1.0, "mae": 0.5},
            sample_config,
            registered_model_name="xgboost",
        )

        mock_mlflow.log_param.assert_any_call("model.params.strategy", "mean")
        mock_mlflow.log_metric.assert_any_call("rmse", 1.0)
        mock_mlflow.log_metric.assert_any_call("mae", 0.5)
        mock_mlflow.set_tag.assert_any_call("stage", "5")

    @mock.patch("src.tracking.training_runs.compute_params_hash", return_value="abc123")
    @mock.patch("src.tracking.training_runs.log_model")
    @mock.patch("src.tracking.training_runs.mlflow")
    def test_logs_params_hash(
        self, mock_mlflow, mock_log_model, mock_params_hash, sample_config
    ):
        """Positive: params_hash tag is logged."""
        mock_run = mock.MagicMock()
        mock_run.info.run_id = "run-2"
        mock_mlflow.start_run.return_value.__enter__.return_value = mock_run
        mock_mlflow.MlflowClient.return_value = mock.MagicMock()
        mock_log_model.return_value = mock.MagicMock(registered_model_version=None)

        log_to_mlflow(
            mock.MagicMock(),
            {"rmse": 1.0},
            sample_config,
            registered_model_name="xgboost",
        )
        mock_mlflow.set_tag.assert_any_call("params_hash", "abc123")

    @mock.patch("src.tracking.training_runs.get_active_config_path")
    @mock.patch("src.tracking.training_runs.log_model")
    @mock.patch("src.tracking.training_runs.mlflow")
    def test_logs_params_yaml_artifact(
        self, mock_mlflow, mock_log_model, mock_config_path, sample_config, tmp_path
    ):
        """Positive: the active config is logged as config/params.yaml.

        The file is named differently on purpose: whatever ``--config``
        points at, the artifact name stays stable.
        """
        config_file = tmp_path / "experiment.yaml"
        config_file.write_text("seed: 42\n", encoding="utf-8")
        mock_config_path.return_value = str(config_file)
        mock_run = mock.MagicMock()
        mock_run.info.run_id = "run-3"
        mock_mlflow.start_run.return_value.__enter__.return_value = mock_run
        mock_mlflow.MlflowClient.return_value = mock.MagicMock()
        mock_log_model.return_value = mock.MagicMock(registered_model_version=None)

        log_to_mlflow(
            mock.MagicMock(),
            {"rmse": 1.0},
            sample_config,
            registered_model_name="xgboost",
        )
        mock_mlflow.log_text.assert_any_call("seed: 42\n", "config/params.yaml")


class TestLogToMlflowPromotion:
    """Aliases: only the primary model becomes challenger (and champion)."""

    @mock.patch("src.tracking.training_runs.log_model")
    @mock.patch("src.tracking.training_runs.mlflow")
    def test_promotes_when_flag_set(self, mock_mlflow, mock_log_model, sample_config):
        """Positive: primary version gets the challenger and champion aliases."""
        sample_config.mlflow.promote_to_production = True
        mock_run = mock.MagicMock()
        mock_run.info.run_id = "run-promote"
        mock_mlflow.start_run.return_value.__enter__.return_value = mock_run
        mock_log_model.return_value = mock.MagicMock(registered_model_version="3")

        log_to_mlflow(
            mock.MagicMock(),
            {"rmse": 1.0},
            sample_config,
            registered_model_name="xgboost",
            promote_to_production=True,
        )

        client = mock_mlflow.MlflowClient.return_value
        assert client.set_registered_model_alias.call_args_list == [
            mock.call(name="xgboost", alias="challenger", version="3"),
            mock.call(name="xgboost", alias="champion", version="3"),
        ]
        client.set_model_version_tag.assert_any_call("xgboost", "3", "promoted", "true")

    @mock.patch("src.tracking.training_runs.log_model")
    @mock.patch("src.tracking.training_runs.mlflow")
    def test_baseline_not_promoted(self, mock_mlflow, mock_log_model, sample_config):
        """Negative: default (no flag) never sets the alias, even when registered."""
        mock_run = mock.MagicMock()
        mock_run.info.run_id = "run-baseline"
        mock_mlflow.start_run.return_value.__enter__.return_value = mock_run
        mock_log_model.return_value = mock.MagicMock(registered_model_version="4")

        log_to_mlflow(
            mock.MagicMock(),
            {"rmse": 1.0},
            sample_config,
            registered_model_name="xgboost",
        )

        mock_mlflow.MlflowClient.return_value.set_registered_model_alias.assert_not_called()

    @mock.patch("src.tracking.training_runs.log_model")
    @mock.patch("src.tracking.training_runs.mlflow")
    def test_config_gate_disables_promotion(
        self, mock_mlflow, mock_log_model, sample_config
    ):
        """Negative: config gate off sets only the challenger alias."""
        cfg = sample_config
        cfg.mlflow.promote_to_production = False
        mock_run = mock.MagicMock()
        mock_run.info.run_id = "run-gated"
        mock_mlflow.start_run.return_value.__enter__.return_value = mock_run
        mock_log_model.return_value = mock.MagicMock(registered_model_version="5")

        log_to_mlflow(
            mock.MagicMock(),
            {"rmse": 1.0},
            cfg,
            registered_model_name="xgboost",
            promote_to_production=True,
        )

        client = mock_mlflow.MlflowClient.return_value
        client.set_registered_model_alias.assert_called_once_with(
            name="xgboost", alias="challenger", version="5"
        )
        client.set_model_version_tag.assert_any_call(
            "xgboost", "5", "promoted", "false"
        )

    @mock.patch("src.tracking.training_runs.log_model")
    @mock.patch("src.tracking.training_runs.mlflow")
    def test_unregistered_model_skips_transition(
        self, mock_mlflow, mock_log_model, sample_config
    ):
        """Negative: unregistered model (version None) skips alias assignment."""
        mock_run = mock.MagicMock()
        mock_run.info.run_id = "run-unregistered"
        mock_mlflow.start_run.return_value.__enter__.return_value = mock_run
        mock_log_model.return_value = mock.MagicMock(registered_model_version=None)

        log_to_mlflow(
            mock.MagicMock(),
            {"rmse": 1.0},
            sample_config,
            registered_model_name="xgboost",
            promote_to_production=True,
        )

        mock_mlflow.MlflowClient.return_value.set_registered_model_alias.assert_not_called()

    @mock.patch("src.tracking.training_runs.log_model")
    @mock.patch("src.tracking.training_runs.mlflow")
    def test_custom_alias_from_config(self, mock_mlflow, mock_log_model, sample_config):
        """Positive: alias name is taken from mlflow.champion_alias."""
        cfg = sample_config
        cfg.mlflow.champion_alias = "prod"
        cfg.mlflow.promote_to_production = True
        mock_run = mock.MagicMock()
        mock_run.info.run_id = "run-alias"
        mock_mlflow.start_run.return_value.__enter__.return_value = mock_run
        mock_log_model.return_value = mock.MagicMock(registered_model_version="7")

        log_to_mlflow(
            mock.MagicMock(),
            {"rmse": 1.0},
            cfg,
            registered_model_name="xgboost",
            promote_to_production=True,
        )

        mock_mlflow.MlflowClient.return_value.set_registered_model_alias.assert_any_call(
            name="xgboost",
            alias="prod",
            version="7",
        )

    @mock.patch("src.tracking.training_runs.log_model")
    @mock.patch("src.tracking.training_runs.mlflow")
    def test_promotion_logged(self, mock_mlflow, mock_log_model, sample_config, caplog):
        """Positive: promotion emits an INFO log record."""
        sample_config.mlflow.promote_to_production = True
        mock_run = mock.MagicMock()
        mock_run.info.run_id = "run-log"
        mock_mlflow.start_run.return_value.__enter__.return_value = mock_run
        mock_log_model.return_value = mock.MagicMock(registered_model_version="8")

        with caplog.at_level("INFO", logger="src.tracking.training_runs"):
            log_to_mlflow(
                mock.MagicMock(),
                {"rmse": 1.0},
                sample_config,
                registered_model_name="xgboost",
                promote_to_production=True,
            )

        assert any(
            "set as 'champion' alias" in record.message for record in caplog.records
        )


class TestLogToMlflowProvenance:
    """Every run links to an exact raw-data snapshot.

    Pins ``log_to_mlflow`` to:
    - log ``data/raw/manifest.json`` as a ``config/`` artifact, and
    - set a ``manifest_sha256`` tag from the manifest's own ``sha256`` field,
    with graceful handling when the manifest is absent or malformed.
    Reuses the mocking pattern of ``TestLogToMlflowPromotion``.
    """

    FAKE_SHA = "f" * 64

    def _wire_up(self, mock_mlflow, mock_log_model, sample_config, tmp_path):
        """Configure run/launcher mocks and point raw_path at the temp dir."""
        sample_config.data.raw_path = str(tmp_path)
        mock_run = mock.MagicMock()
        mock_run.info.run_id = "run-provenance"
        mock_mlflow.start_run.return_value.__enter__.return_value = mock_run
        mock_mlflow.MlflowClient.return_value = mock.MagicMock()
        mock_log_model.return_value = mock.MagicMock(registered_model_version=None)

    @mock.patch("src.tracking.training_runs.log_model")
    @mock.patch("src.tracking.training_runs.mlflow")
    def test_logs_manifest_artifact(
        self, mock_mlflow, mock_log_model, sample_config, tmp_path
    ):
        """Positive: manifest.json is logged as a config artifact."""
        self._wire_up(mock_mlflow, mock_log_model, sample_config, tmp_path)
        manifest = tmp_path / "manifest.json"
        manifest.write_text(json.dumps({"sha256": self.FAKE_SHA, "row_count": 1}))

        log_to_mlflow(
            mock.MagicMock(),
            {"rmse": 1.0},
            sample_config,
            registered_model_name="xgboost",
        )

        mock_mlflow.log_artifact.assert_any_call(str(manifest), artifact_path="config")

    @mock.patch("src.tracking.training_runs.log_model")
    @mock.patch("src.tracking.training_runs.mlflow")
    def test_manifest_sha256_tag(
        self, mock_mlflow, mock_log_model, sample_config, tmp_path
    ):
        """Positive: the manifest's sha256 is recorded as a run tag."""
        self._wire_up(mock_mlflow, mock_log_model, sample_config, tmp_path)
        manifest = tmp_path / "manifest.json"
        manifest.write_text(json.dumps({"sha256": self.FAKE_SHA}))

        log_to_mlflow(
            mock.MagicMock(),
            {"rmse": 1.0},
            sample_config,
            registered_model_name="xgboost",
        )

        mock_mlflow.set_tag.assert_any_call("manifest_sha256", self.FAKE_SHA)

    @mock.patch("src.tracking.training_runs.log_model")
    @mock.patch("src.tracking.training_runs.mlflow")
    def test_omits_manifest_tag_when_absent(
        self, mock_mlflow, mock_log_model, sample_config, tmp_path
    ):
        """Negative: no manifest on disk -> no manifest artifact or tag."""
        self._wire_up(mock_mlflow, mock_log_model, sample_config, tmp_path)

        log_to_mlflow(
            mock.MagicMock(),
            {"rmse": 1.0},
            sample_config,
            registered_model_name="xgboost",
        )

        set_tag_names = [call[0][0] for call in mock_mlflow.set_tag.call_args_list]
        assert "manifest_sha256" not in set_tag_names
        config_artifacts = [
            c
            for c in mock_mlflow.log_artifact.call_args_list
            if c.kwargs.get("artifact_path") == "config"
        ]
        assert not config_artifacts

    @mock.patch("src.tracking.training_runs.log_model")
    @mock.patch("src.tracking.training_runs.mlflow")
    def test_malformed_manifest_skipped(
        self, mock_mlflow, mock_log_model, sample_config, tmp_path, caplog
    ):
        """Negative: malformed manifest.json is skipped with a warning, no crash."""
        self._wire_up(mock_mlflow, mock_log_model, sample_config, tmp_path)
        (tmp_path / "manifest.json").write_text("{not valid json")

        with caplog.at_level("WARNING", logger="src.tracking.training_runs"):
            log_to_mlflow(
            mock.MagicMock(),
            {"rmse": 1.0},
            sample_config,
            registered_model_name="xgboost",
        )

        set_tag_names = [call[0][0] for call in mock_mlflow.set_tag.call_args_list]
        assert "manifest_sha256" not in set_tag_names
        assert "Could not read" in caplog.text








