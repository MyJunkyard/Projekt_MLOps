"""Unit tests for tracking/training_runs.py — the experiment-hygiene logging.

These pin the flat experiment params, the run_tags application, the stage tag,
the superset-manifest provenance, per-split row counts, the param-collision
guard, the superset/feature group params, and the evaluate run-id override.
All MLflow is mocked — no tracking server in unit tests.
"""

from pathlib import Path
from unittest import mock

import pytest

from src.common.schema import ColumnRole, ColumnSpec, FeatureSchema
from src.config.models import FeatureSelection, SplitConfig
from src.tracking.training_runs import _join, config_echo, log_to_mlflow


def _run_ctx(mock_mlflow, run_id="run-1", registered=None):
    """Wire a mocked ``mlflow.start_run`` context manager returning ``run_id``.

    Mirrors the setup in ``test_train.py`` so both files read the same way.
    """
    mock_run = mock.MagicMock()
    mock_run.info.run_id = run_id
    mock_mlflow.start_run.return_value.__enter__.return_value = mock_run
    mock_mlflow.MlflowClient.return_value = mock.MagicMock()
    return mock_run


def _logged_params(mock_mlflow) -> dict:
    """Collect every ``log_param(key, value)`` call into a dict (last wins)."""
    return {call.args[0]: call.args[1] for call in mock_mlflow.log_param.call_args_list}


def _subset_schema() -> FeatureSchema:
    """A small subset schema: calendar + lags FEATURE columns only.

    Mirrors what ``loader.load_superset_features`` logs: ``schema.subset(
    feature_cols)`` where ``feature_cols`` are the FEATURE-role columns — so
    the identifier/target are NOT in the subset schema.
    """
    return FeatureSchema(
        columns={
            "hour": ColumnSpec(
                name="hour", role=ColumnRole.FEATURE, family="calendar.basic"
            ),
            "lag_1h": ColumnSpec(
                name="lag_1h", role=ColumnRole.FEATURE, family="target.recent"
            ),
        }
    )


class TestConfigEchoParams:
    """Config echoes are keyed by dotted config path; the selection follows."""

    @mock.patch("src.tracking.training_runs.log_model")
    @mock.patch("src.tracking.training_runs.mlflow")
    def test_config_leaves_logged_by_path(
        self, mock_mlflow, mock_log_model, sample_config
    ):
        """Positive: temporal/feature/model leaves use their config paths."""
        mock_log_model.return_value = mock.MagicMock(registered_model_version=None)
        _run_ctx(mock_mlflow)

        log_to_mlflow(
            mock.MagicMock(),
            {"rmse": 1.0},
            sample_config,
            registered_model_name="xgboost",
        )

        params = _logged_params(mock_mlflow)
        assert params["temporal.strategy"] == sample_config.temporal.strategy
        assert params["temporal.horizon"] == sample_config.temporal.horizon
        assert params["model.type"] == "sklearn.dummy.DummyRegressor"
        assert params["model.params.strategy"] == "mean"
        # Lists are comma-joined, not str(list); disabled leaves are echoed too.
        assert params["features.target.recent.hours"] == "0,1,23"
        assert params["features.target.derivative.order"] == "1,2"
        assert params["features.target.derivative.smooth_windows"] == "3,6,12"
        assert params["features.weather.derivative.enabled"] is False
        assert params["features.weather.derivative.order"] == "1"
        assert params["features.external.load.availability_lag_hours"] == 1
        # Old hand-picked names are gone; select is not part of the echo.
        assert "temporal_strategy" not in params
        assert "n_estimators" not in params
        assert not any(k.startswith("features.select.") and k.count(".") > 2
                       for k in params)

    def test_config_echo_covers_every_feature_leaf(self, sample_config):
        """Positive: a new config leaf is echoed without registry changes."""
        echo = config_echo(sample_config)

        def scalar_paths(prefix, value):
            if isinstance(value, dict):
                for key, child in value.items():
                    yield from scalar_paths(f"{prefix}.{key}", child)
            else:
                yield prefix

        leaves = sample_config.features.model_dump(exclude={"select"})
        paths = list(scalar_paths("features", leaves))
        assert "features.external.load.seasonal.fresh" in paths
        for path in paths:
            assert path in echo

    @mock.patch("src.tracking.training_runs.log_model")
    @mock.patch("src.tracking.training_runs.mlflow")
    def test_select_none_reads_all(self, mock_mlflow, mock_log_model, sample_config):
        """Positive: families 'all' and columns '-' when no selection."""
        mock_log_model.return_value = mock.MagicMock(registered_model_version=None)
        _run_ctx(mock_mlflow)
        assert sample_config.features.select is None

        log_to_mlflow(
            mock.MagicMock(),
            {"rmse": 1.0},
            sample_config,
            registered_model_name="xgboost",
        )

        params = _logged_params(mock_mlflow)
        assert params["features.select.families"] == "all"
        assert params["features.select.columns"] == "-"

    @mock.patch("src.tracking.training_runs.log_model")
    @mock.patch("src.tracking.training_runs.mlflow")
    def test_select_families_and_columns(
        self, mock_mlflow, mock_log_model, sample_config
    ):
        """Positive: the selection echoes joined families and columns."""
        mock_log_model.return_value = mock.MagicMock(registered_model_version=None)
        _run_ctx(mock_mlflow)
        sample_config.features.select = FeatureSelection(
            families=["calendar.basic", "target.recent"], columns=["lag_24h"]
        )

        log_to_mlflow(
            mock.MagicMock(),
            {"rmse": 1.0},
            sample_config,
            registered_model_name="xgboost",
        )

        params = _logged_params(mock_mlflow)
        assert params["features.select.families"] == "calendar.basic,target.recent"
        assert params["features.select.columns"] == "lag_24h"

    @mock.patch("src.tracking.training_runs.log_model")
    @mock.patch("src.tracking.training_runs.mlflow")
    def test_select_columns_only_reads_dash(
        self, mock_mlflow, mock_log_model, sample_config
    ):
        """Positive: a columns-only selection echoes '-' families."""
        mock_log_model.return_value = mock.MagicMock(registered_model_version=None)
        _run_ctx(mock_mlflow)
        sample_config.features.select = FeatureSelection(columns=["hour", "lag_1h"])

        log_to_mlflow(
            mock.MagicMock(),
            {"rmse": 1.0},
            sample_config,
            registered_model_name="xgboost",
        )

        params = _logged_params(mock_mlflow)
        assert params["features.select.families"] == "-"
        assert params["features.select.columns"] == "hour,lag_1h"


class TestJoin:
    """The list-serialisation helper in isolation."""

    def test_join_ints(self):
        """Positive: ints are comma-joined without brackets."""
        assert _join([1, 2]) == "1,2"
        assert _join([3, 6, 12]) == "3,6,12"

    def test_join_empty(self):
        """Positive: an empty list joins to the empty string."""
        assert _join([]) == ""


class TestRunTags:
    """``mlflow.run_tags`` are applied as tags."""

    @mock.patch("src.tracking.training_runs.log_model")
    @mock.patch("src.tracking.training_runs.mlflow")
    def test_run_tags_applied(self, mock_mlflow, mock_log_model, sample_config):
        """Positive: configured run_tags reach set_tag as strings."""
        mock_log_model.return_value = mock.MagicMock(registered_model_version=None)
        _run_ctx(mock_mlflow)
        sample_config.mlflow.run_tags = {"exp_id": "EXP-010", "series": "B"}

        log_to_mlflow(
            mock.MagicMock(),
            {"rmse": 1.0},
            sample_config,
            registered_model_name="xgboost",
        )

        mock_mlflow.set_tag.assert_any_call("exp_id", "EXP-010")
        mock_mlflow.set_tag.assert_any_call("series", "B")

    @mock.patch("src.tracking.training_runs.log_model")
    @mock.patch("src.tracking.training_runs.mlflow")
    def test_empty_run_tags_logs_nothing(
        self, mock_mlflow, mock_log_model, sample_config
    ):
        """Positive: the empty default sets no run_tags tag."""
        mock_log_model.return_value = mock.MagicMock(registered_model_version=None)
        _run_ctx(mock_mlflow)
        assert sample_config.mlflow.run_tags == {}

        log_to_mlflow(
            mock.MagicMock(),
            {"rmse": 1.0},
            sample_config,
            registered_model_name="xgboost",
        )

        tagged = {c.args[0] for c in mock_mlflow.set_tag.call_args_list}
        assert "exp_id" not in tagged and "series" not in tagged


class TestStageTag:
    """``stage`` is written by code as the module constant."""

    @mock.patch("src.tracking.training_runs.log_model")
    @mock.patch("src.tracking.training_runs.mlflow")
    def test_stage_is_five(self, mock_mlflow, mock_log_model, sample_config):
        """Positive: every run carries the ``STAGE`` constant."""
        mock_log_model.return_value = mock.MagicMock(registered_model_version=None)
        _run_ctx(mock_mlflow)

        log_to_mlflow(
            mock.MagicMock(),
            {"rmse": 1.0},
            sample_config,
            registered_model_name="xgboost",
        )

        mock_mlflow.set_tag.assert_any_call("stage", "5")


class TestSupersetManifest:
    """Superset provenance: artifact + tags, with graceful absence."""

    @mock.patch("src.tracking.training_runs.read_manifest")
    @mock.patch("src.tracking.training_runs.log_model")
    @mock.patch("src.tracking.training_runs.mlflow")
    def test_manifest_logged_under_config_superset(
        self, mock_mlflow, mock_log_model, mock_read_manifest, sample_config
    ):
        """Positive: the superset manifest lands at config/superset/manifest.json."""
        mock_log_model.return_value = mock.MagicMock(registered_model_version=None)
        _run_ctx(mock_mlflow)
        mock_read_manifest.return_value = mock.MagicMock(
            materialisation_hash="deadbeefcafe"
        )
        mock_read_manifest.return_value.model_dump_json.return_value = "{}"

        log_to_mlflow(
            mock.MagicMock(),
            {"rmse": 1.0},
            sample_config,
            registered_model_name="xgboost",
        )

        # Artifact nested so it cannot overwrite the raw config/manifest.json.
        # Logged via log_text under a stable name, whatever the on-disk
        # (per-resolution or legacy) manifest file is called.
        mock_mlflow.log_text.assert_any_call("{}", "config/superset/manifest.json")
        mock_mlflow.set_tag.assert_any_call(
            "superset_materialisation_hash", "deadbeefcafe"
        )
        assert any(
            c.args[0] == "superset_path" for c in mock_mlflow.set_tag.call_args_list
        )

    @mock.patch("src.tracking.training_runs.read_manifest", return_value=None)
    @mock.patch("src.tracking.training_runs.log_model")
    @mock.patch("src.tracking.training_runs.mlflow")
    def test_missing_manifest_warns_not_raises(
        self, mock_mlflow, mock_log_model, mock_read_manifest, sample_config
    ):
        """Negative: a missing manifest only warns; the run still logs params."""
        mock_log_model.return_value = mock.MagicMock(registered_model_version=None)
        _run_ctx(mock_mlflow)

        # Must not raise even though provenance is absent.
        log_to_mlflow(
            mock.MagicMock(),
            {"rmse": 1.0},
            sample_config,
            registered_model_name="xgboost",
        )

        # No superset provenance tags written.
        tagged = {c.args[0] for c in mock_mlflow.set_tag.call_args_list}
        assert "superset_materialisation_hash" not in tagged
        assert "superset_path" not in tagged
        # The rest of the run is unaffected.
        assert (
            _logged_params(mock_mlflow)["temporal.strategy"]
            == sample_config.temporal.strategy
        )


class TestRowCounts:
    """Per-split row counts are params, only when supplied."""

    @mock.patch("src.tracking.training_runs.log_model")
    @mock.patch("src.tracking.training_runs.mlflow")
    def test_row_counts_logged(self, mock_mlflow, mock_log_model, sample_config):
        """Positive: row_counts become n_rows_train/_val/_test params."""
        mock_log_model.return_value = mock.MagicMock(registered_model_version=None)
        _run_ctx(mock_mlflow)

        log_to_mlflow(
            mock.MagicMock(),
            {"rmse": 1.0},
            sample_config,
            row_counts={"train": 100, "val": 20, "test": 30},
        registered_model_name="xgboost",
        )

        params = _logged_params(mock_mlflow)
        assert params["n_rows_train"] == 100
        assert params["n_rows_val"] == 20
        assert params["n_rows_test"] == 30

    @mock.patch("src.tracking.training_runs.log_model")
    @mock.patch("src.tracking.training_runs.mlflow")
    def test_absent_row_counts_absent_params(
        self, mock_mlflow, mock_log_model, sample_config
    ):
        """Negative: no row_counts argument → no n_rows_* params (not zero)."""
        mock_log_model.return_value = mock.MagicMock(registered_model_version=None)
        _run_ctx(mock_mlflow)

        log_to_mlflow(
            mock.MagicMock(),
            {"rmse": 1.0},
            sample_config,
            registered_model_name="xgboost",
        )

        params = _logged_params(mock_mlflow)
        assert "n_rows_train" not in params
        assert "n_rows_val" not in params
        assert "n_rows_test" not in params


class TestSplitParams:
    """The resolved split is logged so evaluate can reuse it."""

    @mock.patch("src.tracking.training_runs.log_model")
    @mock.patch("src.tracking.training_runs.mlflow")
    def test_fixed_split_logged(self, mock_mlflow, mock_log_model, sample_config):
        """Positive: the fixed boundaries become *_resolved params."""
        mock_log_model.return_value = mock.MagicMock(registered_model_version=None)
        _run_ctx(mock_mlflow)

        log_to_mlflow(
            mock.MagicMock(), {"rmse": 1.0}, sample_config, registered_model_name="x"
        )

        params = _logged_params(mock_mlflow)
        assert params["split_mode"] == "fixed"
        assert params["train_end_resolved"] == "2023-12-31"
        assert params["val_end_resolved"] == "2024-01-01"
        assert params["test_end_resolved"] == "null"

    @mock.patch("src.tracking.training_runs.log_model")
    @mock.patch("src.tracking.training_runs.mlflow")
    def test_unresolved_rolling_refused(
        self, mock_mlflow, mock_log_model, sample_config
    ):
        """Negative: a rolling split must be resolved before logging."""
        mock_log_model.return_value = mock.MagicMock(registered_model_version=None)
        _run_ctx(mock_mlflow)
        data = sample_config.data.model_copy(
            update={
                "split": SplitConfig(mode="rolling"),
                "train_end": None,
                "val_end": None,
            }
        )
        cfg = sample_config.model_copy(update={"data": data})

        with pytest.raises(ValueError, match="resolve_split"):
            log_to_mlflow(
                mock.MagicMock(), {"rmse": 1.0}, cfg, registered_model_name="x"
            )


class TestParamGuard:
    """The _log_param_once collision guard."""

    @mock.patch("src.tracking.training_runs.log_model")
    @mock.patch("src.tracking.training_runs.mlflow")
    def test_collision_raises_loudly(self, mock_mlflow, mock_log_model, sample_config):
        """Negative: a param key logged twice raises before MLflow does.

        Config-echo keys are dotted config paths, so a collision is a pipeline
        bug; the guard names the key instead of failing inside MLflow's
        "Changing param values" error.
        """
        mock_log_model.return_value = mock.MagicMock(registered_model_version=None)
        _run_ctx(mock_mlflow)

        with (
            mock.patch(
                "src.tracking.training_runs.config_echo",
                return_value={"features.select.families": "forged"},
            ),
            pytest.raises(ValueError, match="features.select.families"),
        ):
            log_to_mlflow(
            mock.MagicMock(),
            {"rmse": 1.0},
            sample_config,
            registered_model_name="xgboost",
        )


class TestFamilyParams:
    """superset_families (from the manifest) and the run's own families."""

    @mock.patch("src.tracking.training_runs.log_model")
    @mock.patch("src.tracking.training_runs.mlflow")
    def test_superset_families_from_manifest(
        self, mock_mlflow, mock_log_model, sample_config, superset_dir
    ):
        """Positive: superset_families lists what the superset materialised."""
        mock_log_model.return_value = mock.MagicMock(registered_model_version=None)
        _run_ctx(mock_mlflow)

        log_to_mlflow(
            mock.MagicMock(),
            {"rmse": 1.0},
            sample_config,
            registered_model_name="xgboost",
        )

        params = _logged_params(mock_mlflow)
        assert params["superset_families"] == "calendar.basic,target.recent"

    @mock.patch("src.tracking.training_runs.log_model")
    @mock.patch("src.tracking.training_runs.mlflow")
    def test_no_manifest_no_superset_families(
        self, mock_mlflow, mock_log_model, sample_config, tmp_path
    ):
        """Negative: without a materialised superset nothing is claimed."""
        mock_log_model.return_value = mock.MagicMock(registered_model_version=None)
        _run_ctx(mock_mlflow)
        sample_config.data.superset_dir = str(tmp_path / "none") + "/"

        log_to_mlflow(
            mock.MagicMock(),
            {"rmse": 1.0},
            sample_config,
            registered_model_name="xgboost",
        )

        assert "superset_families" not in _logged_params(mock_mlflow)

    @mock.patch("src.tracking.training_runs.log_model")
    @mock.patch("src.tracking.training_runs.mlflow")
    def test_feature_families_only_with_schema(
        self, mock_mlflow, mock_log_model, sample_config
    ):
        """Positive: family/count params come from the passed subset schema."""
        mock_log_model.return_value = mock.MagicMock(registered_model_version=None)
        _run_ctx(mock_mlflow)

        log_to_mlflow(
            mock.MagicMock(),
            {"rmse": 1.0},
            sample_config,
            feature_schema=_subset_schema(),
        registered_model_name="xgboost",
        )

        params = _logged_params(mock_mlflow)
        assert params["n_features"] == 2  # hour + lag_1h
        assert params["feature_families"] == "calendar.basic,target.recent"
        assert params["n_features_known"] == 1  # hour
        assert params["n_features_observed"] == 1  # lag_1h

    @mock.patch("src.tracking.training_runs.log_model")
    @mock.patch("src.tracking.training_runs.mlflow")
    def test_baselines_carry_no_family_param(
        self, mock_mlflow, mock_log_model, sample_config
    ):
        """Negative: no feature_schema → no feature_families/n_features (baselines)."""
        mock_log_model.return_value = mock.MagicMock(registered_model_version=None)
        _run_ctx(mock_mlflow)

        log_to_mlflow(
            mock.MagicMock(),
            {"rmse": 1.0},
            sample_config,
            registered_model_name="xgboost",
        )

        params = _logged_params(mock_mlflow)
        assert "n_features" not in params
        assert "feature_families" not in params
        assert "n_features_known" not in params
        # But the config echo is still there.
        assert "features.select.families" in params


def _capture_logged_files(mock_mlflow) -> dict[str, object]:
    """Make ``mlflow.log_artifact`` record ``{basename: content}`` at call time.

    The artifact is written in a temporary directory that is gone after the
    call, so the content is read inside the side effect.
    """
    import pandas as pd

    captured: dict[str, object] = {}

    def _record(path, *args, **kwargs):
        path = Path(path)
        captured[path.name] = (
            pd.read_parquet(path) if path.suffix == ".parquet" else path.read_text()
        )

    mock_mlflow.log_artifact.side_effect = _record
    return captured


def _logged_dicts(mock_mlflow) -> dict[str, object]:
    """``{artifact_file: payload}`` of every ``mlflow.log_dict`` call."""
    return {c.args[1]: c.args[0] for c in mock_mlflow.log_dict.call_args_list}


class TestTrainingHalfLogging:
    """Optional training-half params and artifacts on ``log_to_mlflow``.

    Asserts the exact run-root artifact names (never a random temp-file
    basename) and the logged content.
    """

    @staticmethod
    def _preds(n=3):
        import pandas as pd

        return pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC"),
                "y_true": [float(i) for i in range(n)],
                "y_pred": [float(i) + 0.1 for i in range(n)],
            }
        )

    @mock.patch("src.tracking.training_runs.log_model")
    @mock.patch("src.tracking.training_runs.mlflow")
    def test_training_half_params_logged(
        self, mock_mlflow, mock_log_model, sample_config
    ):
        """Positive: best_iteration/best_score/naive_period_resolved logged."""
        mock_log_model.return_value = mock.MagicMock(registered_model_version=None)
        _run_ctx(mock_mlflow)

        log_to_mlflow(
            mock.MagicMock(),
            {"rmse": 1.0},
            sample_config,
            best_iteration=42,
            best_score=0.5,
            naive_period_resolved=168,
            registered_model_name="xgboost",
        )

        params = _logged_params(mock_mlflow)
        assert params["best_iteration"] == 42
        assert params["best_score"] == 0.5
        assert params["naive_period_resolved"] == 168

    @mock.patch("src.tracking.training_runs.log_model")
    @mock.patch("src.tracking.training_runs.mlflow")
    def test_training_half_defaults_none_baseline_unchanged(
        self, mock_mlflow, mock_log_model, sample_config
    ):
        """Negative: all new kwargs None → no new params/artifacts (baselines)."""
        mock_log_model.return_value = mock.MagicMock(registered_model_version=None)
        _run_ctx(mock_mlflow)
        captured = _capture_logged_files(mock_mlflow)

        log_to_mlflow(
            mock.MagicMock(),
            {"rmse": 1.0},
            sample_config,
            registered_model_name="xgboost",
        )

        params = _logged_params(mock_mlflow)
        assert "best_iteration" not in params
        assert "naive_period_resolved" not in params
        assert "predictions_val.parquet" not in captured
        assert "learning_curve.json" not in _logged_dicts(mock_mlflow)

    @mock.patch("src.tracking.training_runs.log_model")
    @mock.patch("src.tracking.training_runs.mlflow")
    def test_predictions_logged_as_val_parquet(
        self, mock_mlflow, mock_log_model, sample_config
    ):
        """Positive: predictions_val.parquet at the run root, with content."""
        import pandas as pd

        mock_log_model.return_value = mock.MagicMock(registered_model_version=None)
        _run_ctx(mock_mlflow)
        captured = _capture_logged_files(mock_mlflow)
        preds = self._preds()

        log_to_mlflow(
            mock.MagicMock(),
            {"rmse": 1.0},
            sample_config,
            predictions=preds,
            registered_model_name="xgboost",
        )

        assert "predictions_val.parquet" in captured
        pd.testing.assert_frame_equal(captured["predictions_val.parquet"], preds)
        root_calls = [
            c
            for c in mock_mlflow.log_artifact.call_args_list
            if Path(c.args[0]).name == "predictions_val.parquet"
        ]
        assert root_calls[0].kwargs.get("artifact_path") is None  # run root

    @mock.patch("src.tracking.training_runs.log_model")
    @mock.patch("src.tracking.training_runs.mlflow")
    def test_learning_curve_logged_as_json(
        self, mock_mlflow, mock_log_model, sample_config
    ):
        """Positive: learning_curve.json at the run root, contract shape."""
        mock_log_model.return_value = mock.MagicMock(registered_model_version=None)
        _run_ctx(mock_mlflow)
        curve = {"val_0": [{"iteration": 1, "mae": 0.5}]}

        log_to_mlflow(
            mock.MagicMock(),
            {"rmse": 1.0},
            sample_config,
            learning_curve=curve,
            registered_model_name="xgboost",
        )

        assert _logged_dicts(mock_mlflow)["learning_curve.json"] == curve


class TestTrainingHistoryArtifact:
    """Wrapper ``training_history`` logged by ``log_to_mlflow``."""

    @mock.patch("src.tracking.training_runs.log_model")
    @mock.patch("src.tracking.training_runs.mlflow")
    def test_history_becomes_learning_curve(
        self, mock_mlflow, mock_log_model, sample_config
    ):
        """Positive: history alone is THE learning curve."""
        mock_log_model.return_value = mock.MagicMock(registered_model_version=None)
        _run_ctx(mock_mlflow)
        history = [{"iteration": 1, "loss": 0.5, "val_loss": 0.6}]

        log_to_mlflow(
            mock.MagicMock(),
            {},
            sample_config,
            registered_model_name="lstm",
            training_history=history,
        )

        assert _logged_dicts(mock_mlflow)["learning_curve.json"] == {"val_0": history}

    @mock.patch("src.tracking.training_runs.log_model")
    @mock.patch("src.tracking.training_runs.mlflow")
    def test_history_does_not_overwrite_learning_curve(
        self, mock_mlflow, mock_log_model, sample_config
    ):
        """Negative: with both given, history goes to training_history.json."""
        mock_log_model.return_value = mock.MagicMock(registered_model_version=None)
        _run_ctx(mock_mlflow)
        curve = {"val_0": [{"iteration": 1, "mae": 0.5}]}
        history = [{"iteration": 1, "loss": 0.5}]

        log_to_mlflow(
            mock.MagicMock(),
            {},
            sample_config,
            registered_model_name="xgboost",
            learning_curve=curve,
            training_history=history,
        )

        logged = _logged_dicts(mock_mlflow)
        assert logged["learning_curve.json"] == curve
        assert logged["training_history.json"] == {"val_0": history}


class TestModelVersionTags:
    """``model_tags`` land on the run and on the registered version."""

    @mock.patch("src.tracking.training_runs.log_model")
    @mock.patch("src.tracking.training_runs.mlflow")
    def test_tags_written_to_version_and_run(
        self, mock_mlflow, mock_log_model, sample_config
    ):
        """Positive: serving can read requires_context from the version."""
        mock_log_model.return_value = mock.MagicMock(registered_model_version=3)
        _run_ctx(mock_mlflow)

        log_to_mlflow(
            mock.MagicMock(),
            {},
            sample_config,
            registered_model_name="tft",
            model_tags={"requires_context": "true", "output_horizon": "24"},
        )

        client = mock_mlflow.MlflowClient.return_value
        client.set_model_version_tag.assert_any_call(
            "tft", "3", "requires_context", "true"
        )
        client.set_model_version_tag.assert_any_call("tft", "3", "output_horizon", "24")
        mock_mlflow.set_tag.assert_any_call("requires_context", "true")

    @mock.patch("src.tracking.training_runs.log_model")
    @mock.patch("src.tracking.training_runs.mlflow")
    def test_no_version_no_version_tags(
        self, mock_mlflow, mock_log_model, sample_config
    ):
        """Negative: an unregistered model gets no version tags."""
        mock_log_model.return_value = mock.MagicMock(registered_model_version=None)
        _run_ctx(mock_mlflow)

        log_to_mlflow(
            mock.MagicMock(),
            {},
            sample_config,
            registered_model_name="tft",
            model_tags={"requires_context": "true"},
        )

        mock_mlflow.MlflowClient.return_value.set_model_version_tag.assert_not_called()

    @mock.patch("src.tracking.training_runs.log_model")
    @mock.patch("src.tracking.training_runs.mlflow")
    def test_baseline_tagged_with_own_model_type(
        self, mock_mlflow, mock_log_model, sample_config
    ):
        """Positive: a baseline run's model_type tag is the baseline name."""
        mock_log_model.return_value = mock.MagicMock(registered_model_version=None)
        _run_ctx(mock_mlflow)

        log_to_mlflow(
            mock.MagicMock(),
            {},
            sample_config,
            registered_model_name="baseline_persistence",
            is_baseline=True,
        )

        mock_mlflow.set_tag.assert_any_call("model_type", "baseline_persistence")
        assert not any(
            c.args[0] == "objective" for c in mock_mlflow.set_tag.call_args_list
        )


class TestFeatureSchemaArtifact:
    """The resolved subset schema is written to config/features_schema.json."""

    @mock.patch("src.tracking.training_runs.mlflow")
    @mock.patch("src.tracking.training_runs.log_model")
    def test_feature_schema_writes_exact_artifact_path(
        self, mock_log_model, mock_mlflow, sample_config
    ):
        """Positive: log_text writes to the exact relative artifact_file path."""
        mock_log_model.return_value = mock.MagicMock(registered_model_version=None)
        _run_ctx(mock_mlflow)

        log_to_mlflow(
            mock.MagicMock(),
            {"rmse": 1.0},
            sample_config,
            feature_schema=_subset_schema(),
        registered_model_name="xgboost",
        )

        assert any(
            call.kwargs.get("artifact_file") == "config/features_schema.json"
            for call in mock_mlflow.log_text.call_args_list
        )
