"""Unit tests for tracking/training_runs.py — the experiment-hygiene logging.

These pin the flat experiment params, the run_tags application, the stage tag,
the superset-manifest provenance, per-split row counts, the param-collision
guard, the superset/feature group params, the training artifacts and the
registered version's tags and aliases. Runs are logged to an in-memory
``FakeTracker`` — no tracking server in unit tests.
"""

from unittest import mock

import pandas as pd
import pytest

from src.common.schema import ColumnRole, ColumnSpec, FeatureSchema
from src.config.models import FeatureSelection, SplitConfig
from src.tracking.training_runs import (
    RunRecord,
    _join,
    config_echo,
    log_training_run,
)
from tests.fakes.tracker import FakeRun, FakeTracker


def _log(
    cfg,
    tracker: FakeTracker | None = None,
    *,
    metrics: dict[str, float] | None = None,
    registered_model_name: str = "xgboost",
    **fields,
) -> FakeRun:
    """Log one run of a stand-in model and return what the tracker holds."""
    tracker = tracker or FakeTracker()
    record = RunRecord(
        model=mock.MagicMock(),
        metrics={"rmse": 1.0} if metrics is None else metrics,
        registered_model_name=registered_model_name,
        **fields,
    )
    run_id = log_training_run(tracker, cfg, record)
    assert run_id == tracker.run.run_id
    return tracker.run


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

    def test_config_leaves_logged_by_path(self, sample_config):
        """Positive: temporal/feature/model leaves use their config paths."""
        params = _log(sample_config).params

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

    def test_select_none_reads_all(self, sample_config):
        """Positive: families 'all' and columns '-' when no selection."""
        assert sample_config.features.select is None

        params = _log(sample_config).params

        assert params["features.select.families"] == "all"
        assert params["features.select.columns"] == "-"

    def test_select_families_and_columns(self, sample_config):
        """Positive: the selection echoes joined families and columns."""
        sample_config.features.select = FeatureSelection(
            families=["calendar.basic", "target.recent"], columns=["lag_24h"]
        )

        params = _log(sample_config).params

        assert params["features.select.families"] == "calendar.basic,target.recent"
        assert params["features.select.columns"] == "lag_24h"

    def test_select_columns_only_reads_dash(self, sample_config):
        """Positive: a columns-only selection echoes '-' families."""
        sample_config.features.select = FeatureSelection(columns=["hour", "lag_1h"])

        params = _log(sample_config).params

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

    def test_run_tags_applied(self, sample_config):
        """Positive: configured run_tags become string tags."""
        sample_config.mlflow.run_tags = {"exp_id": "EXP-010", "series": "B"}

        tags = _log(sample_config).tags

        assert tags["exp_id"] == "EXP-010"
        assert tags["series"] == "B"

    def test_empty_run_tags_logs_nothing(self, sample_config):
        """Positive: the empty default sets no run_tags tag."""
        assert sample_config.mlflow.run_tags == {}

        tags = _log(sample_config).tags

        assert "exp_id" not in tags and "series" not in tags


class TestStageTag:
    """``stage`` is written by code as the module constant."""

    def test_stage_is_five(self, sample_config):
        """Positive: every run carries the ``STAGE`` constant."""
        assert _log(sample_config).tags["stage"] == "5"


class TestSupersetManifest:
    """Superset provenance: artifact + tags, with graceful absence."""

    @mock.patch("src.tracking.training_runs.read_manifest")
    def test_manifest_logged_under_config_superset(
        self, mock_read_manifest, sample_config
    ):
        """Positive: the superset manifest lands at config/superset/manifest.json."""
        mock_read_manifest.return_value = mock.MagicMock(
            materialisation_hash="deadbeefcafe", families=[]
        )
        mock_read_manifest.return_value.model_dump_json.return_value = "{}"

        run = _log(sample_config)

        # Artifact nested so it cannot overwrite the raw config/manifest.json.
        # Logged via log_text under a stable name, whatever the on-disk
        # (per-resolution or legacy) manifest file is called.
        assert run.artifacts["config/superset/manifest.json"] == "{}"
        assert run.tags["superset_materialisation_hash"] == "deadbeefcafe"
        assert "superset_path" in run.tags

    @mock.patch("src.tracking.training_runs.read_manifest", return_value=None)
    def test_missing_manifest_warns_not_raises(
        self, mock_read_manifest, sample_config
    ):
        """Negative: a missing manifest only warns; the run still logs params."""
        # Must not raise even though provenance is absent.
        run = _log(sample_config)

        # No superset provenance tags written.
        assert "superset_materialisation_hash" not in run.tags
        assert "superset_path" not in run.tags
        # The rest of the run is unaffected.
        assert run.params["temporal.strategy"] == sample_config.temporal.strategy


class TestRowCounts:
    """Per-split row counts are params, only when supplied."""

    def test_row_counts_logged(self, sample_config):
        """Positive: row_counts become n_rows_train/_val/_test params."""
        params = _log(
            sample_config, row_counts={"train": 100, "val": 20, "test": 30}
        ).params

        assert params["n_rows_train"] == 100
        assert params["n_rows_val"] == 20
        assert params["n_rows_test"] == 30

    def test_absent_row_counts_absent_params(self, sample_config):
        """Negative: no row_counts → no n_rows_* params (not zero)."""
        params = _log(sample_config).params

        assert "n_rows_train" not in params
        assert "n_rows_val" not in params
        assert "n_rows_test" not in params


class TestSplitParams:
    """The resolved split is logged so evaluate can reuse it."""

    def test_fixed_split_logged(self, sample_config):
        """Positive: the fixed boundaries become *_resolved params."""
        params = _log(sample_config, registered_model_name="x").params

        assert params["split_mode"] == "fixed"
        assert params["train_end_resolved"] == "2023-12-31"
        assert params["val_end_resolved"] == "2024-01-01"
        assert params["test_end_resolved"] == "null"

    def test_unresolved_rolling_refused(self, sample_config):
        """Negative: a rolling split must be resolved before logging."""
        data = sample_config.data.model_copy(
            update={
                "split": SplitConfig(mode="rolling"),
                "train_end": None,
                "val_end": None,
            }
        )
        cfg = sample_config.model_copy(update={"data": data})

        with pytest.raises(ValueError, match="resolve_split"):
            _log(cfg, registered_model_name="x")


class TestParamGuard:
    """The _log_param_once collision guard."""

    def test_collision_raises_loudly(self, sample_config):
        """Negative: a param key logged twice raises before MLflow does.

        Config-echo keys are dotted config paths, so a collision is a pipeline
        bug; the guard names the key instead of failing inside MLflow's
        "Changing param values" error.
        """
        with (
            mock.patch(
                "src.tracking.training_runs.config_echo",
                return_value={"features.select.families": "forged"},
            ),
            pytest.raises(ValueError, match="features.select.families"),
        ):
            _log(sample_config)


class TestFamilyParams:
    """superset_families (from the manifest) and the run's own families."""

    def test_superset_families_from_manifest(self, sample_config, superset_dir):
        """Positive: superset_families lists what the superset materialised."""
        params = _log(sample_config).params

        assert params["superset_families"] == "calendar.basic,target.recent"

    def test_no_manifest_no_superset_families(self, sample_config, tmp_path):
        """Negative: without a materialised superset nothing is claimed."""
        sample_config.data.superset_dir = str(tmp_path / "none") + "/"

        assert "superset_families" not in _log(sample_config).params

    def test_feature_families_only_with_schema(self, sample_config):
        """Positive: family/count params come from the passed subset schema."""
        params = _log(sample_config, feature_schema=_subset_schema()).params

        assert params["n_features"] == 2  # hour + lag_1h
        assert params["feature_families"] == "calendar.basic,target.recent"
        assert params["n_features_known"] == 1  # hour
        assert params["n_features_observed"] == 1  # lag_1h

    def test_baselines_carry_no_family_param(self, sample_config):
        """Negative: no feature_schema → no feature_families/n_features (baselines)."""
        params = _log(sample_config).params

        assert "n_features" not in params
        assert "feature_families" not in params
        assert "n_features_known" not in params
        # But the config echo is still there.
        assert "features.select.families" in params


class TestTrainingHalfLogging:
    """Optional training-half params and artifacts of a run record.

    Asserts the exact run-root artifact names (never a random temp-file
    basename) and the logged content.
    """

    @staticmethod
    def _preds(n=3):
        return pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC"),
                "y_true": [float(i) for i in range(n)],
                "y_pred": [float(i) + 0.1 for i in range(n)],
            }
        )

    def test_training_half_params_logged(self, sample_config):
        """Positive: best_iteration/best_score/naive_period_resolved logged."""
        params = _log(
            sample_config,
            best_iteration=42,
            best_score=0.5,
            naive_period_resolved=168,
        ).params

        assert params["best_iteration"] == 42
        assert params["best_score"] == 0.5
        assert params["naive_period_resolved"] == 168

    def test_training_half_defaults_none_baseline_unchanged(self, sample_config):
        """Negative: none of them given → no such params or artifacts (baselines)."""
        run = _log(sample_config)

        assert "best_iteration" not in run.params
        assert "naive_period_resolved" not in run.params
        assert "predictions_val.parquet" not in run.artifacts
        assert "learning_curve.json" not in run.artifacts

    def test_predictions_logged_as_val_parquet(self, sample_config):
        """Positive: predictions_val.parquet at the run root, with content."""
        preds = self._preds()

        run = _log(sample_config, predictions=preds)

        # The key is the artifact path: no directory, so the run root.
        pd.testing.assert_frame_equal(run.artifacts["predictions_val.parquet"], preds)

    def test_learning_curve_logged_as_json(self, sample_config):
        """Positive: learning_curve.json at the run root, contract shape."""
        curve = {"val_0": [{"iteration": 1, "mae": 0.5}]}

        run = _log(sample_config, learning_curve=curve)

        assert run.artifacts["learning_curve.json"] == curve

    def test_metrics_logged(self, sample_config):
        """Positive: the record's metrics are the run's metrics."""
        run = _log(sample_config, metrics={"mae": 3.0, "rmse": 4.0})

        assert run.metrics == {"mae": 3.0, "rmse": 4.0}


class TestTrainingHistoryArtifact:
    """Wrapper ``training_history`` of a run record."""

    def test_history_becomes_learning_curve(self, sample_config):
        """Positive: history alone is THE learning curve."""
        history = [{"iteration": 1, "loss": 0.5, "val_loss": 0.6}]

        run = _log(
            sample_config,
            metrics={},
            registered_model_name="lstm",
            training_history=history,
        )

        assert run.artifacts["learning_curve.json"] == {"val_0": history}

    def test_history_does_not_overwrite_learning_curve(self, sample_config):
        """Negative: with both given, history goes to training_history.json."""
        curve = {"val_0": [{"iteration": 1, "mae": 0.5}]}
        history = [{"iteration": 1, "loss": 0.5}]

        run = _log(
            sample_config,
            metrics={},
            learning_curve=curve,
            training_history=history,
        )

        assert run.artifacts["learning_curve.json"] == curve
        assert run.artifacts["training_history.json"] == {"val_0": history}


class TestModelVersionTags:
    """``model_tags`` land on the run and on the registered version."""

    def test_tags_written_to_version_and_run(self, sample_config):
        """Positive: serving can read requires_context from the version."""
        tracker = FakeTracker()

        run = _log(
            sample_config,
            tracker,
            metrics={},
            registered_model_name="tft",
            model_tags={"requires_context": "true", "output_horizon": "24"},
        )

        (version,) = tracker.versions["tft"]
        assert version.run_id == run.run_id
        assert version.tags == {"requires_context": "true", "output_horizon": "24"}
        assert run.tags["requires_context"] == "true"

    def test_no_version_no_version_tags(self, sample_config):
        """Negative: an unregistered model gets no version and no aliases."""
        tracker = FakeTracker(register_models=False)

        run = _log(
            sample_config,
            tracker,
            metrics={},
            registered_model_name="tft",
            candidate=True,
            model_tags={"requires_context": "true"},
        )

        assert tracker.versions == {} and tracker.aliases == {}
        assert run.model is not None  # still logged with the run

    def test_baseline_tagged_with_own_model_type(self, sample_config):
        """Positive: a baseline run's model_type tag is the baseline name."""
        sample_config.model.params["objective"] = "reg:absoluteerror"

        run = _log(
            sample_config,
            metrics={},
            registered_model_name="baseline_persistence",
            is_baseline=True,
        )

        assert run.tags["model_type"] == "baseline_persistence"
        assert run.tags["is_baseline"] == "true"
        assert "objective" not in run.tags

    def test_primary_model_carries_objective(self, sample_config):
        """Positive: the primary model's objective is a run tag."""
        sample_config.model.params["objective"] = "reg:absoluteerror"

        assert _log(sample_config).tags["objective"] == "reg:absoluteerror"


class TestAliases:
    """A candidate's version gets the challenger alias; baselines get none."""

    def test_candidate_becomes_challenger_only(self, sample_config):
        """Positive: with promote_to_production false the champion stays."""
        sample_config.mlflow.promote_to_production = False
        tracker = FakeTracker()

        run = _log(sample_config, tracker, candidate=True)

        assert tracker.aliases == {("xgboost", "challenger"): "1"}
        assert tracker.version("xgboost", "1").tags["promoted"] == "false"
        assert run.tags["promoted"] == "false"

    def test_candidate_promoted_when_configured(self, sample_config):
        """Positive: promote_to_production moves the champion at train time."""
        sample_config.mlflow.promote_to_production = True
        tracker = FakeTracker()

        run = _log(sample_config, tracker, candidate=True)

        assert tracker.aliases == {
            ("xgboost", "challenger"): "1",
            ("xgboost", "champion"): "1",
        }
        assert tracker.version("xgboost", "1").tags["promoted"] == "true"
        assert run.tags["promoted"] == "true"

    def test_non_candidate_gets_no_alias(self, sample_config):
        """Negative: a baseline is registered but never aliased."""
        sample_config.mlflow.promote_to_production = True
        tracker = FakeTracker()

        run = _log(
            sample_config,
            tracker,
            registered_model_name="baseline_persistence",
            is_baseline=True,
        )

        assert len(tracker.versions["baseline_persistence"]) == 1
        assert tracker.aliases == {}
        assert run.tags["promoted"] == "false"


class TestFeatureSchemaArtifact:
    """The resolved subset schema is written to config/features_schema.json."""

    def test_feature_schema_writes_exact_artifact_path(self, sample_config):
        """Positive: the schema lands at the exact relative artifact path."""
        run = _log(sample_config, feature_schema=_subset_schema())

        logged = FeatureSchema.model_validate_json(
            run.artifacts["config/features_schema.json"]
        )
        assert set(logged.columns) == {"hour", "lag_1h"}

    def test_no_schema_no_artifact(self, sample_config):
        """Negative: without a schema the artifact is skipped."""
        assert "config/features_schema.json" not in _log(sample_config).artifacts
