"""Unit tests for the config package: schema validation and the loader.

Covers ``PipelineConfig`` schema validation and the params.yaml loader.

Validation must fail at load time, before any pipeline stage runs.
"""

from datetime import date

import pytest
import yaml
from pydantic import ValidationError

from src.common.metrics import compute_metrics
from src.config import CONFIG_ENV_VAR, get_active_config_path, load_config
from src.config.models import (
    RESERVED_RUN_TAGS,
    SUPPORTED_METRICS,
    DataConfig,
    EntsoeConfig,
    ExternalCrossBorderConfig,
    FeatureSelection,
    LoggingConfig,
    MlflowConfig,
    ModelConfig,
    MonitoringConfig,
    PipelineConfig,
    ServingForecastConfig,
    TemporalConfig,
)


def _minimal_raw() -> dict:
    """A minimal raw config dict that validates via model defaults."""
    return {
        "data": {
            "target_col": "price_eur_mwh",
            "train_end": "2023-12-31",
            "val_end": "2024-01-01",
        },
        "model": {"type": "sklearn.dummy.DummyRegressor"},
    }


# ---------------------------------------------------------------------------
# load_config (loader)
# ---------------------------------------------------------------------------
class TestLoadConfig:
    def test_loads_params_example_yaml(self, repo_root):
        """Positive: the committed template validates and keeps its invariants.

        Only structural rules are checked; values that change between
        experiments (dates, metric lists) are not pinned. Unknown keys fail
        validation, so the template cannot drift from the schema.
        """
        cfg = load_config(str(repo_root / "params.example.yaml"))
        assert isinstance(cfg, PipelineConfig)
        assert cfg.data.superset_dir == "data/processed/superset/"
        # The base config materialises the whole superset; experiments narrow it.
        assert cfg.features.select is None
        # Materialise-all: every feature leaf is in the superset.
        features = cfg.features
        leaves = [
            features.calendar.basic,
            features.calendar.holiday_adjacent,
            features.weather.level,
            features.weather.derivative,
            features.target.recent,
            features.target.rolling,
            features.target.derivative,
            features.target.seasonal,
            features.external.load,
            features.external.generation,
            features.external.cross_border,
        ]
        assert all(leaf.enabled for leaf in leaves)
        # One reproducible ingest window.
        assert cfg.data.entsoe.end_date is not None
        # Sequence models are served by /forecast.
        assert {"lstm", "tft"} <= set(cfg.mlflow.supported_model_types)
        assert cfg.serving.torch_threads == 2
        assert cfg.evaluation.primary_metric in cfg.evaluation.metrics
        # Machine-local values stay out of the template.
        assert cfg.evaluation.dm_reference_run_id is None

    def test_local_params_yaml_validates(self, repo_root):
        """Positive: the local (gitignored) params.yaml, if any, validates."""
        path = repo_root / "params.yaml"
        if not path.exists():
            pytest.skip("no local params.yaml (run `make init`)")
        assert isinstance(load_config(str(path)), PipelineConfig)

    def test_production_template_validates(self, repo_root):
        """Positive: the committed production template keeps its invariants.

        Rolling split with an open ingest window, train never moves the
        champion, and the runs are tagged as production.
        """
        cfg = load_config(str(repo_root / "configs" / "production.example.yaml"))
        assert cfg.data.split.mode == "rolling"
        assert cfg.data.train_end is None and cfg.data.val_end is None
        assert cfg.data.entsoe.end_date is None
        assert cfg.mlflow.promote_to_production is False
        assert cfg.mlflow.run_tags["exp_id"] == "PROD"
        assert cfg.features.select is not None
        assert cfg.evaluation.dm_reference_run_id is None

    def test_minimal_yaml_fills_defaults(self, tmp_path):
        """Positive: a minimal config validates; defaults fill the rest."""
        cfg_path = tmp_path / "params.yaml"
        cfg_path.write_text(
            "data:\n"
            "  target_col: price_eur_mwh\n"
            "  train_end: '2023-12-31'\n"
            "  val_end: '2024-01-01'\n"
            "model:\n"
            "  type: sklearn.dummy.DummyRegressor\n"
        )
        cfg = load_config(str(cfg_path))
        assert cfg.temporal.resolution == "hourly"
        assert cfg.mlflow.champion_alias == "champion"
        assert cfg.logging.level == "INFO"

    def test_missing_file_raises(self, tmp_path):
        """Negative: missing file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_config(str(tmp_path / "does_not_exist.yaml"))

    def test_missing_default_points_to_make_init(self):
        """Negative: no params.yaml in the working directory -> `make init`.

        The autouse fixtures run each test in an empty directory with the
        config env var removed, so the default path resolves to nothing.
        """
        with pytest.raises(FileNotFoundError, match="make init"):
            load_config()

    def test_invalid_yaml_raises(self, tmp_path):
        """Negative: malformed YAML raises yaml.YAMLError."""
        cfg_path = tmp_path / "bad.yaml"
        cfg_path.write_text("data: [unclosed")
        with pytest.raises(yaml.YAMLError):
            load_config(str(cfg_path))

    def test_tracking_uri_from_environment(self, repo_root, monkeypatch):
        """Positive: $MLFLOW_TRACKING_URI wins over the file (containers)."""
        monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
        cfg = load_config(str(repo_root / "params.example.yaml"))
        assert cfg.mlflow.tracking_uri == "http://mlflow:5000"

    def test_tracking_uri_from_file_without_environment(self, repo_root, monkeypatch):
        """Positive: without the variable (or blank) the file's URI stays."""
        monkeypatch.setenv("MLFLOW_TRACKING_URI", "  ")
        cfg = load_config(str(repo_root / "params.example.yaml"))
        assert cfg.mlflow.tracking_uri == "http://localhost:5000"


# ---------------------------------------------------------------------------
# PipelineConfig schema
# ---------------------------------------------------------------------------
class TestPipelineConfigSchema:
    def test_minimal_raw_dict_validates(self):
        """Positive: minimal dict validates; defaults fill every other key."""
        cfg = PipelineConfig.model_validate(_minimal_raw())
        assert cfg.data.target_col == "price_eur_mwh"
        assert cfg.data.train_end == date(2023, 12, 31)
        assert cfg.model.type == "sklearn.dummy.DummyRegressor"
        assert cfg.features.target.recent.enabled is False

    def test_missing_required_key_raises(self):
        """Negative: missing required key fails before any stage runs."""
        raw = _minimal_raw()
        del raw["model"]["type"]
        with pytest.raises(ValidationError):
            PipelineConfig.model_validate(raw)

    def test_missing_required_section_raises(self):
        """Negative: missing required section fails validation."""
        raw = _minimal_raw()
        del raw["data"]
        with pytest.raises(ValidationError):
            PipelineConfig.model_validate(raw)

    def test_wrong_type_raises(self):
        """Negative: a list where an int is expected fails validation."""
        raw = _minimal_raw()
        raw["temporal"] = {"horizon": [24]}
        with pytest.raises(ValidationError):
            PipelineConfig.model_validate(raw)

    def test_unknown_key_raises(self):
        """Negative: a typo'd key (extra='forbid') fails validation."""
        raw = _minimal_raw()
        raw["data"]["raw_pat"] = "data/raw/"
        with pytest.raises(ValidationError):
            PipelineConfig.model_validate(raw)

    def test_train_end_after_val_end_raises(self):
        """Negative: inverted split boundaries fail validation."""
        raw = _minimal_raw()
        raw["data"]["train_end"] = "2024-06-30"
        raw["data"]["val_end"] = "2023-12-31"
        with pytest.raises(ValidationError):
            PipelineConfig.model_validate(raw)

    def test_train_end_equal_val_end_raises(self):
        """Negative: empty val window (train_end == val_end) fails validation."""
        raw = _minimal_raw()
        raw["data"]["val_end"] = raw["data"]["train_end"]
        with pytest.raises(ValidationError):
            PipelineConfig.model_validate(raw)

    def test_split_defaults_fixed(self):
        """Positive: no split block = fixed split with the default windows."""
        cfg = PipelineConfig.model_validate(_minimal_raw())
        assert cfg.data.split.mode == "fixed"
        assert (cfg.data.split.val_days, cfg.data.split.test_days) == (182, 28)
        assert cfg.data.test_end is None

    def test_fixed_split_requires_dates(self):
        """Negative: a fixed split without train_end fails validation."""
        raw = _minimal_raw()
        del raw["data"]["train_end"]
        with pytest.raises(ValidationError, match="required"):
            PipelineConfig.model_validate(raw)

    def test_fixed_test_end_after_val_end(self):
        """Negative: test_end must close the test window after val_end."""
        raw = _minimal_raw()
        raw["data"]["test_end"] = raw["data"]["val_end"]
        with pytest.raises(ValidationError, match="test_end"):
            PipelineConfig.model_validate(raw)

    def test_rolling_split_without_dates(self):
        """Positive: a rolling split takes only its windows."""
        raw = _minimal_raw()
        del raw["data"]["train_end"], raw["data"]["val_end"]
        raw["data"]["split"] = {"mode": "rolling", "val_days": 90, "test_days": 14}
        cfg = PipelineConfig.model_validate(raw)
        assert cfg.data.split.mode == "rolling"
        assert cfg.data.train_end is None and cfg.data.val_end is None

    def test_rolling_split_forbids_dates(self):
        """Negative: rolling boundaries are resolved, never configured."""
        raw = _minimal_raw()
        raw["data"]["split"] = {"mode": "rolling"}
        with pytest.raises(ValidationError, match="must be absent"):
            PipelineConfig.model_validate(raw)

    def test_split_windows_positive(self):
        """Negative: a zero-day window fails validation."""
        raw = _minimal_raw()
        raw["data"]["split"] = {"test_days": 0}
        with pytest.raises(ValidationError):
            PipelineConfig.model_validate(raw)

    def test_unknown_metric_raises(self):
        """Negative: metric names outside the supported set fail validation."""
        raw = _minimal_raw()
        raw["evaluation"] = {"metrics": ["rmse", "smape"]}
        with pytest.raises(ValidationError):
            PipelineConfig.model_validate(raw)

    def test_primary_metric_not_in_metrics_raises(self):
        """Negative: primary_metric must be among the computed metrics."""
        raw = _minimal_raw()
        raw["evaluation"] = {"primary_metric": "mae", "metrics": ["rmse"]}
        with pytest.raises(ValidationError):
            PipelineConfig.model_validate(raw)

    def test_model_type_without_dot_raises(self):
        """Negative: model.type must be a dotted import path."""
        raw = _minimal_raw()
        raw["model"] = {"type": "XGBRegressor"}
        with pytest.raises(ValidationError):
            PipelineConfig.model_validate(raw)

    def test_model_type_not_identifier_raises(self):
        """Negative: model.type with invalid path segments fails validation."""
        raw = _minimal_raw()
        raw["model"] = {"type": "xgboost.XGB Regressor"}
        with pytest.raises(ValidationError):
            PipelineConfig.model_validate(raw)

    def test_invalid_resolution_raises(self):
        """Negative: resolution outside {hourly, daily, weekly} fails."""
        raw = _minimal_raw()
        raw["temporal"] = {"resolution": "minutely"}
        with pytest.raises(ValidationError):
            PipelineConfig.model_validate(raw)

    def test_invalid_fill_method_raises(self):
        """Negative: fill_method outside {ffill, interpolate} fails."""
        raw = _minimal_raw()
        raw["data"]["fill_method"] = "bfill"
        with pytest.raises(ValidationError):
            PipelineConfig.model_validate(raw)

    def test_negative_recent_hour_raises(self):
        """Negative: recent hours are offsets >= 0."""
        raw = _minimal_raw()
        raw["features"] = {"target": {"recent": {"enabled": True, "hours": [-1, 0]}}}
        with pytest.raises(ValidationError):
            PipelineConfig.model_validate(raw)

    def test_invalid_weather_location_raises(self):
        """Negative: empty or uppercase location names fail validation."""
        raw = _minimal_raw()
        raw["features"] = {
            "weather": {"level": {"enabled": True}, "locations": ["Warsaw"]}
        }
        with pytest.raises(ValidationError):
            PipelineConfig.model_validate(raw)

    def test_logging_level_normalized_to_upper(self):
        """Positive: lowercase logging level is accepted and normalized."""
        raw = _minimal_raw()
        raw["logging"] = {"level": "debug"}
        cfg = PipelineConfig.model_validate(raw)
        assert cfg.logging.level == "DEBUG"


# ---------------------------------------------------------------------------
# features.target (lag / rolling / derivative leaves)
# ---------------------------------------------------------------------------
class TestTargetLeaves:
    def test_rolling_windows_default(self):
        """Positive: rolling windows default to [24, 168] when omitted."""
        cfg = PipelineConfig.model_validate(_minimal_raw())
        assert cfg.features.target.rolling.windows == [24, 168]

    def test_recent_hours_deduped_and_sorted(self):
        """Positive: duplicate/unsorted hours normalize to unique sorted."""
        raw = _minimal_raw()
        raw["features"] = {
            "target": {"recent": {"enabled": True, "hours": [23, 0, 0, 1]}}
        }
        cfg = PipelineConfig.model_validate(raw)
        assert cfg.features.target.recent.hours == [0, 1, 23]

    def test_seasonal_extra_periods_deduped_and_at_least_two(self):
        """Positive/negative: extra lags are sorted; lag 1 is the fresh value."""
        raw = _minimal_raw()
        raw["features"] = {"target": {"seasonal": {"extra_periods": [3, 2, 3]}}}
        cfg = PipelineConfig.model_validate(raw)
        assert cfg.features.target.seasonal.extra_periods == [2, 3]
        raw["features"] = {"target": {"seasonal": {"extra_periods": [1]}}}
        with pytest.raises(ValidationError):
            PipelineConfig.model_validate(raw)

    def test_target_lag_rejected_with_hint(self):
        """Negative: the removed lag leaf points to recent and seasonal."""
        raw = _minimal_raw()
        raw["features"] = {"target": {"lag": {"enabled": True, "periods": [1]}}}
        with pytest.raises(ValidationError, match="features.target.recent"):
            PipelineConfig.model_validate(raw)

    def test_external_settings_deduped(self):
        """Positive: an external leaf carries the observed-series settings."""
        raw = _minimal_raw()
        raw["features"] = {
            "external": {
                "load": {
                    "enabled": True,
                    "recent_hours": [2, 0, 2],
                    "seasonal": {"weekly": False},
                }
            }
        }
        load = PipelineConfig.model_validate(raw).features.external.load
        assert load.recent_hours == [0, 2]
        assert load.seasonal.fresh and not load.seasonal.weekly

    def test_publication_lag_bounded(self):
        """Negative: a delay past 11h leaves no period of D-1 known."""
        raw = _minimal_raw()
        raw["features"] = {
            "external": {"load": {"enabled": True, "availability_lag_hours": 12}}
        }
        with pytest.raises(ValidationError):
            PipelineConfig.model_validate(raw)

    def test_non_positive_rolling_window_raises(self):
        """Negative: rolling windows must be positive ints."""
        raw = _minimal_raw()
        raw["features"] = {"target": {"rolling": {"windows": [0, 24]}}}
        with pytest.raises(ValidationError):
            PipelineConfig.model_validate(raw)

    def test_every_leaf_disabled_by_default(self):
        """Positive: a minimal config enables no feature leaf."""
        features = PipelineConfig.model_validate(_minimal_raw()).features
        leaves = [
            features.calendar.basic,
            features.calendar.holiday_adjacent,
            features.weather.level,
            features.weather.derivative,
            features.target.recent,
            features.target.rolling,
            features.target.derivative,
            features.target.seasonal,
            *features.external.leaves().values(),
        ]
        assert not any(leaf.enabled for leaf in leaves)


class TestLegacyFeatureKeys:
    """Removed block keys fail at load and name their place in the tree."""

    @pytest.mark.parametrize(
        ("key", "hint"),
        [
            ("lags", "features.target.recent"),
            ("derivatives", "features.target.derivative"),
            ("generation_mix", "features.external.generation"),
            ("cross_border_flows", "features.external.cross_border"),
            ("availability_lags", "availability_lag_hours"),
        ],
    )
    def test_legacy_key_rejected_with_hint(self, key, hint):
        """Negative: the old key raises with a pointer to the new leaf."""
        raw = _minimal_raw()
        raw["features"] = {key: {}}
        with pytest.raises(ValidationError, match=hint):
            PipelineConfig.model_validate(raw)

    def test_legacy_include_load_rejected_with_hint(self):
        """Negative: data.entsoe.include_load points to external.load."""
        with pytest.raises(ValidationError, match="features.external.load"):
            EntsoeConfig.model_validate({"include_load": True})

    def test_calendar_include_rejected(self):
        """Negative: calendar columns are chosen by family, not include lists."""
        raw = _minimal_raw()
        raw["features"] = {"calendar": {"include": ["hour"]}}
        with pytest.raises(ValidationError):
            PipelineConfig.model_validate(raw)


# ---------------------------------------------------------------------------
# Selection, superset, strategy and cross-border config keys
# ---------------------------------------------------------------------------
class TestFeatureSelection:
    """``features.select`` — train-time column subset."""

    def test_families_only_validates(self):
        """Positive: a families-only selection validates."""
        sel = FeatureSelection(families=["calendar.basic", "target.recent"])
        assert sel.families == ["calendar.basic", "target.recent"]
        assert sel.columns == []

    def test_columns_only_validates(self):
        """Positive: an explicit column list validates."""
        sel = FeatureSelection(columns=["hour", "price_diff_1"])
        assert sel.columns == ["hour", "price_diff_1"]
        assert sel.families == []

    def test_families_and_columns_combine(self):
        """Positive: families (union) and explicit columns may be combined."""
        sel = FeatureSelection(families=["calendar.basic"], columns=["load_mw_lag1h"])
        assert sel.families == ["calendar.basic"]
        assert sel.columns == ["load_mw_lag1h"]

    def test_empty_selection_raises(self):
        """Negative: an explicit selection must pick at least one thing."""
        with pytest.raises(ValidationError, match="features.select"):
            FeatureSelection(families=[], columns=[])

    def test_legacy_groups_key_rejected_with_hint(self):
        """Negative: ``groups`` fails at load and points to ``families``."""
        with pytest.raises(ValidationError, match="features.select.families"):
            FeatureSelection.model_validate({"groups": ["calendar"]})

    @pytest.mark.parametrize(
        "raw",
        [
            {"families": [""]},
            {"columns": ["   "]},
            {"families": ["calendar.basic"], "columns": [""]},
        ],
    )
    def test_blank_entry_raises(self, raw):
        """Negative: blank group/column names are typos, not selections."""
        with pytest.raises(ValidationError, match="features.select"):
            FeatureSelection(**raw)

    def test_default_select_is_none(self):
        """Positive: features.select defaults to None = all superset columns."""
        cfg = PipelineConfig.model_validate(_minimal_raw())
        assert cfg.features.select is None

    def test_select_inside_pipeline_config(self):
        """Positive: features.select parses as a nested model."""
        raw = _minimal_raw()
        raw["features"] = {"select": {"families": ["calendar.basic"]}}
        cfg = PipelineConfig.model_validate(raw)
        assert cfg.features.select is not None
        assert cfg.features.select.families == ["calendar.basic"]


class TestDataConfigSupersetDir:
    """``data.superset_dir`` — where materialised supersets live."""

    def test_default_superset_dir(self):
        """Positive: defaults to the superset materialisation path."""
        data = DataConfig.model_validate(
            {
                "target_col": "price_eur_mwh",
                "train_end": "2023-12-31",
                "val_end": "2024-01-01",
            }
        )
        assert data.superset_dir == "data/processed/superset/"

    def test_superset_dir_override(self):
        """Positive: an explicit path is kept as written."""
        data = DataConfig.model_validate(
            {
                "target_col": "price_eur_mwh",
                "train_end": "2023-12-31",
                "val_end": "2024-01-01",
                "superset_dir": "custom/superset/",
            }
        )
        assert data.superset_dir == "custom/superset/"


class TestTemporalStrategy:
    """``temporal.strategy`` — horizon-training strategy (EXP-014/015)."""

    def test_default_is_single_step(self):
        """Positive: the default strategy is ``single_step``."""
        assert TemporalConfig().strategy == "single_step"

    @pytest.mark.parametrize("strategy", ["direct", "shared", "native"])
    def test_horizon_strategies_accepted(self, strategy):
        """Positive: the multi-step strategies validate."""
        assert TemporalConfig(strategy=strategy).strategy == strategy

    def test_unknown_strategy_raises(self):
        """Negative: a typo in temporal.strategy fails at load."""
        with pytest.raises(ValidationError):
            TemporalConfig(strategy="one_step")


class TestTargetAggregation:
    """``temporal.target_aggregation`` — mean or load-weighted daily/weekly target."""

    def _raw(self, aggregation, load_enabled, resolution="daily"):
        raw = _minimal_raw()
        raw["temporal"] = {
            "resolution": resolution,
            "target_aggregation": aggregation,
        }
        raw["features"] = {"external": {"load": {"enabled": load_enabled}}}
        return raw

    def test_default_is_load_weighted(self):
        assert TemporalConfig().target_aggregation == "load_weighted"

    def test_load_weighted_requires_load(self):
        """Negative: there is nothing to weight with when load is not acquired."""
        with pytest.raises(ValidationError, match="external.load.enabled"):
            PipelineConfig.model_validate(self._raw("load_weighted", False))

    def test_daily_default_without_load_names_both_fixes(self):
        """Negative: the default needs load at daily; the error offers mean."""
        raw = _minimal_raw()
        raw["temporal"] = {"resolution": "daily"}
        with pytest.raises(ValidationError, match="target_aggregation: mean"):
            PipelineConfig.model_validate(raw)

    def test_mean_without_load_accepted(self):
        cfg = PipelineConfig.model_validate(self._raw("mean", False))
        assert cfg.temporal.effective_target_aggregation == "mean"

    def test_hourly_default_needs_no_load(self):
        """Positive: at hourly the setting has no effect, so load is optional."""
        assert PipelineConfig.model_validate(_minimal_raw()).temporal.resolution == (
            "hourly"
        )

    def test_load_weighted_with_load_accepted(self):
        cfg = PipelineConfig.model_validate(self._raw("load_weighted", True))
        assert cfg.temporal.effective_target_aggregation == "load_weighted"

    def test_no_effect_at_hourly(self):
        """Positive: hourly has nothing to aggregate, so the plain mean applies."""
        cfg = PipelineConfig.model_validate(
            self._raw("load_weighted", True, resolution="hourly")
        )
        assert cfg.temporal.effective_target_aggregation == "mean"


class TestExternalCrossBorderConfig:
    """``features.external.cross_border`` (EXP-006)."""

    def test_defaults(self):
        """Positive: disabled by default with the plan's ENTSO-E zones."""
        cfg = ExternalCrossBorderConfig()
        assert cfg.enabled is False
        assert set(cfg.neighbours) == {"DE_LU", "CZ", "SK", "LT", "SE_4"}
        assert cfg.availability_lag_hours == 1

    def test_neighbours_deduped_and_sorted(self):
        """Positive: duplicates collapse and order normalises (mirror of sources)."""
        cfg = ExternalCrossBorderConfig(neighbours=["SK", "CZ", "SK"])
        assert cfg.neighbours == ["CZ", "SK"]
        assert cfg.raw_columns() == ["flow_cz_mw", "flow_sk_mw"]

    def test_unknown_zone_raises(self):
        """Negative: an ENTSO-E area typo fails at load."""
        with pytest.raises(ValidationError):
            ExternalCrossBorderConfig(neighbours=["DE_LU", "XX"])


# ---------------------------------------------------------------------------
# features.weather.derivative (EXP-011)
# ---------------------------------------------------------------------------
class TestWeatherDerivative:
    """``features.weather.derivative`` — weather-derivative leaf."""

    def test_defaults_are_inert(self):
        """Positive: disabled by default with the plan's default leaf."""
        cfg = PipelineConfig.model_validate(_minimal_raw())
        wd = cfg.features.weather.derivative
        assert wd.enabled is False
        assert wd.variables == ["wind_speed_100m"]
        assert wd.order == [1]
        assert wd.smooth_windows == [3]

    def test_enabled_subset_validates(self):
        """Positive: derivative variables drawn from weather variables pass."""
        raw = _minimal_raw()
        raw["features"] = {
            "weather": {
                "variables": ["temperature_2m", "wind_speed_100m"],
                "level": {"enabled": True},
                "derivative": {"enabled": True, "variables": ["wind_speed_100m"]},
            }
        }
        cfg = PipelineConfig.model_validate(raw)
        assert cfg.features.weather.derivative.enabled is True

    def test_requires_level(self):
        """Negative: a derivative without its level columns fails at load."""
        raw = _minimal_raw()
        raw["features"] = {"weather": {"derivative": {"enabled": True}}}
        with pytest.raises(ValidationError, match="weather.level"):
            PipelineConfig.model_validate(raw)

    def test_variable_outside_weather_variables_raises(self):
        """Negative: a derivative over an unconfigured variable fails at load."""
        raw = _minimal_raw()
        raw["features"] = {
            "weather": {
                "variables": ["temperature_2m"],
                "level": {"enabled": True},
                "derivative": {"enabled": True, "variables": ["wind_speed_100m"]},
            }
        }
        with pytest.raises(ValidationError, match="derivative.variables"):
            PipelineConfig.model_validate(raw)

    def test_disabled_leaf_ignores_subset(self):
        """Positive: derivative off ⇒ narrowed weather.variables still loads."""
        raw = _minimal_raw()
        raw["features"] = {
            "weather": {
                "variables": ["temperature_2m"],
                "derivative": {"enabled": False, "variables": ["wind_speed_100m"]},
            }
        }
        cfg = PipelineConfig.model_validate(raw)
        assert cfg.features.weather.derivative.enabled is False

    @pytest.mark.parametrize("field", [{"smooth_windows": [0]}, {"order": [0]}])
    def test_non_positive_values_raise(self, field):
        """Negative: smooth_windows and order must be positive ints."""
        raw = _minimal_raw()
        raw["features"] = {"weather": {"derivative": field}}
        with pytest.raises(ValidationError):
            PipelineConfig.model_validate(raw)


# ---------------------------------------------------------------------------
# evaluation — residual-analysis controls + metric plumbing keys
# ---------------------------------------------------------------------------
class TestEvaluationControls:
    """``evaluation`` keys: residual analysis, naive period and DM test."""

    def test_defaults_preserve_behaviour(self):
        """Positive: new keys default to inert, plan-specified values."""
        cfg = PipelineConfig.model_validate(_minimal_raw())
        ev = cfg.evaluation
        assert ev.residual_quantiles == 5
        assert ev.sample_week is None
        assert ev.run_analysis_after_train is True
        assert ev.naive_period is None  # per-resolution default at runtime
        assert ev.dm_test is True
        # The metric defaults + the DM reference slot
        assert ev.primary_metric == "mae"
        assert ev.metrics == ["mae", "rmse", "smape", "rmae", "r2"]
        assert ev.dm_reference_run_id is None

    def test_dm_mode_defaults_to_one_step(self):
        assert PipelineConfig.model_validate(_minimal_raw()).evaluation.dm_mode == (
            "one_step"
        )

    def test_dm_mode_rejects_unknown(self):
        raw = _minimal_raw()
        raw["evaluation"] = {"dm_mode": "h24"}
        with pytest.raises(ValidationError):
            PipelineConfig.model_validate(raw)

    def test_dm_reference_run_id_accepts_run_id(self):
        """Positive: the DM reference slot holds a run id when set."""
        raw = _minimal_raw()
        raw["evaluation"] = {"dm_reference_run_id": "abc123def456"}
        cfg = PipelineConfig.model_validate(raw)
        assert cfg.evaluation.dm_reference_run_id == "abc123def456"

    def test_removed_mape_metric_raises(self):
        """Negative: 'mape' in a config fails at load (unsupported)."""
        raw = _minimal_raw()
        raw["evaluation"] = {"metrics": ["mae", "rmse", "mape"]}
        with pytest.raises(ValidationError, match="mape"):
            PipelineConfig.model_validate(raw)

    @pytest.mark.parametrize("bad", [-1, -5])
    def test_negative_quantiles_raise(self, bad):
        """Negative: negative bin counts are nonsense (0 disables)."""
        raw = _minimal_raw()
        raw["evaluation"] = {"residual_quantiles": bad}
        with pytest.raises(ValidationError, match="residual_quantiles"):
            PipelineConfig.model_validate(raw)

    def test_zero_quantiles_disables(self):
        """Positive: 0 disables the price-quantile breakdown."""
        raw = _minimal_raw()
        raw["evaluation"] = {"residual_quantiles": 0}
        cfg = PipelineConfig.model_validate(raw)
        assert cfg.evaluation.residual_quantiles == 0

    def test_explicit_naive_period_kept(self):
        """Positive: an explicit naive_period overrides the default."""
        raw = _minimal_raw()
        raw["evaluation"] = {"naive_period": 24}
        assert PipelineConfig.model_validate(raw).evaluation.naive_period == 24

    @pytest.mark.parametrize("field", [{"naive_period": 0}, {"naive_period": -168}])
    def test_non_positive_naive_period_raises(self, field):
        """Negative: naive_period is a PositiveInt count of native steps."""
        raw = _minimal_raw()
        raw["evaluation"] = field
        with pytest.raises(ValidationError):
            PipelineConfig.model_validate(raw)

    def test_sample_week_parses_to_date(self):
        """Positive: the YAML ISO week-start string parses to datetime.date."""
        raw = _minimal_raw()
        raw["evaluation"] = {"sample_week": "2024-03-04"}
        cfg = PipelineConfig.model_validate(raw)
        assert cfg.evaluation.sample_week == date(2024, 3, 4)


# ---------------------------------------------------------------------------
# Section models used directly by consumers
# ---------------------------------------------------------------------------
class TestSectionModels:
    def test_data_config_split_dates_parsed_to_date(self):
        """Positive: YAML date strings are parsed to datetime.date."""
        data = DataConfig.model_validate(
            {
                "target_col": "price_eur_mwh",
                "train_end": "2023-12-31",
                "val_end": "2024-01-01",
            }
        )
        assert data.train_end == date(2023, 12, 31)
        assert isinstance(data.train_end, date)

    def test_temporal_pandas_freq_mapping(self):
        """Positive: each resolution maps to its pandas frequency alias."""
        assert TemporalConfig(resolution="hourly").pandas_freq == "h"
        assert TemporalConfig(resolution="daily").pandas_freq == "D"
        assert TemporalConfig(resolution="weekly").pandas_freq == "W"

    def test_model_config_dotted_path(self):
        """Positive: dotted model type is accepted and params kept."""
        model = ModelConfig(type="xgboost.XGBRegressor", params={"n_estimators": 5})
        assert model.type == "xgboost.XGBRegressor"
        assert model.params == {"n_estimators": 5}

    def test_logging_config_default_file_is_none(self):
        """Positive: LoggingConfig.file defaults to None (DEFAULT_LOG_FILE)."""
        assert LoggingConfig().file is None
        assert LoggingConfig().level == "INFO"


# ---------------------------------------------------------------------------
# EntsoeConfig bidding-zone normalization
# ---------------------------------------------------------------------------
class TestEntsoeConfigZone:
    def test_zone_normalized(self):
        """Positive: whitespace/case normalize to the canonical code."""
        cfg = EntsoeConfig.model_validate(
            {"bidding_zone": " pl ", "start_date": "2024-01-01"}
        )
        assert cfg.bidding_zone == "PL"

    @pytest.mark.parametrize("bad", ["   ", None, 123])
    def test_zone_rejects_empty_or_non_string(self, bad):
        """Negative: empty or non-string zones fail as ValidationError."""
        with pytest.raises(ValidationError, match="bidding_zone"):
            EntsoeConfig.model_validate(
                {"bidding_zone": bad, "start_date": "2024-01-01"}
            )


# ---------------------------------------------------------------------------
# Cross-package contract: SupportedMetric vs compute_metrics
# ---------------------------------------------------------------------------
class TestSupportedMetricContract:
    @pytest.mark.parametrize("metric", sorted(SUPPORTED_METRICS))
    def test_compute_metrics_implements_every_supported_metric(self, metric):
        """Contract: compute_metrics produces a value for every Literal member.

        The scaled metrics (rmae/mase) additionally need ``naive_period``/
        ``y_train``, so the window inputs are always passed
        here — they are inert for mae/rmse/smape/r2.
        """
        y_true = [1.0, 2.0, 3.0, 4.0]
        y_pred = [1.5, 2.5, 2.0, 3.0]
        result = compute_metrics(
            y_true,
            y_pred,
            [metric],
            y_train=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            naive_period=2,
        )
        assert metric in result


# ---------------------------------------------------------------------------
# mlflow.run_tags — reserved-key gate
# ---------------------------------------------------------------------------
class TestMlflowRunTags:
    """``mlflow.run_tags`` — disjoint from the pipeline-written tags."""

    def test_default_is_empty(self):
        """Positive: no run_tags by default — nothing extra logged."""
        assert MlflowConfig().run_tags == {}

    def test_convention_keys_pass(self):
        """Positive: exp_id/series are convention keys and are accepted."""
        mlflow = MlflowConfig(run_tags={"exp_id": "EXP-010", "series": "B"})
        assert mlflow.run_tags == {"exp_id": "EXP-010", "series": "B"}

    @pytest.mark.parametrize("key", sorted(RESERVED_RUN_TAGS))
    def test_reserved_key_rejected_at_load(self, key):
        """Negative: each pipeline-owned key fails at load, naming the key."""
        with pytest.raises(ValidationError) as exc:
            MlflowConfig(run_tags={key: "forged"})
        # The offending key is named so the author knows which entry to fix.
        assert key in str(exc.value)

    def test_reserved_set_is_the_six_pipeline_tags(self):
        """The reserved set is exactly the tags the pipeline writes itself.

        Pinned so adding a pipeline tag without reserving it here is caught.
        """
        assert RESERVED_RUN_TAGS == {
            "stage",
            "params_hash",
            "git_commit",
            "manifest_sha256",
            "superset_path",
            "superset_materialisation_hash",
        }

    def test_reserved_key_rejected_through_full_config(self):
        """Negative: the gate fires on a whole-config load, not just MlflowConfig."""
        with pytest.raises(ValidationError):
            PipelineConfig.model_validate(
                {
                    "data": {
                        "target_col": "price_eur_mwh",
                        "train_end": "2023-12-31",
                        "val_end": "2024-01-01",
                    },
                    "model": {"type": "sklearn.dummy.DummyRegressor"},
                    "mlflow": {"run_tags": {"stage": "4"}},
                }
            )


class TestMlflowPromotion:
    """``mlflow.challenger_alias`` and ``mlflow.promotion``."""

    def test_defaults(self):
        """Positive: challenger alias and the gate defaults."""
        mlflow = MlflowConfig()
        assert mlflow.challenger_alias == "challenger"
        assert mlflow.promotion.dm_alpha == 0.05
        assert mlflow.promotion.dm_mode == "trajectory"
        assert mlflow.promotion.require_lower_mae is True

    def test_custom_values(self):
        """Positive: the gate is configurable."""
        mlflow = MlflowConfig(
            challenger_alias="candidate",
            promotion={"dm_alpha": 0.1, "dm_mode": "one_step"},
        )
        assert mlflow.challenger_alias == "candidate"
        assert mlflow.promotion.dm_mode == "one_step"

    def test_same_aliases_rejected(self):
        """Negative: the challenger alias cannot equal the champion alias."""
        with pytest.raises(ValidationError, match="must differ"):
            MlflowConfig(challenger_alias="champion")

    @pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1])
    def test_alpha_bounds(self, alpha):
        """Negative: dm_alpha must lie strictly between 0 and 1."""
        with pytest.raises(ValidationError):
            MlflowConfig(promotion={"dm_alpha": alpha})

    def test_unknown_promotion_key_rejected(self):
        """Negative: typos in the gate fail at load."""
        with pytest.raises(ValidationError):
            MlflowConfig(promotion={"dm_alfa": 0.05})


class TestServingModelAlias:
    """``serving.model_alias`` is deprecated; ``mlflow.champion_alias`` is the key."""

    def test_logged_configs_with_the_key_still_validate(self):
        """Positive: a run's logged config with the matching key is accepted."""
        raw = {**_minimal_raw(), "serving": {"model_alias": "champion"}}
        cfg = PipelineConfig.model_validate(raw)
        assert cfg.mlflow.champion_alias == "champion"
        assert not hasattr(cfg.serving, "model_alias")

    def test_matching_a_custom_champion_alias(self):
        """Positive: equal to a renamed champion alias is accepted."""
        raw = {
            **_minimal_raw(),
            "mlflow": {"champion_alias": "prod"},
            "serving": {"model_alias": "prod"},
        }
        assert PipelineConfig.model_validate(raw).mlflow.champion_alias == "prod"

    def test_a_different_alias_is_rejected(self):
        """Negative: readers and writers can never point at different aliases."""
        raw = {**_minimal_raw(), "serving": {"model_alias": "staging"}}
        with pytest.raises(ValidationError, match="must equal mlflow.champion_alias"):
            PipelineConfig.model_validate(raw)


class TestDataDateCol:
    """``data.date_col`` is deprecated; the timestamp column is fixed."""

    def test_logged_configs_with_the_key_still_validate(self):
        """Positive: a run's logged config with ``date_col: timestamp`` is accepted."""
        raw = _minimal_raw()
        raw["data"]["date_col"] = "timestamp"
        cfg = PipelineConfig.model_validate(raw)
        assert not hasattr(cfg.data, "date_col")
        assert "date_col" not in cfg.model_dump()["data"]

    def test_another_column_name_is_rejected(self):
        """Negative: the timestamp column cannot be renamed."""
        raw = _minimal_raw()
        raw["data"]["date_col"] = "ts"
        with pytest.raises(ValidationError, match="data.date_col"):
            PipelineConfig.model_validate(raw)


class TestMonitoringConfig:
    """``monitoring`` — the drift check."""

    def test_defaults(self):
        """Positive: off after train, 28-day window, fail at 15 % out of range."""
        monitoring = PipelineConfig.model_validate(_minimal_raw()).monitoring
        assert monitoring == MonitoringConfig()
        assert monitoring.run_after_train is False
        assert monitoring.current_window_days == 28
        assert monitoring.oor_share_fail == 0.15
        assert monitoring.report_dir == "reports/monitoring/"

    def test_custom_values(self):
        """Positive: every key is configurable from YAML."""
        raw = _minimal_raw()
        raw["monitoring"] = {
            "run_after_train": True,
            "current_window_days": 7,
            "oor_share_fail": 1.0,
            "report_dir": "out/drift/",
        }
        monitoring = PipelineConfig.model_validate(raw).monitoring
        assert monitoring.run_after_train is True
        assert monitoring.current_window_days == 7
        assert monitoring.oor_share_fail == 1.0

    @pytest.mark.parametrize(
        "bad",
        [
            {"oor_share_fail": 0.0},
            {"oor_share_fail": 1.1},
            {"current_window_days": 0},
        ],
    )
    def test_bounds(self, bad):
        """Negative: share in (0, 1], a positive window."""
        with pytest.raises(ValidationError):
            MonitoringConfig(**bad)

    def test_unknown_key_rejected(self):
        """Negative: typos fail at load."""
        with pytest.raises(ValidationError):
            MonitoringConfig(window_days=7)


class TestServingForecastConfig:
    """``serving.forecast`` — the information store and its fetch window."""

    def test_defaults(self):
        """Positive: data/store/, derived past days, 2 days ahead, 6 h stale."""
        forecast = PipelineConfig.model_validate(_minimal_raw()).serving.forecast
        assert forecast == ServingForecastConfig()
        assert forecast.store_dir == "data/store/"
        assert forecast.inputs_dir == "data/serving/inputs/"
        assert forecast.log_dir == "data/serving/forecasts/"
        assert forecast.weather_past_days is None
        assert forecast.weather_forecast_days == 2
        assert forecast.max_stale_hours == 6
        assert forecast.collect_entsoe_forecasts is True

    def test_custom_values(self):
        """Positive: every key is configurable from YAML."""
        raw = _minimal_raw()
        raw["serving"] = {
            "forecast": {
                "store_dir": "x/",
                "weather_past_days": 10,
                "weather_forecast_days": 0,
                "max_stale_hours": 0,
            }
        }
        forecast = PipelineConfig.model_validate(raw).serving.forecast
        assert (forecast.weather_past_days, forecast.weather_forecast_days) == (10, 0)

    @pytest.mark.parametrize(
        "bad",
        [
            {"weather_past_days": 0},
            {"weather_past_days": 71},
            {"weather_forecast_days": 16},
            {"max_stale_hours": -1},
            {"past_days": 3},
        ],
    )
    def test_bounds_and_unknown_keys(self, bad):
        """Negative: what the forecast API cannot serve, and typos, fail at load."""
        with pytest.raises(ValidationError):
            ServingForecastConfig(**bad)


# ---------------------------------------------------------------------------
# features.forecast leaves
# ---------------------------------------------------------------------------
class TestForecastFeatures:
    """``features.forecast`` — leaves, dependencies, the lead-0 rule."""

    @staticmethod
    def _raw(forecast: dict, **extra) -> dict:
        raw = _minimal_raw()
        raw["features"] = {
            "external": {
                "load": {"enabled": True},
                "generation": {"enabled": True, "sources": ["solar", "wind"]},
            },
            "forecast": forecast,
        }
        raw.update(extra)
        return raw

    _ALL = {
        "weather": {"enabled": True},
        "load": {"enabled": True},
        "implied": {"enabled": True},
    }

    def test_defaults_disabled(self):
        """Positive: the area is off by default, JMA day-2 pinned."""
        forecast = PipelineConfig.model_validate(_minimal_raw()).features.forecast
        assert not forecast.enabled
        assert (forecast.weather.model, forecast.weather.lead_days) == ("jma_gsm", 2)
        assert forecast.implied.cf_window_hours == 672
        assert forecast.load.dev_gap_hours == 48

    def test_all_leaves_with_their_sources(self):
        """Positive: every leaf with load and wind/solar acquired."""
        cfg = PipelineConfig.model_validate(self._raw(self._ALL))
        assert cfg.features.forecast.enabled

    def test_implied_needs_weather(self):
        """Negative: no proxies, no implied generation."""
        with pytest.raises(ValidationError, match="forecast.weather"):
            PipelineConfig.model_validate(self._raw({"implied": {"enabled": True}}))

    def test_solar_proxy_needs_cloud_cover(self):
        """Negative: the solar proxy is built from the cloud cover."""
        with pytest.raises(ValidationError, match="cloud_cover"):
            weather = {"enabled": True, "variables": ["wind_speed_10m"]}
            PipelineConfig.model_validate(self._raw({"weather": weather}))

    def test_load_forecast_needs_actual_load(self):
        """Negative: the deviation compares with the actual load."""
        raw = _minimal_raw()
        raw["features"] = {"forecast": {"load": {"enabled": True}}}
        with pytest.raises(ValidationError, match="external.load"):
            PipelineConfig.model_validate(raw)

    def test_implied_needs_wind_and_solar(self):
        """Negative: the capacity factors need observed wind and solar."""
        raw = self._raw(self._ALL)
        raw["features"]["external"]["generation"]["sources"] = ["coal"]
        with pytest.raises(ValidationError, match="wind and solar"):
            PipelineConfig.model_validate(raw)

    def test_gap_reaches_back_past_the_cutoff(self):
        """Negative: a window ending less than a day before the hour could
        include hours after the cutoff."""
        raw = self._raw({"load": {"enabled": True, "dev_gap_hours": 12}})
        with pytest.raises(ValidationError, match="dev_gap_hours"):
            PipelineConfig.model_validate(raw)

    @pytest.mark.parametrize(
        ("temporal", "match"),
        [
            ({"resolution": "daily", "target_aggregation": "mean"}, "hourly"),
            ({"strategy": "shared", "horizon": 48}, "horizon <= 24"),
            ({"strategy": "native", "horizon": 48}, "horizon <= 24"),
        ],
    )
    def test_lead_zero_only(self, temporal, match):
        """Negative: a target-aligned forecast beyond D is not known at the origin."""
        raw = self._raw({"load": {"enabled": True}}, temporal=temporal)
        with pytest.raises(ValidationError, match=match):
            PipelineConfig.model_validate(raw)

    @pytest.mark.parametrize(
        "temporal",
        [
            {"strategy": "shared", "horizon": 24},
            {"strategy": "direct", "horizon": 24},
            {"strategy": "native", "horizon": 24},
            {"strategy": "single_step", "horizon": 48},
        ],
    )
    def test_served_strategies(self, temporal):
        """Positive: one delivery day per origin (single_step ignores horizon)."""
        PipelineConfig.model_validate(
            self._raw({"load": {"enabled": True}}, temporal=temporal)
        )


class TestSequenceServing:
    """Sequence model types may be served; torch's thread count is bounded."""

    @pytest.mark.parametrize("model_type", ["lstm", "tft"])
    def test_default_model_type_allowed(self, model_type):
        """Positive: a sequence model may be the serving default."""
        raw = _minimal_raw()
        raw["serving"] = {"default_model_type": model_type}
        cfg = PipelineConfig.model_validate(raw)
        assert cfg.serving.default_model_type == model_type

    def test_supported_model_types_allowed(self):
        """Positive: lstm and tft among the served types."""
        raw = _minimal_raw()
        raw["mlflow"] = {"supported_model_types": ["xgboost", "lstm", "tft"]}
        cfg = PipelineConfig.model_validate(raw)
        assert cfg.mlflow.supported_model_types[-1] == "tft"

    @pytest.mark.parametrize(
        ("threads", "ok"), [(1, True), (64, True), (0, False), (65, False)]
    )
    def test_torch_threads_bounds(self, threads, ok):
        """Positive/negative: 1..64 threads."""
        raw = _minimal_raw()
        raw["serving"] = {"torch_threads": threads}
        if ok:
            assert PipelineConfig.model_validate(raw).serving.torch_threads == threads
        else:
            with pytest.raises(ValidationError, match="torch_threads"):
                PipelineConfig.model_validate(raw)

    def test_training_a_sequence_model_allowed(self):
        """Positive: model.type may still be a sequence wrapper."""
        raw = _minimal_raw()
        raw["model"] = {
            "type": "src.training.wrappers.tft.TFTRegressor",
            "model_type": "tft",
        }
        assert PipelineConfig.model_validate(raw).model.model_type == "tft"


# ---------------------------------------------------------------------------
# active config path resolution (--config / $ENERGY_FORECAST_CONFIG)
# ---------------------------------------------------------------------------
class TestConfigPathResolution:
    """``get_active_config_path`` precedence: argument > env var > default."""

    def test_default_is_params_yaml(self, monkeypatch):
        """Positive: nothing set resolves to params.yaml."""
        monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
        assert get_active_config_path() == "params.yaml"

    def test_env_var_used(self, monkeypatch):
        """Positive: the env var redirects the active config."""
        monkeypatch.setenv(CONFIG_ENV_VAR, "configs/x.yaml")
        assert get_active_config_path() == "configs/x.yaml"

    def test_explicit_argument_wins(self, monkeypatch):
        """Positive: an explicit path beats the env var."""
        monkeypatch.setenv(CONFIG_ENV_VAR, "configs/x.yaml")
        assert get_active_config_path("other.yaml") == "other.yaml"

    def test_blank_env_var_ignored(self, monkeypatch):
        """Negative: a whitespace-only env var falls back to the default."""
        monkeypatch.setenv(CONFIG_ENV_VAR, "  ")
        assert get_active_config_path() == "params.yaml"

    def test_load_config_follows_env_var(self, monkeypatch, tmp_path):
        """Positive: load_config() with no argument loads the env-var file."""
        cfg_path = tmp_path / "exp.yaml"
        cfg_path.write_text(yaml.safe_dump(_minimal_raw()))
        monkeypatch.setenv(CONFIG_ENV_VAR, str(cfg_path))
        assert load_config().model.type == "sklearn.dummy.DummyRegressor"

    def test_load_config_missing_env_target_raises(self, monkeypatch, tmp_path):
        """Negative: an env var pointing nowhere raises FileNotFoundError."""
        monkeypatch.setenv(CONFIG_ENV_VAR, str(tmp_path / "missing.yaml"))
        with pytest.raises(FileNotFoundError):
            load_config()
