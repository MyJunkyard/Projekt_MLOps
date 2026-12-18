"""config/models — Pydantic schema of ``params.yaml``.

The single source of truth for the configuration *shape*: every key in
``params.yaml`` has a typed field here, and unknown keys are rejected
(``extra="forbid"``) so typos fail at load time instead of mid-run.
``params.yaml`` remains the source of truth for the *values*.

One module per section: ``vocabulary`` (shared Literals), ``base``
(``StrictModel``), ``data`` (``data``, ``temporal``), ``features``,
``training`` (``model``, ``evaluation``, ``mlflow``), ``serving``
(``serving``, ``monitoring``) and ``root`` (``logging``,
``PipelineConfig``). Every name is re-exported here; import from
``src.config.models``.

Layering rule: this package is a strict leaf — its modules import nothing
from ``src`` outside it (only stdlib + pydantic). Every other package may
depend on it; nothing it depends on can depend back, so import cycles are
structurally impossible.

Design notes:

- **Required vs defaulted fields.** Only fields with no sensible default
  are required (``data.target_col``, ``model.type``, and ``data.train_end``
  / ``data.val_end`` under a fixed split); everything else defaults to its
  effective value
  (e.g. a missing ``mlflow.promote_to_production`` means "only the
  promotion gate moves the champion").
- **Dates are ``datetime.date``.** Pydantic parses the YAML strings once
  at load time; ``pd.Timestamp(d, tz="UTC")`` and entsoe-py both accept
  ``date`` objects directly.
- **Sub-config signatures.** Consumer functions take the narrowest
  sub-model they consume (``DataConfig``, ``ModelConfig``, ...) rather
  than the whole ``PipelineConfig`` — dependencies stay explicit.
"""

from src.config.models.base import StrictModel
from src.config.models.data import DataConfig, EntsoeConfig, SplitConfig, TemporalConfig
from src.config.models.features import (
    LOAD_COLUMN,
    MAX_PUBLICATION_LAG_HOURS,
    RES_SHARE_COLUMN,
    RESIDUAL_LOAD_COLUMN,
    SIGNED_FLOW_PREFIX,
    CalendarBasicConfig,
    CalendarConfig,
    CalendarHolidayAdjacentConfig,
    ExternalConfig,
    ExternalCrossBorderConfig,
    ExternalGenerationConfig,
    ExternalLoadConfig,
    ExternalRelativeConfig,
    ExternalResidualConfig,
    ExternalResidualRelativeConfig,
    FeatureLeaf,
    FeaturesConfig,
    FeatureSelection,
    ForecastConfig,
    ForecastImpliedConfig,
    ForecastLoadConfig,
    ForecastWeatherConfig,
    SeasonalConfig,
    TargetConfig,
    TargetDerivativeConfig,
    TargetRecentConfig,
    TargetRollingConfig,
    TargetScaleConfig,
    TargetSeasonalConfig,
    WeatherConfig,
    WeatherDerivativeConfig,
    WeatherLevelConfig,
    flow_column,
)
from src.config.models.root import LoggingConfig, PipelineConfig
from src.config.models.serving import (
    MAX_WEATHER_FORECAST_DAYS,
    MAX_WEATHER_PAST_DAYS,
    MonitoringConfig,
    ServingConfig,
    ServingForecastConfig,
    ServingValidationConfig,
)
from src.config.models.training import (
    RESERVED_RUN_TAGS,
    EvaluationConfig,
    EvaluationDiagnosticsConfig,
    MlflowConfig,
    ModelConfig,
    PromotionConfig,
    TargetTransformConfig,
    TargetTransformKind,
)
from src.config.models.vocabulary import (
    SUPPORTED_METRICS,
    CrossBorderZone,
    DMMode,
    FillMethod,
    ForecastStrategy,
    ForecastWeatherModel,
    ForecastWeatherVariable,
    GenerationSource,
    LogLevel,
    SplitMode,
    SupportedMetric,
    TargetAggregation,
    TemporalResolution,
    WeatherVariable,
)

__all__ = [
    "CalendarBasicConfig",
    "CalendarConfig",
    "CalendarHolidayAdjacentConfig",
    "CrossBorderZone",
    "DMMode",
    "DataConfig",
    "EntsoeConfig",
    "EvaluationConfig",
    "EvaluationDiagnosticsConfig",
    "ExternalConfig",
    "ExternalCrossBorderConfig",
    "ExternalGenerationConfig",
    "ExternalLoadConfig",
    "ExternalRelativeConfig",
    "ExternalResidualConfig",
    "ExternalResidualRelativeConfig",
    "FeatureLeaf",
    "FeatureSelection",
    "FeaturesConfig",
    "FillMethod",
    "ForecastConfig",
    "ForecastImpliedConfig",
    "ForecastLoadConfig",
    "ForecastStrategy",
    "ForecastWeatherConfig",
    "ForecastWeatherModel",
    "ForecastWeatherVariable",
    "GenerationSource",
    "LOAD_COLUMN",
    "LogLevel",
    "LoggingConfig",
    "MAX_PUBLICATION_LAG_HOURS",
    "MAX_WEATHER_FORECAST_DAYS",
    "MAX_WEATHER_PAST_DAYS",
    "MlflowConfig",
    "ModelConfig",
    "MonitoringConfig",
    "PipelineConfig",
    "PromotionConfig",
    "RESERVED_RUN_TAGS",
    "RESIDUAL_LOAD_COLUMN",
    "RES_SHARE_COLUMN",
    "SIGNED_FLOW_PREFIX",
    "SUPPORTED_METRICS",
    "SeasonalConfig",
    "ServingConfig",
    "ServingForecastConfig",
    "ServingValidationConfig",
    "SplitConfig",
    "SplitMode",
    "StrictModel",
    "SupportedMetric",
    "TargetAggregation",
    "TargetConfig",
    "TargetDerivativeConfig",
    "TargetRecentConfig",
    "TargetRollingConfig",
    "TargetScaleConfig",
    "TargetSeasonalConfig",
    "TargetTransformConfig",
    "TargetTransformKind",
    "TemporalConfig",
    "TemporalResolution",
    "WeatherConfig",
    "WeatherDerivativeConfig",
    "WeatherLevelConfig",
    "WeatherVariable",
    "flow_column",
]
