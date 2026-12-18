"""config — Typed pipeline configuration (pydantic schema + YAML loader).

Public API:
- ``load_config(path=None) -> PipelineConfig`` — read + validate the active
  config (explicit path > ``$ENERGY_FORECAST_CONFIG`` > ``params.yaml``).
- ``get_active_config_path(path=None)`` — that resolution on its own.
- ``PipelineConfig`` and the section models (``DataConfig``,
  ``ModelConfig``, ...) — the validated configuration shape.

The ``models`` package is a strict leaf (imports nothing from ``src``); every
other package may import from here without cycle risk.
"""

from src.config.loader import CONFIG_ENV_VAR, get_active_config_path, load_config
from src.config.models import (
    CalendarBasicConfig,
    CalendarConfig,
    CalendarHolidayAdjacentConfig,
    DataConfig,
    EntsoeConfig,
    EvaluationConfig,
    ExternalConfig,
    ExternalCrossBorderConfig,
    ExternalGenerationConfig,
    ExternalLoadConfig,
    FeaturesConfig,
    FeatureSelection,
    LoggingConfig,
    MlflowConfig,
    ModelConfig,
    PipelineConfig,
    PromotionConfig,
    SeasonalConfig,
    ServingConfig,
    SplitConfig,
    TargetConfig,
    TargetDerivativeConfig,
    TargetRecentConfig,
    TargetRollingConfig,
    TargetSeasonalConfig,
    TemporalConfig,
    WeatherConfig,
    WeatherDerivativeConfig,
    WeatherLevelConfig,
)

__all__ = [
    "CONFIG_ENV_VAR",
    "CalendarBasicConfig",
    "CalendarConfig",
    "CalendarHolidayAdjacentConfig",
    "DataConfig",
    "EntsoeConfig",
    "EvaluationConfig",
    "ExternalConfig",
    "ExternalCrossBorderConfig",
    "ExternalGenerationConfig",
    "ExternalLoadConfig",
    "FeatureSelection",
    "FeaturesConfig",
    "LoggingConfig",
    "MlflowConfig",
    "ModelConfig",
    "PipelineConfig",
    "PromotionConfig",
    "SeasonalConfig",
    "ServingConfig",
    "SplitConfig",
    "TargetConfig",
    "TargetDerivativeConfig",
    "TargetRecentConfig",
    "TargetRollingConfig",
    "TargetSeasonalConfig",
    "TemporalConfig",
    "WeatherConfig",
    "WeatherDerivativeConfig",
    "WeatherLevelConfig",
    "get_active_config_path",
    "load_config",
]
