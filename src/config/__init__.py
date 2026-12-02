"""config — Typed pipeline configuration (pydantic schema + YAML loader).

Public API:
- ``load_config(path=None) -> PipelineConfig`` — read + validate the active
  config (explicit path > ``$ENERGY_FORECAST_CONFIG`` > ``params.yaml``).
- ``get_active_config_path(path=None)`` — that resolution on its own.
- ``PipelineConfig`` and the section models (``DataConfig``,
  ``ModelConfig``, ...) — the validated configuration shape.

``models.py`` is a strict leaf (imports nothing from ``src``); every
other package may import from here without cycle risk.
"""

from src.config.loader import CONFIG_ENV_VAR, get_active_config_path, load_config
from src.config.models import (
    CalendarConfig,
    CrossBorderFlowsConfig,
    DataConfig,
    DerivativesConfig,
    EntsoeConfig,
    EvaluationConfig,
    FeaturesConfig,
    FeatureSelection,
    GenerationMixConfig,
    LagsConfig,
    LoggingConfig,
    MlflowConfig,
    ModelConfig,
    PipelineConfig,
    ServingConfig,
    TemporalConfig,
    WeatherConfig,
    WeatherDerivativesConfig,
)

__all__ = [
    "CONFIG_ENV_VAR",
    "CalendarConfig",
    "CrossBorderFlowsConfig",
    "DataConfig",
    "DerivativesConfig",
    "EntsoeConfig",
    "EvaluationConfig",
    "FeatureSelection",
    "FeaturesConfig",
    "GenerationMixConfig",
    "LagsConfig",
    "LoggingConfig",
    "MlflowConfig",
    "ModelConfig",
    "PipelineConfig",
    "ServingConfig",
    "TemporalConfig",
    "WeatherConfig",
    "WeatherDerivativesConfig",
    "get_active_config_path",
    "load_config",
]
