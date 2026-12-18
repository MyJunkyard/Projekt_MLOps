"""config/models/root.py — ``logging`` and the root ``PipelineConfig``."""

from __future__ import annotations

from typing import Any

from pydantic import field_validator, model_validator

from src.config.models.base import StrictModel
from src.config.models.data import DataConfig, TemporalConfig
from src.config.models.features import FeaturesConfig
from src.config.models.serving import MonitoringConfig, ServingConfig
from src.config.models.training import EvaluationConfig, MlflowConfig, ModelConfig
from src.config.models.vocabulary import LogLevel


class LoggingConfig(StrictModel):
    """``logging`` — level and optional log-file override."""

    level: LogLevel = "INFO"
    file: str | None = None

    @field_validator("level", mode="before")
    @classmethod
    def _level_case_insensitive(cls, v: object) -> object:
        """Accept ``debug``/``Debug``/... — normalize to the upper-case form."""
        if isinstance(v, str):
            return v.upper()
        return v


class PipelineConfig(StrictModel):
    """Root of the validated configuration (mirrors ``params.yaml``)."""

    data: DataConfig
    temporal: TemporalConfig = TemporalConfig()
    features: FeaturesConfig = FeaturesConfig()
    model: ModelConfig
    evaluation: EvaluationConfig = EvaluationConfig()
    mlflow: MlflowConfig = MlflowConfig()
    serving: ServingConfig = ServingConfig()
    monitoring: MonitoringConfig = MonitoringConfig()
    logging: LoggingConfig = LoggingConfig()

    @model_validator(mode="before")
    @classmethod
    def _drop_serving_model_alias(cls, data: Any) -> Any:
        """Accept the deprecated ``serving.model_alias`` and drop it.

        Every alias reader uses ``mlflow.champion_alias``. Configs logged with
        older runs still carry ``serving.model_alias``; it is accepted only
        when it names the same alias, so a run's logged config keeps
        validating and no reader can be pointed at a different alias.

        TODO: Stage 5 - reject the key once no registered model's logged
        config carries it.

        Raises:
            ValueError: If ``serving.model_alias`` differs from
                ``mlflow.champion_alias``.
        """
        if not isinstance(data, dict):
            return data
        serving = data.get("serving")
        if not isinstance(serving, dict) or "model_alias" not in serving:
            return data
        mlflow_section = data.get("mlflow")
        champion = (
            mlflow_section.get("champion_alias", "champion")
            if isinstance(mlflow_section, dict)
            else "champion"
        )
        if serving["model_alias"] != champion:
            raise ValueError(
                f"serving.model_alias ({serving['model_alias']!r}) is deprecated "
                f"and must equal mlflow.champion_alias ({champion!r}): every "
                "reader uses mlflow.champion_alias — remove serving.model_alias"
            )
        serving = {key: value for key, value in serving.items() if key != "model_alias"}
        return {**data, "serving": serving}

    @model_validator(mode="after")
    def _load_weighted_needs_load(self) -> "PipelineConfig":
        """A load-weighted daily/weekly target needs the load to weight with.

        Checked on the effective aggregation, so hourly configs (where the
        setting has no effect) do not need load.
        """
        if (
            self.temporal.effective_target_aggregation == "load_weighted"
            and not self.features.external.load.enabled
        ):
            raise ValueError(
                f"temporal.target_aggregation: load_weighted (the default) at "
                f"{self.temporal.resolution} resolution requires "
                "features.external.load.enabled: true — the hourly load is the "
                "weight. Enable load, or set temporal.target_aggregation: mean "
                "for the plain time-weighted average."
            )
        return self

    @model_validator(mode="after")
    def _target_transform_supported(self) -> "PipelineConfig":
        """``model.target_transform`` needs its statistics.

        Raises:
            ValueError: Without ``features.target.scale``, or with a window
                mismatch.
        """
        transform = self.model.target_transform
        if transform is None:
            return self
        scale = self.features.target.scale
        if not scale.enabled:
            raise ValueError(
                "model.target_transform requires features.target.scale.enabled: "
                "true — its rolling median/MAD are the normalisation statistics"
            )
        if scale.window_hours != transform.window_hours:
            raise ValueError(
                f"model.target_transform.window_hours ({transform.window_hours}) "
                f"must equal features.target.scale.window_hours "
                f"({scale.window_hours})"
            )
        return self

    @model_validator(mode="after")
    def _forecast_features_lead_zero(self) -> "PipelineConfig":
        """Forecast features are served for the first delivery day only.

        A target-aligned forecast for ``D + 1`` would be read from a row whose
        forecast was made after the origin. The encoder rows of ``native``
        models hold the forecasts made for their own, earlier days, all known
        at the origin.

        Raises:
            ValueError: For a non-hourly resolution or a multi-step horizon
                beyond 24 hours.
        """
        if not self.features.forecast.enabled:
            return self
        temporal = self.temporal
        if temporal.resolution != "hourly":
            raise ValueError("features.forecast.* needs temporal.resolution: hourly")
        if temporal.strategy != "single_step" and temporal.horizon > 24:
            raise ValueError(
                f"features.forecast.* needs temporal.horizon <= 24 (got "
                f"{temporal.horizon}): a forecast for a later delivery day is "
                "not known at the origin in its target-aligned form"
            )
        return self
