"""serving/registry.py — A registered model with everything needed to forecast with it.

:func:`load_served_model` resolves a registered model's alias (the champion
by default) to its training run and loads, from that run:

- the model itself, in the sklearn flavour every model is logged with
  (``evaluation.reporting.load_model_from_registry``), so ``DirectEnsemble``
  and the target-transform wrappers keep their own methods;
- the run's **logged config** (``config/params.yaml``): the feature tree,
  target and zone the features must be rebuilt with — never the server's
  ``params.yaml``, so a promotion cannot leave the server with mismatched
  features;
- the run's **feature schema** (``config/features_schema.json``): its input
  columns in training order and their alignments and sources;
- the strategy and horizon it was trained with (run params).

A sequence model (LSTM, TFT) is prepared at load: torch gets
``serving.torch_threads`` threads and the network is rebuilt from its
weights, so a missing ``deep`` extra or a broken model fails at load
(:class:`ModelDependencyError`) and not at the first request.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from typing import Any

import mlflow
import yaml
from pydantic import ValidationError

from src.common.errors import ConfigError
from src.common.mlflow_errors import alias_version, is_not_found, unavailable
from src.common.schema import FeatureSchema
from src.common.schema_artifact import read_feature_schema
from src.config.models import PipelineConfig
from src.evaluation.reporting import (
    LOGGED_CONFIG,
    get_run_temporal,
    load_model_from_registry,
)
from src.features.lookback import encoder_context_hours
from src.training.horizon import HORIZON_STEP_COL
from src.training.sequence import requires_context

MODULE_LOGGER_NAME = "src.serving.registry"
logger = logging.getLogger(MODULE_LOGGER_NAME)


class RunConfigError(RuntimeError):
    """A run's logged config is missing or no longer validates."""


class ModelDependencyError(ConfigError, RuntimeError):
    """The model needs an optional extra that is not installed."""


def _dependency_error(model_type: str, exc: ImportError) -> ModelDependencyError:
    """A :class:`ModelDependencyError` naming the extras to install."""
    return ModelDependencyError(
        f"{model_type} needs packages that are not installed ({exc}); build the "
        "image with EXTRAS=models,deep (the default) or install the extras with "
        "`pip install -e \".[models,deep]\"`"
    )


def _prepare_sequence_model(model: Any, model_type: str, threads: int) -> None:
    """Set torch's thread count and rebuild the network (``prepare``).

    Raises:
        ModelDependencyError: Without torch or the wrapper's libraries.
    """
    try:
        import torch

        torch.set_num_threads(threads)
        model.prepare()
    except ImportError as exc:
        raise _dependency_error(model_type, exc) from exc


@dataclass(frozen=True)
class ServedModel:
    """A loaded model and the provenance its forecasts need.

    Attributes:
        model_type: Registered-model name (the model-type key).
        version: Registered version, or ``None`` when loaded by run id.
        run_id: The training run.
        model: The estimator (sklearn flavour).
        run_cfg: The run's logged config, with ``temporal`` set to the
            strategy and horizon the run was trained with.
        schema: The run's feature schema (``horizon_step`` excluded).
        feature_cols: The model's input columns in training order (with
            ``horizon_step`` for ``shared``).
        tags: The model-version tags.
        predict_lock: Serialises a sequence model's predict (the TFT attaches
            a trainer to its network for every call).
    """

    model_type: str
    version: str | None
    run_id: str
    model: Any
    run_cfg: PipelineConfig
    schema: FeatureSchema
    feature_cols: list[str]
    tags: dict[str, str] = field(default_factory=dict)
    predict_lock: threading.Lock = field(
        default_factory=threading.Lock, compare=False, repr=False
    )

    @property
    def strategy(self) -> str:
        """The forecasting strategy the run was trained with."""
        return self.run_cfg.temporal.strategy

    @property
    def horizon(self) -> int:
        """The number of steps per origin."""
        return self.run_cfg.temporal.horizon

    @property
    def base_cols(self) -> list[str]:
        """The superset columns of the input (``horizon_step`` excluded)."""
        return [c for c in self.feature_cols if c != HORIZON_STEP_COL]

    @property
    def encoder_length(self) -> int:
        """Rows of history a sequence model reads before ``D`` (0: tabular)."""
        if not requires_context(self.model):
            return 0
        return int(self.model.encoder_length)

    @property
    def context_hours(self) -> int:
        """Hours before ``D`` whose features the model reads (whole days)."""
        return encoder_context_hours(self.encoder_length)


def load_run_config(run_id: str) -> PipelineConfig:
    """The config a run was trained with.

    Args:
        run_id: The training run.

    Returns:
        The validated logged config.

    Raises:
        RunConfigError: If the artifact is missing or no longer validates
            against the current config schema (retrain the model).
        TrackingUnavailableError: If MLflow could not be asked.
    """
    try:
        text = mlflow.artifacts.load_text(f"runs:/{run_id}/{LOGGED_CONFIG}")
    except Exception as exc:  # noqa: BLE001 - classified: absent vs unavailable
        if is_not_found(exc):
            raise RunConfigError(
                f"run {run_id} has no readable {LOGGED_CONFIG}: {exc}"
            ) from exc
        raise unavailable(exc, f"for the config of run {run_id}") from exc
    try:
        return PipelineConfig.model_validate(yaml.safe_load(text) or {})
    except ValidationError as exc:
        raise RunConfigError(
            f"the logged config of run {run_id} does not validate against the "
            f"current config schema — retrain the model: {exc}"
        ) from exc


def load_served_model(
    cfg: PipelineConfig,
    model_type: str | None = None,
    run_id: str | None = None,
) -> ServedModel:
    """Load a registered model (or a given run) with its provenance.

    Args:
        cfg: Server config (``mlflow``, ``mlflow.champion_alias``,
            ``serving.default_model_type``).
        model_type: Registered model (default ``serving.default_model_type``).
        run_id: Load this run instead of the alias (backfills, tests).

    Returns:
        The :class:`ServedModel`.

    Raises:
        RunConfigError: If the run's logged config is unusable.
        ValueError: If the run has no feature schema.
        ModelDependencyError: If the model needs an extra that is not
            installed (``models`` or ``deep``).
    """
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    name = model_type or cfg.serving.default_model_type
    version: str | None = None
    tags: dict[str, str] = {}
    if run_id is None:
        alias = cfg.mlflow.champion_alias
        info = alias_version(mlflow.MlflowClient(), name, alias)
        if info is None:
            raise ValueError(f"model {name} has no {alias!r} alias")
        version, run_id, tags = (
            str(info.version),
            str(info.run_id),
            dict(info.tags or {}),
        )
    run_cfg = load_run_config(run_id)
    strategy, horizon = get_run_temporal(run_cfg, run_id)
    run_cfg = run_cfg.model_copy(
        update={
            "temporal": run_cfg.temporal.model_copy(
                update={"strategy": strategy, "horizon": horizon}
            )
        }
    )
    schema = read_feature_schema(run_id, artifact_root=None)
    if schema is None:
        raise ValueError(f"run {run_id} has no feature schema artifact")
    feature_cols = schema.feature_names()
    try:
        model = load_model_from_registry(cfg, run_id=run_id)
    except ImportError as exc:
        raise _dependency_error(name, exc) from exc
    if requires_context(model):
        _prepare_sequence_model(model, name, cfg.serving.torch_threads)
    logger.info(
        "Loaded %s version %s (run %s, %s H=%d, %d features)",
        name,
        version,
        run_id,
        strategy,
        horizon,
        len(feature_cols),
    )
    return ServedModel(
        model_type=name,
        version=version,
        run_id=run_id,
        model=model,
        run_cfg=run_cfg,
        schema=schema.subset([c for c in feature_cols if c != HORIZON_STEP_COL]),
        feature_cols=feature_cols,
        tags=tags,
    )
