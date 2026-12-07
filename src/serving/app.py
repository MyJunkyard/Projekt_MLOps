"""serving/app.py — FastAPI serving endpoint for energy price forecasting.

Loads champion models from MLflow registry at startup and exposes:
- GET /health: health check with per-model versions
- POST /predict: accept feature dicts, return predictions
- POST /admin/reload: drop the cached models and reload the default type
  (after ``python -m src promote`` moved the champion alias)

Supports serving multiple model types from a single instance. The default model
type (cfg.serving.default_model_type) is eager-loaded at startup; other model
types are lazy-loaded on first request and cached.

Models this endpoint cannot serve are refused with HTTP 400 and listed
as ``unsupported`` in ``/health`` (never loaded, never retried):

- sequence models (``config.models.SEQUENCE_MODEL_TYPES``; model-version tag
  ``requires_context=true``) — they need a history window per request;
- multi-output models (tag ``output_horizon`` > 1, e.g. the ``direct``
  ensemble) — the response carries one value per row.

TODO: Stage 5 - serve both kinds via history context, timestamps and an
H-step response (docs/bugfix_tft_plan.md, "What TFT needs to work across the
whole pipeline").
"""

import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Protocol

import mlflow
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException

from src.common.logsetup import setup_logging
from src.common.schema import FeatureSchema
from src.config import load_config
from src.config.models import SEQUENCE_MODEL_TYPES
from src.serving.schemas import PredictRequest, PredictResponse
from src.serving.validation import (
    PredictionInputError,
    load_feature_schema,
    validate_feature_rows,
)

# Stable module name (not `__name__` — the FastAPI/uvicorn runner sets it to
# `"__main__"` or another name, which would bypass the configured src logger).
MODULE_LOGGER_NAME = "src.serving.app"
logger = logging.getLogger(MODULE_LOGGER_NAME)

# Global config (loaded at import; logging is configured in ``lifespan`` so
# importing the module creates no files).
cfg = load_config()

# Per-model-type caches: model_type -> model / version / feature_schema


class _PyFuncModel(Protocol):
    """Structural type for an MLflow-loaded model (exposes ``predict``)."""

    def predict(self, data: object) -> np.ndarray: ...


_models: dict[str, _PyFuncModel] = {}
_model_versions: dict[str, str] = {}
_feature_schemas: dict[str, FeatureSchema | None] = {}
#: model_type -> reason it cannot be served (see module docstring).
_unsupported: dict[str, str] = {}

_STAGE5_NOTE = (
    "serving support is planned for Stage 5 (history context, timestamps, "
    "H-step responses); the model trains and evaluates normally"
)


def unsupported_reason(tags: dict[str, str]) -> str | None:
    """Why a registered model version cannot be served, from its tags.

    Args:
        tags: Model-version tags written at training time
            (``training.registry`` ``model_tags``).

    Returns:
        A human-readable reason, or ``None`` when the model is servable.
    """
    if str(tags.get("requires_context", "")).lower() == "true":
        return (
            "sequence model: needs a history window (past features and "
            f"prices) per request — {_STAGE5_NOTE}"
        )
    try:
        output_horizon = int(tags.get("output_horizon", 1))
    except ValueError:
        output_horizon = 1
    if output_horizon > 1:
        return (
            f"multi-output model ({output_horizon} steps per row): /predict "
            f"returns one value per row — {_STAGE5_NOTE}"
        )
    return None


def _resolve_model_type(requested: str | None) -> str:
    """Resolve the model type for a request.

    Falls back to `cfg.serving.default_model_type` when not specified.
    Raises HTTPException(400) when the requested type is unknown.
    """
    model_type = requested or cfg.serving.default_model_type
    if model_type in SEQUENCE_MODEL_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Model type {model_type!r} cannot be served: sequence "
            f"models need a history window per request — {_STAGE5_NOTE}.",
        )
    if model_type not in cfg.mlflow.supported_model_types:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unknown model type {model_type!r}. Supported: "
                f"{cfg.mlflow.supported_model_types}"
            ),
        )
    return model_type


def _load_model_type(model_type: str) -> None:
    """Load the champion model for a given model type into the per-type cache.

    Retries with backoff (the registry may still be starting). The version's
    tags are read first: an unservable model (see :func:`unsupported_reason`)
    is recorded in ``_unsupported`` and never loaded. Safe to call multiple
    times — a no-op once cached or marked unsupported.
    """
    if model_type in _models or model_type in _unsupported:
        return

    alias = cfg.serving.model_alias
    max_attempts = 5
    delay_seconds = 2
    last_error = None

    for attempt in range(1, max_attempts + 1):
        try:
            client = mlflow.MlflowClient()
            version_info = client.get_model_version_by_alias(model_type, alias)
            reason = unsupported_reason(dict(version_info.tags or {}))
            if reason is not None:
                _unsupported[model_type] = reason
                _model_versions[model_type] = version_info.version
                logger.warning("Model %s is not servable: %s", model_type, reason)
                return
            model = mlflow.pyfunc.load_model(f"models:/{model_type}@{alias}")
            _models[model_type] = model
            _model_versions[model_type] = version_info.version
            _feature_schemas[model_type] = load_feature_schema(str(version_info.run_id))
            logger.info(
                "Model %s loaded successfully (version: %s)",
                model_type,
                _model_versions[model_type],
            )
            return
        except Exception as e:
            last_error = e
            if attempt < max_attempts:
                logger.warning(
                    "Model load attempt %d/%d for %s failed: %s. Retrying in %ds...",
                    attempt,
                    max_attempts,
                    model_type,
                    e,
                    delay_seconds,
                )
                time.sleep(delay_seconds)

    logger.error(
        "Could not load model %s after %d attempts: %s",
        model_type,
        max_attempts,
        last_error,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the default model type from MLflow registry on startup.

    Other model types are lazy-loaded on first /predict request.
    """
    # Configure the *package* logger by explicit name (never `__name__` — the
    # uvicorn runner may set it to "__main__"). Package scope so sibling module
    # loggers (schemas, validation) inherit handlers and level.
    setup_logging(cfg.logging, logger_name="src.serving")
    logger.info(
        "Loading default model type %s from MLflow registry",
        cfg.serving.default_model_type,
    )

    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI") or cfg.mlflow.tracking_uri
    mlflow.set_tracking_uri(tracking_uri)
    logger.debug("MLflow tracking URI: %s", tracking_uri)

    _load_model_type(cfg.serving.default_model_type)

    yield

    # Cleanup (if needed)
    logger.info("Shutting down API")


app = FastAPI(
    title="Energy Price Forecast API",
    description="ML-powered day-ahead electricity price forecasting for Poland",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health():
    """Health check endpoint with per-model status."""
    # Ensure default model is loaded (may have failed at startup)
    if cfg.serving.default_model_type not in _models:
        _load_model_type(cfg.serving.default_model_type)

    model_status = {}
    for mt in cfg.mlflow.supported_model_types:
        model_status[mt] = {
            "loaded": mt in _models and _models[mt] is not None,
            "version": _model_versions.get(mt),
        }
        if mt in _unsupported:
            model_status[mt]["unsupported"] = _unsupported[mt]

    any_loaded = any(s["loaded"] for s in model_status.values())
    return {
        "status": "ok" if any_loaded else "degraded",
        "models": model_status,
    }


@app.post("/admin/reload")
async def reload_models():
    """Drop every cached model and reload the default model type.

    Called after a promotion moved the champion alias; other model types
    reload lazily on their next request.

    Returns:
        The ``/health`` payload after the reload.
    """
    previous = dict(_model_versions)
    _models.clear()
    _model_versions.clear()
    _feature_schemas.clear()
    _unsupported.clear()
    _load_model_type(cfg.serving.default_model_type)
    logger.info(
        "Models reloaded: %s (was %s)", dict(_model_versions), previous or "none"
    )
    return await health()


@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    """Predict energy prices from feature vectors.

    Accepts an optional `model_type` field; when omitted, the configured
    default model type is used.
    """
    model_type = _resolve_model_type(request.model_type)

    # Lazy-load if not already cached
    if model_type not in _models:
        _load_model_type(model_type)
    if model_type in _unsupported:
        raise HTTPException(
            status_code=400,
            detail=f"Model {model_type} cannot be served: {_unsupported[model_type]}",
        )

    model = _models.get(model_type)
    if model is None:
        raise HTTPException(
            status_code=503,
            detail=f"Model {model_type} is not available.",
        )

    model_version = _model_versions.get(model_type, "unknown")
    feature_schema = _feature_schemas.get(model_type)

    try:
        expected_names = (
            feature_schema.feature_names() if feature_schema is not None else None
        )
        canonical_names = validate_feature_rows(
            request.features,
            expected_names,
            cfg.serving.validation.max_rows,
            cfg.serving.validation.ranges,
        )
    except PredictionInputError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    # Convert to DataFrame
    df = pd.DataFrame(request.features)
    if canonical_names is not None:
        df = df.reindex(columns=canonical_names)
    logger.debug(
        "Received prediction request with %d row(s) for model %s", len(df), model_type
    )
    predictions = model.predict(df)

    return PredictResponse(
        predictions=predictions.tolist(),
        model_type=model_type,
        model_version=model_version,
    )
