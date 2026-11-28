"""
serving/app.py — Stage 1: FastAPI serving endpoint for energy price forecasting.

Loads champion models from MLflow registry at startup and exposes two endpoints:
- GET /health: health check with per-model versions
- POST /predict: accept feature dicts, return predictions

Supports serving multiple model types from a single instance. The default model
type (cfg.serving.default_model_type) is eager-loaded at startup; other model
types are lazy-loaded on first request and cached.

Moved verbatim from `serve.py` (Workstream 0 module restructure).
Deep input validation is added in Stage 3 (WS6b).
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

# Global config (loaded at startup)
cfg = load_config()
# Configure the *package* logger by explicit name (never `__name__` — the
# uvicorn runner may set it to "__main__"). Package scope so sibling module
# loggers (schemas, future validation) inherit handlers and level.
setup_logging(cfg.logging, logger_name="src.serving")

# Per-model-type caches: model_type -> model / version / feature_schema


class _PyFuncModel(Protocol):
    """Structural type for an MLflow-loaded model (exposes ``predict``)."""

    def predict(self, data: object) -> np.ndarray: ...


_models: dict[str, _PyFuncModel] = {}
_model_versions: dict[str, str] = {}
_feature_schemas: dict[str, FeatureSchema | None] = {}


def _resolve_model_type(requested: str | None) -> str:
    """Resolve the model type for a request.

    Falls back to `cfg.serving.default_model_type` when not specified.
    Raises HTTPException(400) when the requested type is unknown.
    """
    model_type = requested or cfg.serving.default_model_type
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

    Uses the same retry/backoff logic as the original single-model startup.
    Safe to call multiple times — subsequent calls are no-ops once cached.
    """
    if model_type in _models:
        return

    alias = cfg.serving.model_alias
    max_attempts = 5
    delay_seconds = 2
    last_error = None

    for attempt in range(1, max_attempts + 1):
        try:
            model_uri = f"models:/{model_type}@{alias}"
            model = mlflow.pyfunc.load_model(model_uri)

            client = mlflow.MlflowClient()
            version_info = client.get_model_version_by_alias(model_type, alias)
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

    any_loaded = any(s["loaded"] for s in model_status.values())
    return {
        "status": "ok" if any_loaded else "degraded",
        "models": model_status,
    }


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
