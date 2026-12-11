"""serving/app.py — FastAPI serving endpoint for energy price forecasting.

Loads champion models from the MLflow registry with their provenance
(``serving.registry.ServedModel``: the sklearn-flavour model, the run's
logged config, feature schema, strategy and horizon) and exposes:

- GET /health: per-model status, including whether each endpoint serves it
- POST /forecast: the day-ahead prices of one delivery day, computed from a
  saved input snapshot (``serving.inputs``; written by
  ``python -m src forecast``). The API itself never fetches data and holds no
  data-source secret.
- POST /predict: predictions for caller-built feature rows
- POST /admin/reload: drop the cached models and reload the default type
  (after ``python -m src promote`` moved the champion alias)

Supports serving multiple model types from a single instance. The default model
type (cfg.serving.default_model_type) is eager-loaded at startup; other model
types are lazy-loaded on first request and cached.

Refusals (HTTP 400, reason also listed per endpoint in ``/health``):

- sequence models (``config.models.SEQUENCE_MODEL_TYPES``, strategy
  ``native``) on both endpoints — never loaded;
- multi-output models (strategy ``direct``; tag ``output_horizon`` > 1) on
  ``/predict``, which returns one value per row — they are served by
  ``/forecast``;
- non-hourly models on ``/forecast``.

TODO: Stage 5 - serve sequence models (docs/bugfix_tft_plan.md, "What TFT
needs to work across the whole pipeline").
"""

import logging
import os
import time
from contextlib import asynccontextmanager

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException

from src.common.logsetup import setup_logging
from src.config import load_config
from src.config.models import SEQUENCE_MODEL_TYPES
from src.serving.forecast import (
    UnservableModelError,
    check_servable,
    forecast_snapshot,
    tomorrow,
)
from src.serving.inputs import InputSnapshot, MissingInputsError, load_snapshot
from src.serving.registry import RunConfigError, ServedModel, load_served_model
from src.serving.schemas import (
    ForecastInputs,
    ForecastPoint,
    ForecastRequest,
    ForecastResponse,
    PredictRequest,
    PredictResponse,
)
from src.serving.validation import PredictionInputError, validate_feature_rows

# Stable module name (not `__name__` — the FastAPI/uvicorn runner sets it to
# `"__main__"` or another name, which would bypass the configured src logger).
MODULE_LOGGER_NAME = "src.serving.app"
logger = logging.getLogger(MODULE_LOGGER_NAME)

# Global config (loaded at import; logging is configured in ``lifespan`` so
# importing the module creates no files).
cfg = load_config()

#: model_type -> the loaded champion.
_served: dict[str, ServedModel] = {}
#: model_type -> why it cannot be loaded at all (no retry until reload).
_load_errors: dict[str, str] = {}

SERVABLE = "servable"

_SEQUENCE_NOTE = (
    "sequence models need a history window and are not served yet (Stage 5); "
    "the model trains and evaluates normally"
)

#: Snapshot builders ``/forecast`` tries, in order, when none is requested.
_DEFAULT_INPUTS = ("live", "archive")


def predict_refusal(served: ServedModel) -> str | None:
    """Why ``/predict`` cannot serve a model.

    Args:
        served: The loaded model.

    Returns:
        A human-readable reason, or ``None`` when ``/predict`` serves it.
    """
    if (
        served.strategy == "native"
        or str(served.tags.get("requires_context", "")).lower() == "true"
    ):
        return f"sequence model: {_SEQUENCE_NOTE}"
    try:
        output_horizon = int(served.tags.get("output_horizon", 1))
    except ValueError:
        output_horizon = 1
    if served.strategy == "direct" or output_horizon > 1:
        return (
            f"multi-output model ({served.horizon} steps per row): /predict "
            "returns one value per row — use POST /forecast"
        )
    return None


def forecast_refusal(served: ServedModel) -> str | None:
    """Why ``/forecast`` cannot serve a model (``None`` when it can)."""
    try:
        check_servable(served)
    except UnservableModelError as exc:
        return str(exc)
    return None


def _resolve_model_type(requested: str | None) -> str:
    """Resolve the model type for a request.

    Falls back to `cfg.serving.default_model_type` when not specified.

    Raises:
        HTTPException: 400 for a sequence model type or an unknown type.
    """
    model_type = requested or cfg.serving.default_model_type
    if model_type in SEQUENCE_MODEL_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Model type {model_type!r} cannot be served: {_SEQUENCE_NOTE}.",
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
    """Load the champion of a model type into the cache.

    Retries with backoff (the registry may still be starting). A champion
    whose logged config no longer validates, or which has no feature schema,
    is recorded in ``_load_errors`` and not retried until ``/admin/reload``.
    Safe to call multiple times — a no-op once cached or failed for good.
    """
    if model_type in _served or model_type in _load_errors:
        return

    max_attempts = 5
    delay_seconds = 2
    last_error: Exception | None = None

    for attempt in range(1, max_attempts + 1):
        try:
            served = load_served_model(cfg, model_type)
        except (RunConfigError, ValueError) as exc:
            _load_errors[model_type] = str(exc)
            logger.error("Model %s cannot be served: %s", model_type, exc)
            return
        except Exception as exc:  # noqa: BLE001 - registry not reachable yet
            last_error = exc
            if attempt < max_attempts:
                logger.warning(
                    "Model load attempt %d/%d for %s failed: %s. Retrying in %ds...",
                    attempt,
                    max_attempts,
                    model_type,
                    exc,
                    delay_seconds,
                )
                time.sleep(delay_seconds)
            continue
        _served[model_type] = served
        logger.info(
            "Model %s loaded (version %s, %s, /predict: %s, /forecast: %s)",
            model_type,
            served.version,
            served.strategy,
            predict_refusal(served) or SERVABLE,
            forecast_refusal(served) or SERVABLE,
        )
        return

    logger.error(
        "Could not load model %s after %d attempts: %s",
        model_type,
        max_attempts,
        last_error,
    )


def _get_served(model_type: str) -> ServedModel:
    """The cached (or freshly loaded) champion of ``model_type``.

    Raises:
        HTTPException: 503 when it could not be loaded.
    """
    if model_type not in _served:
        _load_model_type(model_type)
    served = _served.get(model_type)
    if served is None:
        reason = _load_errors.get(model_type)
        raise HTTPException(
            status_code=503,
            detail=f"Model {model_type} is not available"
            + (f": {reason}" if reason else "."),
        )
    return served


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the default model type from MLflow registry on startup.

    Other model types are lazy-loaded on first request.
    """
    # Configure the *package* logger by explicit name (never `__name__` — the
    # uvicorn runner may set it to "__main__"). Package scope so sibling module
    # loggers (schemas, validation, forecast) inherit handlers and level.
    setup_logging(cfg.logging, logger_name="src.serving")
    logger.info(
        "Loading default model type %s from MLflow registry",
        cfg.serving.default_model_type,
    )

    # The environment (docker-compose) wins over the config file; the model
    # loader reads the URI from ``cfg``.
    cfg.mlflow.tracking_uri = (
        os.environ.get("MLFLOW_TRACKING_URI") or cfg.mlflow.tracking_uri
    )
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    logger.debug("MLflow tracking URI: %s", cfg.mlflow.tracking_uri)

    _load_model_type(cfg.serving.default_model_type)

    yield

    # Cleanup (if needed)
    logger.info("Shutting down API")


app = FastAPI(
    title="Energy Price Forecast API",
    description="ML-powered day-ahead electricity price forecasting for Poland",
    version="0.2.0",
    lifespan=lifespan,
)


def _model_status(model_type: str) -> dict:
    """The ``/health`` entry of one model type."""
    served = _served.get(model_type)
    if served is None:
        status: dict = {"loaded": False, "version": None}
        if model_type in _load_errors:
            status["error"] = _load_errors[model_type]
        return status
    return {
        "loaded": True,
        "version": served.version,
        "run_id": served.run_id,
        "strategy": served.strategy,
        "predict": predict_refusal(served) or SERVABLE,
        "forecast": forecast_refusal(served) or SERVABLE,
    }


@app.get("/health")
async def health():
    """Health check endpoint with per-model status."""
    # Ensure default model is loaded (may have failed at startup)
    if cfg.serving.default_model_type not in _served:
        _load_model_type(cfg.serving.default_model_type)

    model_status = {mt: _model_status(mt) for mt in cfg.mlflow.supported_model_types}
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
    previous = {mt: s.version for mt, s in _served.items()}
    _served.clear()
    _load_errors.clear()
    _load_model_type(cfg.serving.default_model_type)
    logger.info(
        "Models reloaded: %s (was %s)",
        {mt: s.version for mt, s in _served.items()},
        previous or "none",
    )
    return await health()


@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    """Predict energy prices from feature vectors.

    Accepts an optional `model_type` field; when omitted, the configured
    default model type is used.
    """
    model_type = _resolve_model_type(request.model_type)
    served = _get_served(model_type)
    reason = predict_refusal(served)
    if reason is not None:
        raise HTTPException(
            status_code=400,
            detail=f"Model {model_type} cannot be served by /predict: {reason}",
        )

    try:
        canonical_names = validate_feature_rows(
            request.features,
            served.feature_cols,
            cfg.serving.validation.max_rows,
            cfg.serving.validation.ranges,
        )
    except PredictionInputError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    df = pd.DataFrame(request.features)
    if canonical_names is not None:
        df = df.reindex(columns=canonical_names)
    logger.debug(
        "Received prediction request with %d row(s) for model %s", len(df), model_type
    )
    predictions = served.model.predict(df)

    return PredictResponse(
        predictions=[float(v) for v in predictions],
        model_type=model_type,
        model_version=served.version or "unknown",
    )


def _request_snapshot(
    delivery_date: pd.Timestamp, inputs: str | None, model_type: str
) -> InputSnapshot:
    """The model type's saved input snapshot of ``delivery_date``.

    Raises:
        HTTPException: 503 when no requested snapshot exists.
    """
    builders = (inputs,) if inputs else _DEFAULT_INPUTS
    for builder in builders:
        try:
            return load_snapshot(
                cfg.serving.forecast.inputs_dir, builder, model_type, delivery_date
            )
        except FileNotFoundError:
            continue
    day = delivery_date.date().isoformat()
    command = f"python -m src forecast --date {day} --model-type {model_type}"
    if builders == ("archive",):
        how = f"`{command} --inputs archive`"
    else:
        how = f"`{command}` (the daily run does this before the 12:00 gate closure)"
    raise HTTPException(
        status_code=503,
        detail=f"No {' or '.join(builders)} input snapshot of {model_type} "
        f"for {day}: build it "
        f"with {how}.",
    )


@app.post("/forecast", response_model=ForecastResponse)
def forecast(request: ForecastRequest):
    """The day-ahead prices of one delivery day.

    Computed by the model type's champion from the day's saved input
    snapshot: the same features, coverage check and stale shift as
    ``python -m src forecast``. The forecast is appended to the forecast log.
    A plain ``def``: the feature build runs in the worker thread pool.
    """
    model_type = _resolve_model_type(request.model_type)
    latest = tomorrow(cfg)
    day = pd.Timestamp(request.delivery_date) if request.delivery_date else latest
    if day > latest:
        raise HTTPException(
            status_code=422,
            detail=(
                f"delivery_date {day.date()} is after tomorrow ({latest.date()}): "
                "its information set does not exist yet."
            ),
        )
    served = _get_served(model_type)
    reason = forecast_refusal(served)
    if reason is not None:
        raise HTTPException(
            status_code=400,
            detail=f"Model {model_type} cannot be served by /forecast: {reason}",
        )
    snapshot = _request_snapshot(day, request.inputs, model_type)
    try:
        result = forecast_snapshot(cfg, served, snapshot)
    except MissingInputsError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return ForecastResponse(
        delivery_date=result.delivery_date.date(),
        origin_utc=result.origin_utc.to_pydatetime(),
        model_type=result.model_type,
        model_version=result.model_version,
        run_id=result.run_id,
        strategy=result.strategy,
        inputs=ForecastInputs(
            builder=result.builder,
            weather_source=result.weather_source,
            decision_time=result.decision_time,
            stale_hours=result.stale_hours,
        ),
        points=[
            ForecastPoint(
                timestamp_utc=row.timestamp_utc.to_pydatetime(),
                delivery_date=row.delivery_date.date(),
                slot=int(row.slot),
                price_eur_mwh=float(row.price_eur_mwh),
            )
            for row in result.points.itertuples(index=False)
        ],
    )
