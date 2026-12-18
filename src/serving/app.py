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
- POST /admin/reload: reload the cached models (after ``python -m src
  promote`` moved the champion alias)

The app is built by :func:`create_app` (``uvicorn --factory
src.serving.app:create_app``); importing this module reads no config.

Supports serving multiple model types from a single instance. The default model
type (``serving.default_model_type``) is loaded at startup, retrying while the
registry starts; other model types are loaded on their first request (one
attempt per request) and cached in a :class:`ModelCache` that concurrent
requests share safely. Endpoints that load models or predict are plain ``def``
functions, so FastAPI runs them in its worker threads and the event loop stays
free.

Refusals (HTTP 400, reason also listed per endpoint in ``/health``):

- sequence models (LSTM, TFT; strategy ``native``) on ``/predict``: they need
  the history before the origin, which ``/forecast`` builds from the snapshot;
- multi-output models (strategy ``direct``; tag ``output_horizon`` > 1) on
  ``/predict``, which returns one value per row — they are served by
  ``/forecast``;
- non-hourly models on ``/forecast``.

A model whose extra is not installed (``serving.registry.ModelDependencyError``)
answers 503 with the extra to install and is not retried until
``/admin/reload``.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException

from src.common.logsetup import setup_logging
from src.common.retry import retry_call
from src.config import load_config
from src.config.models import PipelineConfig
from src.serving.coverage import MissingInputsError
from src.serving.forecast import (
    UnservableModelError,
    check_servable,
    forecast_snapshot,
    tomorrow,
)
from src.serving.registry import ModelDependencyError, ServedModel, load_served_model
from src.serving.schemas import (
    ForecastInputs,
    ForecastPoint,
    ForecastRequest,
    ForecastResponse,
    PredictRequest,
    PredictResponse,
)
from src.serving.snapshots import InputSnapshot, load_snapshot
from src.serving.validation import PredictionInputError, validate_feature_rows
from src.tracking.client import connect
from src.tracking.runs import RunConfigError

# Stable module name (not `__name__` — the FastAPI/uvicorn runner sets it to
# `"__main__"` or another name, which would bypass the configured src logger).
MODULE_LOGGER_NAME = "src.serving.app"
logger = logging.getLogger(MODULE_LOGGER_NAME)

SERVABLE = "servable"

#: Snapshot builders ``/forecast`` tries, in order, when none is requested.
_DEFAULT_INPUTS = ("live", "archive")

#: Tries of the startup load (the registry may still be starting) and the pause.
STARTUP_LOAD_ATTEMPTS = 5
STARTUP_LOAD_PAUSE_SECONDS = 2.0

#: Load errors that another try cannot fix (recorded until ``/admin/reload``).
_PERMANENT_LOAD_ERRORS = (RunConfigError, ModelDependencyError, ValueError)

Loader = Callable[[PipelineConfig, str], ServedModel]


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
        return (
            "sequence model: it needs the history before the origin — use "
            "POST /forecast"
        )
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


class ModelCache:
    """The champions the API serves, per model type, shared by all requests.

    Reads never block: a cached model is returned from the current dict.
    Loads are serialised by a lock (a second request for the same type waits
    and then finds it cached). :meth:`reload` loads the default type into a
    new dict and swaps it in whole, so a request never sees an emptied cache.

    Args:
        cfg: The server config.
        loader: Loads one model type's champion (``load_served_model``).
    """

    def __init__(self, cfg: PipelineConfig, loader: Loader = load_served_model):
        self._cfg = cfg
        self._loader = loader
        self._lock = threading.Lock()
        self._served: dict[str, ServedModel] = {}
        self._errors: dict[str, str] = {}

    def get(self, model_type: str) -> ServedModel | None:
        """The cached model, loading it once (one attempt) when missing."""
        served = self._served.get(model_type)
        if served is None and model_type not in self._errors:
            with self._lock:
                if model_type not in self._served and model_type not in self._errors:
                    self._load_into(self._served, self._errors, model_type, 1)
            served = self._served.get(model_type)
        return served

    def error(self, model_type: str) -> str | None:
        """Why ``model_type`` cannot be loaded (``None``: not tried, or loaded)."""
        return self._errors.get(model_type)

    def versions(self) -> dict[str, str | None]:
        """``{model type: version}`` of the cached models."""
        return {name: served.version for name, served in self._served.items()}

    def cached(self, model_type: str) -> ServedModel | None:
        """The cached model without loading it."""
        return self._served.get(model_type)

    def load(self, model_type: str, attempts: int) -> None:
        """Load ``model_type`` now with up to ``attempts`` tries (startup)."""
        with self._lock:
            self._load_into(self._served, self._errors, model_type, attempts)

    def reload(self, model_type: str, attempts: int = 1) -> None:
        """Drop every cached model and load ``model_type`` into a fresh cache.

        Requests keep the old models until the new dict is swapped in.
        """
        with self._lock:
            served: dict[str, ServedModel] = {}
            errors: dict[str, str] = {}
            self._load_into(served, errors, model_type, attempts)
            self._served, self._errors = served, errors

    def _load_into(
        self,
        served: dict[str, ServedModel],
        errors: dict[str, str],
        model_type: str,
        attempts: int,
    ) -> None:
        """Load one champion into ``served`` (or its permanent error into
        ``errors``); a registry outage leaves both unchanged."""
        try:
            model = retry_call(
                lambda: self._loader(self._cfg, model_type),
                attempts=attempts,
                pause_seconds=STARTUP_LOAD_PAUSE_SECONDS,
                label=f"model load for {model_type}",
                retry_on=lambda exc: not isinstance(exc, _PERMANENT_LOAD_ERRORS),
            )
        except _PERMANENT_LOAD_ERRORS as exc:
            errors[model_type] = str(exc)
            logger.error("Model %s cannot be served: %s", model_type, exc)
            return
        except Exception as exc:  # noqa: BLE001 - registry unreachable; next request retries
            logger.error(
                "Could not load model %s (%d attempt(s)): %s", model_type, attempts, exc
            )
            return
        served[model_type] = model
        logger.info(
            "Model %s loaded (version %s, %s, /predict: %s, /forecast: %s)",
            model_type,
            model.version,
            model.strategy,
            predict_refusal(model) or SERVABLE,
            forecast_refusal(model) or SERVABLE,
        )


def create_app(
    cfg: PipelineConfig | None = None, loader: Loader = load_served_model
) -> FastAPI:
    """Build the API.

    Args:
        cfg: The server config (default: :func:`~src.config.load_config`).
        loader: Loads one model type's champion (tests pass a stand-in).

    Returns:
        The FastAPI app; its ``state.cfg`` and ``state.models`` (a
        :class:`ModelCache`) are what the endpoints use.
    """
    cfg = cfg if cfg is not None else load_config()
    models = ModelCache(cfg, loader)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        """Configure logging and load the default model type (with retries)."""
        setup_logging(cfg.logging)
        logger.info(
            "Loading default model type %s from MLflow registry",
            cfg.serving.default_model_type,
        )
        # load_config applied $MLFLOW_TRACKING_URI (docker-compose) already.
        connect(cfg.mlflow)
        models.load(cfg.serving.default_model_type, STARTUP_LOAD_ATTEMPTS)
        yield
        logger.info("Shutting down API")

    app = FastAPI(
        title="Energy Price Forecast API",
        description="ML-powered day-ahead electricity price forecasting for Poland",
        version="0.2.0",
        lifespan=lifespan,
    )
    app.state.cfg = cfg
    app.state.models = models

    def resolve_model_type(requested: str | None) -> str:
        """The request's model type (default ``serving.default_model_type``).

        Raises:
            HTTPException: 400 for an unknown type.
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

    def get_served(model_type: str) -> ServedModel:
        """The cached (or freshly loaded) champion of ``model_type``.

        Raises:
            HTTPException: 503 when it could not be loaded.
        """
        served = models.get(model_type)
        if served is None:
            reason = models.error(model_type)
            raise HTTPException(
                status_code=503,
                detail=f"Model {model_type} is not available"
                + (f": {reason}" if reason else "."),
            )
        return served

    def model_status(model_type: str) -> dict:
        """The ``/health`` entry of one model type."""
        served = models.cached(model_type)
        if served is None:
            status: dict = {"loaded": False, "version": None}
            reason = models.error(model_type)
            if reason is not None:
                status["error"] = reason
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
    def health() -> dict:
        """Health check with per-model status (loads the default type if missing)."""
        models.get(cfg.serving.default_model_type)
        model_status_by_type = {
            mt: model_status(mt) for mt in cfg.mlflow.supported_model_types
        }
        any_loaded = any(s["loaded"] for s in model_status_by_type.values())
        return {
            "status": "ok" if any_loaded else "degraded",
            "models": model_status_by_type,
        }

    @app.post("/admin/reload")
    def reload_models() -> dict:
        """Reload the default model type; other types reload on their next request.

        Called after a promotion moved the champion alias. Requests keep the
        previous models until the reloaded cache is swapped in.

        Returns:
            The ``/health`` payload after the reload.
        """
        previous = models.versions()
        models.reload(cfg.serving.default_model_type)
        logger.info(
            "Models reloaded: %s (was %s)", models.versions(), previous or "none"
        )
        return health()

    @app.post("/predict", response_model=PredictResponse)
    def predict(request: PredictRequest) -> PredictResponse:
        """Predict energy prices from feature vectors.

        Accepts an optional ``model_type`` field; when omitted, the configured
        default model type is used.
        """
        model_type = resolve_model_type(request.model_type)
        served = get_served(model_type)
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
            "Received prediction request with %d row(s) for model %s",
            len(df),
            model_type,
        )
        predictions = served.model.predict(df)
        return PredictResponse(
            predictions=[float(v) for v in predictions],
            model_type=model_type,
            model_version=served.version or "unknown",
        )

    def request_snapshot(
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
            how = (
                f"`{command}` (the daily run does this before the 12:00 gate "
                "closure)"
            )
        raise HTTPException(
            status_code=503,
            detail=f"No {' or '.join(builders)} input snapshot of {model_type} "
            f"for {day}: build it with {how}.",
        )

    @app.post("/forecast", response_model=ForecastResponse)
    def forecast(request: ForecastRequest) -> ForecastResponse:
        """The day-ahead prices of one delivery day.

        Computed by the model type's champion from the day's saved input
        snapshot: the same features, coverage check and stale shift as
        ``python -m src forecast``. The forecast is appended to the forecast
        log.
        """
        model_type = resolve_model_type(request.model_type)
        latest = tomorrow(cfg)
        day = pd.Timestamp(request.delivery_date) if request.delivery_date else latest
        if day > latest:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"delivery_date {day.date()} is after tomorrow "
                    f"({latest.date()}): its information set does not exist yet."
                ),
            )
        served = get_served(model_type)
        reason = forecast_refusal(served)
        if reason is not None:
            raise HTTPException(
                status_code=400,
                detail=f"Model {model_type} cannot be served by /forecast: {reason}",
            )
        snapshot = request_snapshot(day, request.inputs, model_type)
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

    return app
