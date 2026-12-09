"""serving/schemas.py — Request/response pydantic models for the HTTP API."""

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict


class PredictRequest(BaseModel):
    """Request body for ``/predict``.

    ``features`` is a list of JSON objects. The serving validator applies
    the model-specific schema and numeric/policy checks after pydantic
    parses this envelope.
    """

    features: list[dict]
    model_type: str | None = None


class PredictResponse(BaseModel):
    """Response body for /predict endpoint."""

    predictions: list[float]
    model_type: str
    model_version: str


class ForecastRequest(BaseModel):
    """Request body for ``/forecast``.

    Attributes:
        delivery_date: The delivery day ``D`` (default: tomorrow, market time).
        model_type: Registered model (default ``serving.default_model_type``).
        inputs: Input snapshot to forecast from: ``live`` (the information
            store, written by ``python -m src forecast``) or ``archive``
            (backfills). Default: ``live``, else ``archive``.
    """

    model_config = ConfigDict(extra="forbid")

    delivery_date: date | None = None
    model_type: str | None = None
    inputs: Literal["live", "archive"] | None = None


class ForecastPoint(BaseModel):
    """One market hour of the forecast."""

    timestamp_utc: datetime
    delivery_date: date
    slot: int
    price_eur_mwh: float


class ForecastInputs(BaseModel):
    """The information set a forecast was made from.

    Attributes:
        builder: ``live`` or ``archive``.
        weather_source: Where the weather came from.
        decision_time: When the live inputs were taken (``None`` for archive).
        stale_hours: ``{leaf: hours}`` of the bounded stale shift applied.
    """

    builder: str
    weather_source: str
    decision_time: str | None
    stale_hours: dict[str, int]


class ForecastResponse(BaseModel):
    """Response body for ``/forecast``: 23, 24 or 25 points per delivery day."""

    delivery_date: date
    origin_utc: datetime
    model_type: str
    model_version: str | None
    run_id: str
    strategy: str
    inputs: ForecastInputs
    points: list[ForecastPoint]
