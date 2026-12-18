"""config/models/serving.py — the ``serving`` and ``monitoring`` sections."""

from __future__ import annotations

from typing import Annotated

from pydantic import Field, NonNegativeInt, PositiveInt, field_validator

from src.config.models.base import StrictModel
from src.config.models.vocabulary import FillMethod


class ServingValidationConfig(StrictModel):
    """Serving request limits and generic feature bounds."""

    max_rows: PositiveInt = 1000
    ranges: dict[str, tuple[float, float]] = {}

    @field_validator("ranges")
    @classmethod
    def _valid_ranges(
        cls, value: dict[str, tuple[float, float]]
    ) -> dict[str, tuple[float, float]]:
        """Require a non-empty name and ``(low, high)`` bounds with low <= high."""
        for name, bounds in value.items():
            if not name or len(bounds) != 2 or bounds[0] > bounds[1]:
                raise ValueError(
                    f"invalid serving validation range for {name!r}: {bounds!r}"
                )
        return value


#: Most days after today the Open-Meteo forecast API returns (it serves 16
#: days counting today).
MAX_WEATHER_FORECAST_DAYS = 15

#: Longest usable ``past_days`` of the Open-Meteo forecast API. The API
#: accepts 92, but values older than about 70 days come back null.
MAX_WEATHER_PAST_DAYS = 70


class ServingForecastConfig(StrictModel):
    """``serving.forecast`` — inputs of the day-ahead ``/forecast`` endpoint.

    ``store_dir`` is the information store: every actual and forecast the
    server fetches, keyed by the hour it describes and the time it was
    learned (``src.store``). ``python -m src store fetch`` fills it with the
    ENTSO-E actuals of the feature lookback and the Open-Meteo forecast API's
    recent past (``weather_past_days``, ``null`` = derived from the lookback)
    plus ``weather_forecast_days`` days ahead (collected, not yet model
    inputs). ``inputs_dir`` holds the per-delivery-day input snapshots
    (``src.serving.inputs``): the information set a forecast was made from;
    ``log_dir`` the forecasts served from them (``src.serving.forecast``).
    ``max_stale_hours`` bounds how far a late observed series (an ENTSO-E
    actual or the weather) may be behind its cutoff before ``/forecast``
    refuses (it also widens the lookback). ``collect_entsoe_forecasts`` adds
    the ENTSO-E day-ahead load and wind/solar forecasts to ``store fetch``
    (collected as vintages, not yet model inputs). ``max_fill_hours`` and
    ``fill_method`` fill short gaps between known live values (a late or
    missing publication); training data is not imputed
    (``data.max_gap_periods``).
    """

    store_dir: str = "data/store/"
    inputs_dir: str = "data/serving/inputs/"
    log_dir: str = "data/serving/forecasts/"
    weather_past_days: Annotated[int, Field(ge=1, le=MAX_WEATHER_PAST_DAYS)] | None = (
        None
    )
    weather_forecast_days: Annotated[int, Field(ge=0, le=MAX_WEATHER_FORECAST_DAYS)] = 2
    max_stale_hours: NonNegativeInt = 6
    collect_entsoe_forecasts: bool = True
    max_fill_hours: NonNegativeInt = 2
    fill_method: FillMethod = "ffill"


class ServingConfig(StrictModel):
    """``serving`` — HTTP API settings and request-validation policy.

    ``torch_threads`` is the CPU thread count of a served sequence model
    (process-wide in torch). The served alias is ``mlflow.champion_alias``.
    """

    port: PositiveInt = 8000
    default_model_type: str = "xgboost"
    torch_threads: Annotated[int, Field(ge=1, le=64)] = 2
    validation: ServingValidationConfig = ServingValidationConfig()
    forecast: ServingForecastConfig = ServingForecastConfig()


class MonitoringConfig(StrictModel):
    """``monitoring`` — input-drift reports (``python -m src monitor``).

    The reference is the monitored run's training rows; the current window is
    the newest ``current_window_days`` delivery days of the superset. When a
    feature family's median share of current values outside the training
    [p1, p99] range reaches ``oor_share_fail`` (about 2 % without drift),
    ``monitor`` exits with code 2. Evidently's drifted-column share is logged
    but does not fail the check: over a multi-year reference it flags most
    columns in any four-week window. With ``run_after_train`` the train stage
    also monitors the run it just trained (logging only, never failing).
    """

    run_after_train: bool = False
    current_window_days: PositiveInt = 28
    oor_share_fail: Annotated[float, Field(gt=0, le=1)] = 0.15
    report_dir: str = "reports/monitoring/"
