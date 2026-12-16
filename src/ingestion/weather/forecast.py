"""ingestion/weather/forecast.py — Open-Meteo forecast API client.

The live weather source of the day-ahead serving path. One request returns
the hours of the last ``past_days`` days (short-lead model values for hours
already past, the stand-in for observations up to the cutoff) and of the next
``forecast_days`` days (forecasts). Every response is one *vintage*: the
information store keeps them all, keyed by the time they were fetched, and
never treats a forecast hour as an observation.

The archive endpoint (``weather.openmeteo``) stays the training source. It
also returns provisional values for the latest days, which it revises later,
so it is no substitute for a dated vintage.
"""

import logging
from collections.abc import Sequence

import pandas as pd

from src.common.columns import TIMESTAMP_COL
from src.config.models import MAX_WEATHER_FORECAST_DAYS, MAX_WEATHER_PAST_DAYS
from src.ingestion.weather.locations import validate_location
from src.ingestion.weather.openmeteo import (
    get_json_with_retries,
    parse_hourly_response,
)

MODULE_LOGGER_NAME = "src.ingestion.weather.forecast"
logger = logging.getLogger(MODULE_LOGGER_NAME)

#: Open-Meteo forecast API endpoint (hourly).
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

#: ``source`` of forecast-API values in the information store.
SOURCE_OPEN_METEO_FORECAST = "openmeteo_forecast"


def download_weather_forecast(
    location: str,
    variables: Sequence[str],
    past_days: int,
    forecast_days: int,
) -> pd.DataFrame:
    """Download one forecast-API vintage for one location.

    Args:
        location: Location key from ``weather.locations.LOCATION_COORDS``.
        variables: Open-Meteo hourly variable names.
        past_days: Whole days before today to include (1..70; older values
            come back null).
        forecast_days: Whole days after today to include (0..15). Today
            is always included: its hours up to now are the newest past.

    Returns:
        A frame with a tz-aware UTC ``timestamp`` column and one float column
        per variable, sorted. Hours the API returned as null are dropped (an
        hour is kept when any variable has a value).

    Raises:
        ValueError: If ``past_days`` or ``forecast_days`` is out of range, or
            the location is unknown.
        OpenMeteoError: If the request fails after retries or the response
            lacks a requested variable.
    """
    if not 1 <= past_days <= MAX_WEATHER_PAST_DAYS:
        raise ValueError(
            f"past_days must be 1..{MAX_WEATHER_PAST_DAYS}, got {past_days}"
        )
    if not 0 <= forecast_days <= MAX_WEATHER_FORECAST_DAYS:
        raise ValueError(
            f"forecast_days must be 0..{MAX_WEATHER_FORECAST_DAYS}, got {forecast_days}"
        )
    latitude, longitude = validate_location(location)
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": ",".join(variables),
        "past_days": past_days,
        # The API's forecast_days counts today, and 0 leaves today out.
        "forecast_days": forecast_days + 1,
        "timezone": "UTC",
    }
    payload = get_json_with_retries(FORECAST_URL, params, location)
    frame = parse_hourly_response(payload, location, variables)
    frame = frame.dropna(subset=list(variables), how="all").reset_index(drop=True)
    logger.info(
        "Forecast-API vintage for %s: %d hours (%s .. %s)",
        location,
        len(frame),
        frame[TIMESTAMP_COL].min() if len(frame) else None,
        frame[TIMESTAMP_COL].max() if len(frame) else None,
    )
    return frame
