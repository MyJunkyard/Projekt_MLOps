"""ingestion/weather/openmeteo.py — Open-Meteo historical weather client.

The *real data* acquisition path: hourly
historical weather from the Open-Meteo archive API with transient-failure
retries. There is deliberately no fallback here — the synthetic-substitute
policy lives in ``weather.synthetic`` and is enforced by
``weather.cache.ingest_weather``.
"""

import logging
from collections.abc import Sequence

import pandas as pd
import requests

from src.common.columns import TIMESTAMP_COL
from src.common.errors import ExternalServiceError
from src.common.retry import retry_call
from src.ingestion.weather.locations import validate_location

# Stable module name (not `__name__` — under `python -m` it is `"__main__"`
# and would bypass the configured src logger).
MODULE_LOGGER_NAME = "src.ingestion.weather.openmeteo"
logger = logging.getLogger(MODULE_LOGGER_NAME)

#: Open-Meteo historical weather API endpoint (hourly archive).
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

#: ``source`` value written to the manifest for successful API downloads.
SOURCE_OPEN_METEO = "open-meteo"

#: HTTP request behaviour.
REQUEST_TIMEOUT_SECONDS = 30
MAX_ATTEMPTS = 3
RETRY_BACKOFF_SECONDS = 2.0


class OpenMeteoError(ExternalServiceError, RuntimeError):
    """An Open-Meteo request failed or returned unusable data.

    ``transient`` is true for network errors and 5xx answers.
    """


def is_transient_request_error(exc: requests.RequestException) -> bool:
    """A network error or a 5xx answer (worth retrying); 4xx are not."""
    if isinstance(exc, (requests.ConnectionError, requests.Timeout)):
        return True
    response = exc.response if isinstance(exc, requests.HTTPError) else None
    return response is not None and response.status_code >= 500


def get_json_with_retries(url: str, params: dict, location: str) -> dict:
    """GET an Open-Meteo endpoint, retrying transient failures.

    Args:
        url: Endpoint URL.
        params: Query parameters.
        location: Location name (for logs and errors only).

    Returns:
        The decoded JSON body.

    Raises:
        OpenMeteoError: If the request still fails after ``MAX_ATTEMPTS``
            tries, or at once for a non-transient (4xx) answer.
    """

    def get() -> dict:
        response = requests.get(url, params=params, timeout=REQUEST_TIMEOUT_SECONDS)
        response.raise_for_status()
        payload: dict = response.json()
        return payload

    try:
        return retry_call(
            get,
            attempts=MAX_ATTEMPTS,
            pause_seconds=RETRY_BACKOFF_SECONDS,
            backoff=2.0,
            label=f"Open-Meteo request for {location}",
            retry_on=lambda exc: isinstance(exc, requests.RequestException)
            and is_transient_request_error(exc),
        )
    except requests.RequestException as exc:
        raise OpenMeteoError(
            f"Open-Meteo download failed for {location!r}: {exc}",
            transient=is_transient_request_error(exc),
        ) from exc


def download_weather(
    location: str,
    variables: Sequence[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    """Download hourly historical weather for one location from Open-Meteo.

    Retries transient failures (``MAX_ATTEMPTS`` with exponential
    backoff) before giving up.

    Args:
        location: Location key from ``weather.locations.LOCATION_COORDS``.
        variables: Open-Meteo hourly variable names.
        start: Range start (inclusive; truncated to a date by the API).
        end: Range end (inclusive; truncated to a date by the API).

    Returns:
        A DataFrame with a tz-aware UTC ``timestamp`` column and one
        float column per requested variable, sorted by timestamp.

    Raises:
        OpenMeteoError: If all attempts fail, or the API response does not
            contain the requested variables, or it contains duplicate
            timestamps.
    """
    latitude, longitude = validate_location(location)
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": pd.Timestamp(start).date().isoformat(),
        "end_date": pd.Timestamp(end).date().isoformat(),
        "hourly": ",".join(variables),
        "timezone": "UTC",
    }

    payload = get_json_with_retries(ARCHIVE_URL, params, location)
    return parse_hourly_response(payload, location, variables)


def parse_hourly_response(
    payload: dict, location: str, variables: Sequence[str]
) -> pd.DataFrame:
    """Parse an Open-Meteo hourly JSON payload into the weather schema.

    The archive and the forecast endpoints answer in the same shape.

    Args:
        payload: Decoded JSON response body.
        location: Location name (for error messages only).
        variables: Requested hourly variable names.

    Returns:
        A DataFrame with a tz-aware UTC ``timestamp`` column and one
        float column per requested variable, sorted by timestamp.

    Raises:
        OpenMeteoError: If the response is missing requested data or
            contains duplicate timestamps (not transient).
    """
    hourly = payload.get("hourly") or {}
    missing = [v for v in variables if v not in hourly]
    if "time" not in hourly or missing:
        raise OpenMeteoError(
            f"Open-Meteo response for {location!r} is missing requested "
            f"data: {'time' if 'time' not in hourly else missing}",
            transient=False,
        )

    timestamps = pd.to_datetime(hourly["time"], utc=True).as_unit("ns")
    df = pd.DataFrame({TIMESTAMP_COL: timestamps})
    for variable in variables:
        # `coerce`: the API may return nulls for e.g. radiation at night.
        df[variable] = pd.to_numeric(
            pd.Series(hourly[variable]), errors="coerce"
        ).astype(float)

    if df[TIMESTAMP_COL].duplicated().any():
        raise OpenMeteoError(
            f"Open-Meteo response for {location!r} contains duplicate "
            "timestamps — refusing to return ambiguous data.",
            transient=False,
        )
    df = df.sort_values(TIMESTAMP_COL).reset_index(drop=True)
    logger.info(
        "Downloaded %d weather records for %s (%s)",
        len(df),
        location,
        ", ".join(variables),
    )
    return df
