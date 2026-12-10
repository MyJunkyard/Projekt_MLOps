"""ingestion/forecasts/previous_runs.py — Open-Meteo Previous Runs weather.

``{variable}_previous_day{N}`` is the value of a model's run "predicted
N × 24 hours before valid time". With ``N = 2`` every hour of the delivery
day was forecast before the 12:00 D−1 origin. Where that run does not exist
yet (hours more than ~2 days ahead) the API serves the newest run instead;
the serving path guards against that (``serving.inputs``).

The model is pinned by the caller (``features.forecast.weather.model``), so
training and serving read the same field of the same model.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import pandas as pd

from src.ingestion.weather.locations import validate_location
from src.ingestion.weather.openmeteo import (
    get_json_with_retries,
    parse_hourly_response,
)

MODULE_LOGGER_NAME = "src.ingestion.forecasts.previous_runs"
logger = logging.getLogger(MODULE_LOGGER_NAME)

PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
#: Run metadata of an Open-Meteo model (last run initialisation, cadence).
MODEL_META_URL = "https://api.open-meteo.com/data/{model}/static/meta.json"
#: Manifest ``source`` of the Previous Runs caches.
SOURCE_PREVIOUS_RUNS = "open-meteo-previous-runs"
#: Longest gap (hours) filled by interpolation (inside the series only).
MAX_FILL_HOURS = 6


def previous_runs_field(variable: str, lead_days: int) -> str:
    """The API field of a variable at a lead (``temperature_2m_previous_day2``)."""
    return f"{variable}_previous_day{lead_days}"


def previous_runs_source(model: str, lead_days: int) -> str:
    """Store source of a model's Previous Runs values at a lead."""
    return f"openmeteo_previous_runs_{model}_day{lead_days}"


def model_last_run(model: str) -> tuple[pd.Timestamp, pd.Timedelta]:
    """The model's newest available run and its update cadence.

    Returns:
        ``(initialisation time UTC, update interval)``.

    Raises:
        RuntimeError: If the metadata cannot be read.
    """
    meta = get_json_with_retries(MODEL_META_URL.format(model=model), {}, model)
    try:
        seconds = int(meta["last_run_initialisation_time"])
        last = pd.Timestamp(seconds, unit="s", tz="UTC")
        interval = pd.Timedelta(seconds=int(meta["update_interval_seconds"]))
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f"unreadable run metadata for {model}: {meta}") from exc
    return last, interval


def proper_lead_hours(
    timestamps: pd.Series,
    lead_days: int,
    last_run: pd.Timestamp,
    interval: pd.Timedelta,
) -> pd.Series:
    """Which hours' ``previous_day{lead}`` value comes from the intended run.

    The value of hour ``t`` is the run started at or before ``t − lead``
    days; while that run is not available (newer than ``last_run``) the API
    fills the hour from the newest run instead.

    Args:
        timestamps: UTC hours.
        lead_days: The lead.
        last_run: Newest available run (:func:`model_last_run`).
        interval: The model's run cadence.

    Returns:
        A boolean mask aligned with ``timestamps``.
    """
    stamps = pd.to_datetime(timestamps, utc=True)
    intended = (stamps - pd.Timedelta(days=lead_days)).dt.floor(interval)
    return intended <= last_run


def _utc_day(stamp: pd.Timestamp) -> pd.Timestamp:
    """The naive UTC date of ``stamp`` (naive stamps are taken as UTC)."""
    stamp = pd.Timestamp(stamp)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert("UTC").tz_localize(None)
    return stamp.normalize()


def download_previous_runs(
    location: str,
    variables: Sequence[str],
    model: str,
    lead_days: int,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    """Download one location's Previous Runs forecasts, year by year.

    Args:
        location: Location key (``ingestion.weather.locations``).
        variables: Hourly variables.
        model: Open-Meteo model (e.g. ``"jma_gsm"``).
        lead_days: Lead in days (the ``previous_day`` index).
        start: First day (UTC dates are requested).
        end: Last day.

    Returns:
        A frame with a tz-aware UTC ``timestamp`` and one float column per
        variable (the suffix stripped), gaps up to :data:`MAX_FILL_HOURS`
        interpolated.

    Raises:
        RuntimeError: If a request fails after retries or a field is missing.
    """
    lat, lon = validate_location(location)
    fields = [previous_runs_field(v, lead_days) for v in variables]
    start_day, end_day = _utc_day(start), _utc_day(end)
    chunks = []
    for year in range(start_day.year, end_day.year + 1):
        chunk_start = max(start_day, pd.Timestamp(f"{year}-01-01"))
        chunk_end = min(end_day, pd.Timestamp(f"{year}-12-31"))
        payload = get_json_with_retries(
            PREVIOUS_RUNS_URL,
            {
                "latitude": lat,
                "longitude": lon,
                "hourly": ",".join(fields),
                "models": model,
                "start_date": chunk_start.date().isoformat(),
                "end_date": chunk_end.date().isoformat(),
                "timezone": "UTC",
            },
            location,
        )
        chunks.append(parse_hourly_response(payload, location, fields))
    frame = pd.concat(chunks, ignore_index=True).set_index("timestamp").sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    frame.columns = list(variables)
    frame = frame.interpolate(limit=MAX_FILL_HOURS, limit_area="inside")
    logger.info(
        "Previous Runs %s %s day%d for %s: %d hours (%s .. %s)",
        model,
        ",".join(variables),
        lead_days,
        location,
        len(frame),
        frame.index.min(),
        frame.index.max(),
    )
    return frame.reset_index()
