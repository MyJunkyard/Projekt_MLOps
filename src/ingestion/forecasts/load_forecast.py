"""ingestion/forecasts/load_forecast.py — ENTSO-E day-ahead load forecast history.

The Transparency Platform keeps only the latest version of a forecast, so
the history is treated as what was known by the publication deadline
(two hours before the day-ahead gate closure, ≈ 10:00 D−1). The vintages the
information store collects live are the check of that assumption.
"""

from __future__ import annotations

import logging
import time

import pandas as pd

from src.config.models import LOAD_COLUMN, EntsoeConfig
from src.ingestion.entsoe import download_load_forecast
from src.ingestion.entsoe_frames import complete_hour_means

MODULE_LOGGER_NAME = "src.ingestion.forecasts.load_forecast"
logger = logging.getLogger(MODULE_LOGGER_NAME)

#: Tries per calendar year (ENTSO-E answers transient 5xx, e.g. 599).
ATTEMPTS = 5
RETRY_PAUSE_SECONDS = 20.0


def download_load_forecast_history(
    entsoe: EntsoeConfig,
    start: pd.Timestamp,
    end: pd.Timestamp,
    *,
    attempts: int = ATTEMPTS,
    pause_seconds: float = RETRY_PAUSE_SECONDS,
) -> pd.DataFrame:
    """The day-ahead load forecast over ``[start, end]``, hourly.

    Downloaded per calendar year with retries. Hours are complete-hour means
    (``entsoe_frames.complete_hour_means``, judged per hour, so the switch
    from hourly to quarter-hourly values in 2024 keeps both parts), the rule
    the information store applies to the live vintages.

    Args:
        entsoe: ``EntsoeConfig`` (bidding zone).
        start: Range start (tz-aware).
        end: Range end, inclusive (tz-aware).
        attempts: Tries per year.
        pause_seconds: Pause before a retry.

    Returns:
        ``timestamp`` (UTC hour start) and ``load_mw``.

    Raises:
        ValueError: If a year still fails after ``attempts`` tries.
    """
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    chunks = []
    for year in range(start.year, end.year + 1):
        chunk_start = max(start, pd.Timestamp(f"{year}-01-01", tz="UTC"))
        chunk_end = min(end, pd.Timestamp(f"{year}-12-31 23:00", tz="UTC"))
        for attempt in range(1, attempts + 1):
            try:
                chunks.append(download_load_forecast(entsoe, chunk_start, chunk_end))
                break
            except ValueError as exc:
                if attempt == attempts:
                    raise
                logger.warning(
                    "load forecast %d attempt %d/%d failed: %s; retrying in %.0f s",
                    year,
                    attempt,
                    attempts,
                    exc,
                    pause_seconds,
                )
                time.sleep(pause_seconds)
    raw = pd.concat(chunks).sort_index()
    raw = raw[~raw.index.duplicated(keep="last")]
    hourly = complete_hour_means(raw[LOAD_COLUMN])
    frame = pd.DataFrame(
        {
            "timestamp": pd.DatetimeIndex(hourly.index).tz_convert("UTC").as_unit("ns"),
            LOAD_COLUMN: hourly.to_numpy(dtype=float),
        }
    )
    logger.info("Load forecast history: %d hours", len(frame))
    return frame
