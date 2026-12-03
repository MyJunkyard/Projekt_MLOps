"""ingestion/window.py — The one time window every ingested source covers.

``data.entsoe.start_date`` and ``data.entsoe.end_date`` are calendar days in
UTC, both inclusive. They resolve to a range of whole UTC hours, from
``start_date 00:00`` to ``end_date 23:00``. Prices, load, generation,
cross-border flows and weather are all acquired for exactly this window, so
the raw data never extends past the configured range.

Without ``end_date`` the window ends at the current hour, so it moves on
every run: the data is not reproducible and no cache can be reused. An
``end_date`` in the future is cut back to the current hour.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.config.models import EntsoeConfig

_ONE_DAY = pd.Timedelta(days=1)
_ONE_HOUR = pd.Timedelta(hours=1)


@dataclass(frozen=True)
class IngestWindow:
    """A range of whole UTC hours, both ends inclusive.

    Attributes:
        start: First hour (``start_date 00:00 UTC``).
        end: Last hour.
        pinned: Whether ``end`` comes from ``end_date`` (a fixed window),
            rather than from the current hour (a moving one).
    """

    start: pd.Timestamp
    end: pd.Timestamp
    pinned: bool = False

    @property
    def hours(self) -> int:
        """Number of hourly timestamps in the window."""
        return int((self.end - self.start) / _ONE_HOUR) + 1


def ingest_window(
    entsoe: EntsoeConfig, now: pd.Timestamp | None = None
) -> IngestWindow:
    """Resolve the configured dates to the ingest window.

    Args:
        entsoe: ``EntsoeConfig`` with ``start_date`` and optional ``end_date``.
        now: The current time (defaults to now, UTC); injectable for tests.

    Returns:
        The window from ``start_date 00:00 UTC`` to ``end_date 23:00 UTC``,
        or to the current hour when ``end_date`` is unset or in the future.

    Raises:
        ValueError: If the window is empty (``start_date`` in the future).
    """
    current = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    if current.tzinfo is None:
        current = current.tz_localize("UTC")
    current_hour = current.tz_convert("UTC").floor("h")
    start = pd.Timestamp(entsoe.start_date, tz="UTC")
    if entsoe.end_date is None:
        end, pinned = current_hour, False
    else:
        last_hour = pd.Timestamp(entsoe.end_date, tz="UTC") + _ONE_DAY - _ONE_HOUR
        end, pinned = min(last_hour, current_hour), last_hour <= current_hour
    if end < start:
        raise ValueError(
            f"data.entsoe.start_date {entsoe.start_date} is in the future — "
            "there is no data to ingest"
        )
    return IngestWindow(start, end, pinned)
