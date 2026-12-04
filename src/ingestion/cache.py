"""ingestion/cache.py — Manifest-backed CSV caches for acquired source data.

Every network source the ingest stage acquires (prices and load, generation
per type, cross-border flows, weather per location) is cached the same way:
a directory with one CSV per *key* and a ``manifest.json`` mapping each key
to an entry::

    {source, sha256, date_range: [start, end], row_count,
     <items_key>: [...], downloaded_at, ...extra}

``<items_key>`` names what the entry covers (``generation_sources``,
``variables``, ...) and is chosen per cache, so existing on-disk caches stay
valid. ``date_range`` is the window the entry was *requested* for, not the
first and last row: a source with no data at the window's edge is still a
complete answer for that window, and recording the rows instead would make
every later run miss. A hit requires the entry to cover both the requested
window and the requested items, and to match any required fields (the
ENTSO-E caches require their ``bidding_zone``). Malformed entries count as a
miss, never a crash.

Cache hits are clipped to the requested window (:func:`clip_to_window`): a
cache may be wider than what a run asks for, and returning the whole file
would silently extend the data beyond the configured range.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.ingestion.manifest import save_raw_data

MODULE_LOGGER_NAME = "src.ingestion.cache"
logger = logging.getLogger(MODULE_LOGGER_NAME)

MANIFEST_NAME = "manifest.json"


def _as_utc(ts: pd.Timestamp | str) -> pd.Timestamp:
    """A tz-aware UTC timestamp (naive values are taken as UTC)."""
    stamp = pd.Timestamp(ts)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def clip_to_window(
    df: pd.DataFrame,
    start: pd.Timestamp | str,
    end: pd.Timestamp | str,
    date_col: str = "timestamp",
) -> pd.DataFrame:
    """Keep only rows inside the hours ``start .. end`` (both inclusive).

    The window is whole hours, so the end hour is kept in full: quarter-hour
    rows such as ``end + 45min`` stay, ``end + 1h`` does not. For hourly data
    this is ``start <= date_col <= end``.

    Args:
        df: Frame with a tz-aware UTC ``date_col`` column.
        start: First hour (naive values are taken as UTC).
        end: Last hour (naive values are taken as UTC).
        date_col: Name of the timestamp column.

    Returns:
        The clipped frame with a fresh index.
    """
    ts = df[date_col]
    stop = _as_utc(end).floor("h") + pd.Timedelta(hours=1)
    mask = (ts >= _as_utc(start)) & (ts < stop)
    return df.loc[mask].reset_index(drop=True)


class CsvCache:
    """One cache directory: ``{key}.csv`` files plus a shared manifest.

    Args:
        directory: The cache directory (created on first write).
        items_key: Manifest field listing what an entry covers (e.g.
            ``"variables"`` for weather, ``"generation_sources"`` for the
            generation mix).
    """

    def __init__(self, directory: str | Path, items_key: str) -> None:
        self.directory = Path(directory)
        self.items_key = items_key

    @property
    def manifest_path(self) -> Path:
        """Path of the cache manifest."""
        return self.directory / MANIFEST_NAME

    def csv_path(self, key: str) -> Path:
        """Path of one key's CSV."""
        return self.directory / f"{key}.csv"

    def read_manifest(self) -> dict[str, Any]:
        """The whole manifest (empty when absent)."""
        if not self.manifest_path.exists():
            return {}
        with open(self.manifest_path, encoding="utf-8") as handle:
            data: dict[str, Any] = json.load(handle)
        return data

    def entry(self, key: str) -> dict[str, Any] | None:
        """One key's manifest entry, or ``None`` when not cached."""
        entry: dict[str, Any] | None = self.read_manifest().get(key)
        return entry

    def covers(
        self,
        entry: dict[str, Any],
        start: pd.Timestamp | str,
        end: pd.Timestamp | str,
        items: Sequence[str],
        require: Mapping[str, Any] | None = None,
    ) -> bool:
        """Whether ``entry`` covers the window and every requested item.

        Args:
            entry: A manifest entry.
            start: Requested window start.
            end: Requested window end.
            items: Requested items (checked against ``items_key``).
            require: Fields the entry must hold with exactly these values
                (e.g. ``{"bidding_zone": "PL"}``); an entry without the field
                is a miss.

        Malformed entries are treated as a miss rather than crashing.
        """
        try:
            cached_start = _as_utc(entry["date_range"][0])
            cached_end = _as_utc(entry["date_range"][1])
            return bool(
                cached_start <= _as_utc(start)
                and cached_end >= _as_utc(end)
                and set(items) <= set(entry[self.items_key])
                and all(
                    entry.get(field) == value
                    for field, value in (require or {}).items()
                )
            )
        except (KeyError, IndexError, TypeError, ValueError):
            return False

    def read(
        self,
        key: str,
        start: pd.Timestamp | str | None = None,
        end: pd.Timestamp | str | None = None,
    ) -> pd.DataFrame:
        """Read one key's CSV (timestamp parsed to tz-aware UTC, sorted).

        Args:
            key: The cache key.
            start: Optional window start; with ``end``, the frame is clipped.
            end: Optional window end.

        Returns:
            The cached frame, clipped to ``[start, end]`` when both are given.
        """
        df = pd.read_csv(self.csv_path(key))
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.as_unit("ns")
        df = df.sort_values("timestamp").reset_index(drop=True)
        if start is not None and end is not None:
            df = clip_to_window(df, start, end)
        return df

    def write(
        self,
        key: str,
        df: pd.DataFrame,
        source: str,
        items: Sequence[str],
        extra: dict[str, Any] | None = None,
        window: tuple[pd.Timestamp, pd.Timestamp] | None = None,
    ) -> dict[str, Any]:
        """Persist one key's CSV and record its manifest entry.

        Other keys' entries are kept, so per-key caches (weather locations)
        share one manifest.

        Args:
            key: The cache key.
            df: Frame with a tz-aware UTC ``timestamp`` column.
            source: Provenance (``"entsoe"``, ``"open-meteo"``,
                ``"synthetic"``).
            items: What the entry covers (stored under ``items_key``).
            extra: Additional manifest fields (e.g. per-column coverage).
            window: The ``(start, end)`` the entry was requested for, stored
                as ``date_range``. Defaults to the frame's first and last
                timestamp.

        Returns:
            The manifest entry written.
        """
        self.directory.mkdir(parents=True, exist_ok=True)
        entry: dict[str, Any] = {
            "source": source,
            "sha256": save_raw_data(df, str(self.csv_path(key))),
            "date_range": [
                _as_utc(stamp).isoformat()
                for stamp in (
                    window
                    if window is not None
                    else (df["timestamp"].min(), df["timestamp"].max())
                )
            ],
            "row_count": len(df),
            self.items_key: list(items),
            "downloaded_at": datetime.now(UTC).isoformat(),
            **(extra or {}),
        }
        manifest = self.read_manifest()
        manifest[key] = entry
        with open(self.manifest_path, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2)
        logger.info("Cache manifest updated: %s [%s]", self.manifest_path, key)
        return entry
