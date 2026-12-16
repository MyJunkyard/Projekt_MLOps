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

A window the cache does not cover is acquired incrementally
(:meth:`CsvCache.refresh_plan`, :meth:`CsvCache.assemble`): only the hours
before the cached range and after it are downloaded, the tail together with a
refresh overlap (``data.entsoe.refresh_overlap_days``), because the last
cached hours may have been incomplete or preliminary when they were fetched.
Downloaded ranges replace the cached rows they cover. The entry is downloaded
in full when it is missing, malformed, for other items or required fields,
from another source, or disjoint from the request, and when a full refresh
is forced.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from src.common.atomic import write_text_atomic
from src.common.clock import ONE_HOUR
from src.common.columns import TIMESTAMP_COL
from src.ingestion.manifest import save_raw_data

MODULE_LOGGER_NAME = "src.ingestion.cache"
logger = logging.getLogger(MODULE_LOGGER_NAME)

MANIFEST_NAME = "manifest.json"

#: Default refresh overlap at the tail of an extended cache.
DEFAULT_REFRESH_OVERLAP_DAYS = 7


@dataclass(frozen=True)
class RefreshPolicy:
    """How a cache that does not cover the request is acquired.

    Attributes:
        overlap: Span before the cached end that is downloaded again when
            the cache is extended at its tail.
        full: Ignore cached entries and download the whole window.
    """

    overlap: pd.Timedelta = pd.Timedelta(days=DEFAULT_REFRESH_OVERLAP_DAYS)
    full: bool = False

    @classmethod
    def from_days(cls, overlap_days: int, full: bool = False) -> RefreshPolicy:
        """The policy for an overlap given in days."""
        return cls(overlap=pd.Timedelta(days=overlap_days), full=full)


DEFAULT_REFRESH = RefreshPolicy()


@dataclass(frozen=True)
class RefreshPlan:
    """What an ingest has to download for one cache key.

    Attributes:
        kind: ``"hit"`` (the cache covers the request), ``"extend"`` (download
            ``ranges`` and merge them with the cached rows) or ``"full"``
            (download the requested window).
        ranges: Hour ranges ``(start, end)`` to download, both inclusive.
        window: The window the entry covers after the download.
    """

    kind: Literal["hit", "extend", "full"]
    ranges: tuple[tuple[pd.Timestamp, pd.Timestamp], ...] = field(default=())
    window: tuple[pd.Timestamp, pd.Timestamp] | None = None

    @property
    def is_hit(self) -> bool:
        """Whether nothing needs downloading."""
        return self.kind == "hit"

    def describe(self) -> str:
        """The ranges as text, for logs."""
        return ", ".join(f"{a} .. {b}" for a, b in self.ranges)


def _as_utc(ts: pd.Timestamp | str) -> pd.Timestamp:
    """A tz-aware UTC timestamp (naive values are taken as UTC)."""
    stamp = pd.Timestamp(ts)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def clip_to_window(
    df: pd.DataFrame,
    start: pd.Timestamp | str,
    end: pd.Timestamp | str,
    date_col: str = TIMESTAMP_COL,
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
        format_version: What the stored values mean. Written to every entry
            (``format_version``); an entry of another version (none = 1) is
            never a hit and never extended, so a change of definition always
            downloads the whole window again.
    """

    def __init__(
        self, directory: str | Path, items_key: str, format_version: int = 1
    ) -> None:
        self.directory = Path(directory)
        self.items_key = items_key
        self.format_version = format_version

    def current_format(self, entry: Mapping[str, Any]) -> bool:
        """Whether ``entry`` was written with this cache's format version."""
        return entry.get("format_version", 1) == self.format_version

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
                self.current_format(entry)
                and cached_start <= _as_utc(start)
                and cached_end >= _as_utc(end)
                and set(items) <= set(entry[self.items_key])
                and all(
                    entry.get(field) == value
                    for field, value in (require or {}).items()
                )
            )
        except (KeyError, IndexError, TypeError, ValueError):
            return False

    def refresh_plan(
        self,
        entry: dict[str, Any] | None,
        start: pd.Timestamp | str,
        end: pd.Timestamp | str,
        items: Sequence[str],
        *,
        source: str,
        require: Mapping[str, Any] | None = None,
        refresh: RefreshPolicy = DEFAULT_REFRESH,
    ) -> RefreshPlan:
        """Decide what to download for ``[start, end]`` given the cached entry.

        Args:
            entry: The key's manifest entry, or ``None``.
            start: Requested window start.
            end: Requested window end.
            items: Requested items (checked against ``items_key``).
            source: The source a download would come from; an entry from
                another source is never extended.
            require: Fields the entry must hold with exactly these values.
            refresh: Overlap and the full-refresh switch.

        Returns:
            ``hit`` when the entry covers the request (whatever its source;
            the caller decides whether a synthetic hit is acceptable),
            ``extend`` with the head and tail ranges when the entry can be
            completed, ``full`` otherwise.
        """
        start, end = _as_utc(start), _as_utc(end)
        full = RefreshPlan("full", ((start, end),), (start, end))
        if entry is None or refresh.full or not self.current_format(entry):
            return full
        if self.covers(entry, start, end, items, require):
            return RefreshPlan("hit", (), (start, end))
        try:
            cached_start = _as_utc(entry["date_range"][0])
            cached_end = _as_utc(entry["date_range"][1])
            usable = (
                set(items) <= set(entry[self.items_key])
                and all(
                    entry.get(name) == value
                    for name, value in (require or {}).items()
                )
                and entry.get("source") == source
            )
        except (KeyError, IndexError, TypeError, ValueError):
            return full
        disjoint = start > cached_end + ONE_HOUR or end < cached_start - ONE_HOUR
        if not usable or disjoint:
            return full
        ranges = []
        if start < cached_start:
            ranges.append((start, cached_start - ONE_HOUR))
        if end > cached_end:
            tail_start = max(cached_end - refresh.overlap, cached_start)
            ranges.append((tail_start.floor("h"), end))
        window = (min(start, cached_start), max(end, cached_end))
        return RefreshPlan("extend", tuple(ranges), window)

    def assemble(
        self,
        key: str,
        plan: RefreshPlan,
        download: Callable[[pd.Timestamp, pd.Timestamp], pd.DataFrame],
    ) -> pd.DataFrame:
        """Download the plan's ranges and merge them with the cached rows.

        Each downloaded part is clipped to its range and replaces every
        cached row inside that range (also rows the source no longer
        returns), so a refreshed overlap holds exactly the new answer.

        Args:
            key: The cache key.
            plan: An ``extend`` or ``full`` plan from :meth:`refresh_plan`.
            download: ``download(start, end)`` returning a frame with a
                tz-aware UTC ``timestamp`` column for ``[start, end]``.

        Returns:
            The frame for ``plan.window``, sorted by timestamp.
        """
        if plan.is_hit:
            raise ValueError("a cache hit has nothing to download")
        parts = []
        for range_start, range_end in plan.ranges:
            part = download(range_start, range_end)
            parts.append(clip_to_window(part, range_start, range_end))
        if plan.kind == "full":
            frame = parts[0]
        else:
            cached = self.read(key)
            keep = pd.Series(True, index=cached.index)
            for range_start, range_end in plan.ranges:
                stop = range_end.floor("h") + ONE_HOUR
                keep &= ~cached[TIMESTAMP_COL].between(
                    range_start, stop, inclusive="left"
                )
            frame = pd.concat([cached.loc[keep], *parts], ignore_index=True)
        stamps = pd.to_datetime(frame[TIMESTAMP_COL], utc=True)
        frame[TIMESTAMP_COL] = stamps.dt.as_unit("ns")
        return frame.sort_values(TIMESTAMP_COL).reset_index(drop=True)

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
        df[TIMESTAMP_COL] = pd.to_datetime(df[TIMESTAMP_COL], utc=True).dt.as_unit("ns")
        df = df.sort_values(TIMESTAMP_COL).reset_index(drop=True)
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
                    else (df[TIMESTAMP_COL].min(), df[TIMESTAMP_COL].max())
                )
            ],
            "row_count": len(df),
            "format_version": self.format_version,
            self.items_key: list(items),
            "downloaded_at": datetime.now(UTC).isoformat(),
            **(extra or {}),
        }
        manifest = self.read_manifest()
        manifest[key] = entry
        write_text_atomic(json.dumps(manifest, indent=2), self.manifest_path)
        logger.info("Cache manifest updated: %s [%s]", self.manifest_path, key)
        return entry


def log_plan(label: str, plan: RefreshPlan, entry: dict[str, Any] | None) -> None:
    """Log what an ingest downloads for one cache (INFO).

    Args:
        label: The cache, for the message (``"generation"``, ``"weather warsaw"``).
        plan: The plan from :meth:`CsvCache.refresh_plan`.
        entry: The manifest entry the plan was made from.
    """
    if plan.kind == "extend" and entry is not None:
        logger.info(
            "%s: cached %s .. %s; downloading %s",
            label,
            entry["date_range"][0],
            entry["date_range"][1],
            plan.describe(),
        )
    elif plan.kind == "full":
        logger.info("%s: full download %s", label, plan.describe())
