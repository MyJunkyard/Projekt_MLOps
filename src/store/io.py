"""store/io.py — Append-only persistence and as-of reads of the information store.

Layout under the store root (``serving.forecast.store_dir``)::

    {kind}/{source}/date={knowledge date}/{knowledge time}.parquet
    fetch_log/date={fetch date}/{fetch time}.parquet

Files are only ever added, never rewritten, so the store is its own history.

- **Actuals** are written diff-based: a row is stored only when its
  ``(series, valid_time)`` is new or its value differs from the newest stored
  version, so re-fetching an overlapping window stores the new hours and the
  revisions, nothing else. The first ``knowledge_time`` of an hour is when it
  was first seen (:meth:`InformationStore.first_seen`), the publication
  statistic of the availability study.
- **Forecasts** are written whole: every fetch is a new vintage, and vintages
  of the same hour never overwrite each other.

:meth:`InformationStore.as_of` answers "what was known at time ``t``": per
``(series, kind, source, valid_time)`` the newest version with
``knowledge_time <= t``.

At the expected volume (about 10^5 rows a day at most) every read scans the
files; a database is not needed.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from src.store.model import (
    KIND_ACTUAL,
    STORE_COLUMNS,
    as_utc,
    validate_records,
)

MODULE_LOGGER_NAME = "src.store.io"
logger = logging.getLogger(MODULE_LOGGER_NAME)

#: Directory of the fetch log under the store root.
FETCH_LOG_DIR = "fetch_log"

#: Columns of the fetch log.
FETCH_LOG_COLUMNS = [
    "fetch_time",
    "knowledge_time",
    "source",
    "group",
    "status",
    "rows_received",
    "rows_written",
    "valid_end",
    "error",
]

#: Values closer than this are the same version (float noise of the source).
_VALUE_TOLERANCE = 1e-9

_SERIES_KEY = ["series", "kind", "source", "valid_time"]


def _file_stem(stamp: pd.Timestamp) -> str:
    """File name of a write at ``stamp`` (microseconds keep names unique)."""
    return stamp.strftime("%H%M%S%f")


def _unused(path: Path) -> Path:
    """``path``, or ``path`` with a ``_N`` suffix when it is taken (same time)."""
    candidate, counter = path, 1
    while candidate.exists():
        candidate = path.with_name(f"{path.stem}_{counter}{path.suffix}")
        counter += 1
    return candidate


def _write_parquet(frame: pd.DataFrame, path: Path) -> None:
    """Write atomically: a temporary file renamed into place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    frame.to_parquet(temporary, index=False)
    os.replace(temporary, path)


class InformationStore:
    """The information store under one root directory.

    Args:
        root: Store root (created on first write).
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    # -- writes ------------------------------------------------------------

    def append(self, records: pd.DataFrame) -> int:
        """Store new records (actuals diff-based, forecasts whole).

        Args:
            records: Store records (``store.model`` contract).

        Returns:
            The number of rows written.
        """
        records = validate_records(records)
        if records.empty:
            return 0
        written = 0
        groups = records.groupby(["kind", "source", "knowledge_time"], sort=True)
        for (kind, source, knowledge_time), part in groups:
            if kind == KIND_ACTUAL:
                part = self._changed_actuals(part)
            if part.empty:
                continue
            stamp = pd.Timestamp(knowledge_time)
            path = (
                self.root
                / str(kind)
                / str(source)
                / f"date={stamp.date().isoformat()}"
                / f"{_file_stem(stamp)}.parquet"
            )
            path = _unused(path)
            _write_parquet(part.reset_index(drop=True), path)
            written += len(part)
            logger.debug("stored %d %s/%s rows in %s", len(part), kind, source, path)
        return written

    def _changed_actuals(self, part: pd.DataFrame) -> pd.DataFrame:
        """The rows of ``part`` that are new or differ from the newest version."""
        latest = self.as_of(
            None,
            kind=KIND_ACTUAL,
            source=str(part["source"].iloc[0]),
            series=sorted(part["series"].unique()),
            valid_start=part["valid_time"].min(),
            valid_end=part["valid_time"].max(),
        )
        if latest.empty:
            return part
        merged = part.merge(
            latest[[*_SERIES_KEY, "value"]],
            on=_SERIES_KEY,
            how="left",
            suffixes=("", "_stored"),
        )
        stored = merged["value_stored"].to_numpy(dtype=float)
        new = merged["value"].to_numpy(dtype=float)
        same = ~np.isnan(stored) & np.isclose(
            new, stored, rtol=_VALUE_TOLERANCE, atol=_VALUE_TOLERANCE
        )
        return part.loc[~same].reset_index(drop=True)

    # -- reads -------------------------------------------------------------

    def _files(
        self,
        kind: str | None,
        source: str | None,
        knowledge_until: pd.Timestamp | None,
    ) -> list[Path]:
        """Record files of a kind/source, skipping dates after ``knowledge_until``."""
        kinds = [kind] if kind is not None else None
        files: list[Path] = []
        if not self.root.exists():
            return files
        for kind_dir in sorted(p for p in self.root.iterdir() if p.is_dir()):
            if kind_dir.name == FETCH_LOG_DIR:
                continue
            if kinds is not None and kind_dir.name not in kinds:
                continue
            for source_dir in sorted(p for p in kind_dir.iterdir() if p.is_dir()):
                if source is not None and source_dir.name != source:
                    continue
                for date_dir in sorted(source_dir.glob("date=*")):
                    day = pd.Timestamp(date_dir.name.removeprefix("date="))
                    if (
                        knowledge_until is not None
                        and day.date() > knowledge_until.date()
                    ):
                        continue
                    files.extend(sorted(date_dir.glob("*.parquet")))
        return files

    def read(
        self,
        *,
        kind: str | None = None,
        source: str | None = None,
        series: Sequence[str] | None = None,
        valid_start: pd.Timestamp | str | None = None,
        valid_end: pd.Timestamp | str | None = None,
        knowledge_until: pd.Timestamp | str | None = None,
        min_age: pd.Timedelta | None = None,
    ) -> pd.DataFrame:
        """Every stored version matching the filters (both time ends inclusive).

        ``min_age`` keeps only values received at least that long after their
        hour started: with ``1 h + publication lag`` the past hours of a
        forecast vintage (stand-ins for observations), never its forecasts.

        Returns:
            Store records sorted by the version key (empty with the store
            columns when nothing matches).
        """
        until = None if knowledge_until is None else as_utc(knowledge_until)
        frames = [pd.read_parquet(path) for path in self._files(kind, source, until)]
        frames = [frame for frame in frames if not frame.empty]
        if not frames:
            return validate_records(pd.DataFrame(columns=STORE_COLUMNS))
        records = pd.concat(frames, ignore_index=True)
        mask = np.ones(len(records), dtype=bool)
        if series is not None:
            mask &= records["series"].isin(list(series)).to_numpy()
        if valid_start is not None:
            mask &= (records["valid_time"] >= as_utc(valid_start)).to_numpy()
        if valid_end is not None:
            mask &= (records["valid_time"] <= as_utc(valid_end)).to_numpy()
        if until is not None:
            mask &= (records["knowledge_time"] <= until).to_numpy()
        if min_age is not None:
            age = records["knowledge_time"] - records["valid_time"]
            mask &= (age >= min_age).to_numpy()
        return validate_records(records.loc[mask])

    def as_of(
        self,
        knowledge_time: pd.Timestamp | str | None,
        *,
        kind: str | None = None,
        source: str | None = None,
        series: Sequence[str] | None = None,
        valid_start: pd.Timestamp | str | None = None,
        valid_end: pd.Timestamp | str | None = None,
        min_age: pd.Timedelta | None = None,
    ) -> pd.DataFrame:
        """What was known at ``knowledge_time`` (``None`` = everything stored).

        ``min_age`` as in :meth:`read`: the newest version among those old
        enough, e.g. the newest vintage that had already seen the hour.

        Returns:
            One row per ``(series, kind, source, valid_time)``: the version
            with the latest ``knowledge_time`` at or before the given time.
        """
        records = self.read(
            kind=kind,
            source=source,
            series=series,
            valid_start=valid_start,
            valid_end=valid_end,
            knowledge_until=knowledge_time,
            min_age=min_age,
        )
        if records.empty:
            return records
        latest = records.sort_values("knowledge_time").drop_duplicates(
            subset=_SERIES_KEY, keep="last"
        )
        return latest.sort_values(_SERIES_KEY).reset_index(drop=True)

    def first_seen(
        self,
        *,
        kind: str = KIND_ACTUAL,
        source: str | None = None,
        series: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        """When each hour of each series was first received.

        Returns:
            ``series``, ``source``, ``valid_time``, ``first_seen`` (the
            earliest ``knowledge_time``), sorted.
        """
        records = self.read(kind=kind, source=source, series=series)
        columns = ["series", "source", "valid_time", "first_seen"]
        if records.empty:
            return pd.DataFrame(columns=columns)
        first = (
            records.groupby(["series", "source", "valid_time"], as_index=False)[
                "knowledge_time"
            ]
            .min()
            .rename(columns={"knowledge_time": "first_seen"})
        )
        return first[columns]

    # -- fetch log ----------------------------------------------------------

    def log_fetch(self, entries: pd.DataFrame) -> None:
        """Append fetch-log entries (one file per fetch run).

        Args:
            entries: Rows with :data:`FETCH_LOG_COLUMNS`; ``fetch_time`` is
                the same for the whole run.

        Raises:
            ValueError: If a column is missing.
        """
        missing = [c for c in FETCH_LOG_COLUMNS if c not in entries.columns]
        if missing:
            raise ValueError(f"fetch-log entries lack column(s) {missing}")
        if entries.empty:
            return
        stamp = pd.Timestamp(entries["fetch_time"].iloc[0])
        path = (
            self.root
            / FETCH_LOG_DIR
            / f"date={stamp.date().isoformat()}"
            / f"{_file_stem(stamp)}.parquet"
        )
        path = _unused(path)
        _write_parquet(entries[FETCH_LOG_COLUMNS].reset_index(drop=True), path)

    def read_fetch_log(self) -> pd.DataFrame:
        """Every fetch-log entry, sorted by fetch time."""
        directory = self.root / FETCH_LOG_DIR
        files = sorted(directory.glob("date=*/*.parquet")) if directory.exists() else []
        frames = [pd.read_parquet(path) for path in files]
        frames = [frame for frame in frames if not frame.empty]
        if not frames:
            return pd.DataFrame(columns=FETCH_LOG_COLUMNS)
        log = pd.concat(frames, ignore_index=True)
        return log.sort_values(["fetch_time", "source", "group"]).reset_index(drop=True)
