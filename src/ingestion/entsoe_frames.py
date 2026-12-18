"""ingestion/entsoe_frames.py — Canonical shapes of ENTSO-E answers.

entsoe-py returns the same document in different shapes depending on the
data in the requested window: generation per production type (PSR) comes as
single-level columns while no type has a second flow, as two-level columns
``(type, "Actual Aggregated" | "Actual Consumption")`` once one has (in PL
from 2025-01-01, pumped storage and later energy storage), and as plain tuple
columns after concatenating chunks of both shapes. Series switch from hourly
to quarter-hourly at different dates (load and generation mid-2024, prices
2025-10-01, flows). Every reader therefore goes through this module, for the
training ingest and the information store alike:

- :func:`psr_frame` turns any generation answer into two-level columns
  ``(psr_type, flow)``, ``flow`` in ``{"generation", "consumption"}``, and
  rejects names it does not know;
- :func:`complete_hour_means` averages a series into hours, keeping only
  **complete** hours;
- :func:`map_generation_sources` sums the production types of each configured
  source from the generation flow, with an exact type table
  (:data:`SOURCE_PSR_TYPES`).

Definitions (user decisions 2026-12-10): ``coal_mw`` = hard coal + lignite +
coal-derived gas; ``hydro_mw`` = generation of pumped storage, run-of-river
and reservoir (pumping consumption is not subtracted, not added); a source's
hour is missing unless every one of its production types is known for it.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
import pandas as pd
from entsoe.mappings import PSRTYPE_MAPPINGS

from src.common.columns import TIMESTAMP_COL

MODULE_LOGGER_NAME = "src.ingestion.entsoe_frames"
logger = logging.getLogger(MODULE_LOGGER_NAME)

GENERATION = "generation"
CONSUMPTION = "consumption"

#: entsoe-py's second column level → our flow name.
_FLOW_LABELS = {"Actual Aggregated": GENERATION, "Actual Consumption": CONSUMPTION}

#: Every production-type name entsoe-py can return.
KNOWN_PSR_TYPES = frozenset(PSRTYPE_MAPPINGS.values())

#: Spellings of older entsoe-py versions → the current name.
_PSR_ALIASES = {"Hydro Run-of-river and poundage": "Hydro Run-of-river and pondage"}

#: Production types of each generation source (exact names, generation flow).
SOURCE_PSR_TYPES: dict[str, tuple[str, ...]] = {
    "wind": ("Wind Onshore", "Wind Offshore"),
    "solar": ("Solar",),
    "coal": (
        "Fossil Hard coal",
        "Fossil Brown coal/Lignite",
        "Fossil Coal-derived gas",
    ),
    "gas": ("Fossil Gas",),
    "nuclear": ("Nuclear",),
    "hydro": (
        "Hydro Pumped Storage",
        "Hydro Run-of-river and pondage",
        "Hydro Water Reservoir",
    ),
}

#: A production type whose last value lies further back than this before the
#: end of the data is taken as discontinued (it adds 0 afterwards); a shorter
#: silence is a publication gap (the source's hours are missing).
DISCONTINUED_AFTER = pd.Timedelta(days=7)

#: Production types the zone did not have before their first published value
#: (no offshore farm before 2026-07, no nuclear plant): 0 where unpublished.
#: Every other type existed throughout, so an hour before its first value is
#: unknown (NaN), e.g. Solar, which ENTSO-E publishes for PL only from
#: 2020-04-10 although PV was installed.
ZERO_WHEN_UNPUBLISHED = frozenset({"Wind Offshore", "Nuclear"})

_HOUR = pd.Timedelta(hours=1)

#: Regular sub-hour grids an hour may be published on (values per hour →
#: minutes past the hour).
_GRIDS = {
    1: frozenset({0}),
    2: frozenset({0, 30}),
    4: frozenset({0, 15, 30, 45}),
}


# ---------------------------------------------------------------------------
# Shapes
# ---------------------------------------------------------------------------


def utc_index(frame: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """The frame with a tz-aware UTC ``DatetimeIndex`` in ns.

    Raises:
        ValueError: If the index is not tz-aware datetimes.
    """
    index = frame.index
    if not isinstance(index, pd.DatetimeIndex) or index.tz is None:
        raise ValueError("ENTSO-E frames need a tz-aware DatetimeIndex")
    out = frame.copy()
    out.index = index.tz_convert("UTC").as_unit("ns")
    return out


def psr_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """Any entsoe-py generation answer as ``(psr_type, flow)`` columns.

    Single-level columns are the generation flow; two-level and tuple
    columns carry their flow in the second element. Values are floats,
    the index is UTC.

    A long query is answered in several documents, which entsoe-py
    concatenates; when the publication shape changes inside the query
    (e.g. consumption columns from 2025-01-01) the same ``(type, flow)``
    arrives once as a plain and once as a tuple column, each covering its
    own timestamps. Such columns are merged; overlapping values must agree.

    Args:
        raw: ``query_generation`` / ``query_wind_and_solar_forecast`` result.

    Returns:
        A frame with two-level columns ``(psr_type, flow)``, sorted.

    Raises:
        ValueError: If a production type or a flow label is unknown, or
            columns of the same ``(type, flow)`` disagree at a timestamp.
    """
    pairs = []
    for column in raw.columns:
        if isinstance(column, tuple):
            if len(column) != 2:
                raise ValueError(f"unexpected generation column {column!r}")
            name, label = column
            if label not in _FLOW_LABELS:
                logger.error("Unknown generation flow label %r", label)
                raise ValueError(f"unknown generation flow label {label!r}")
            flow = _FLOW_LABELS[label]
        else:
            name, flow = column, GENERATION
        name = _PSR_ALIASES.get(name, name)
        if name not in KNOWN_PSR_TYPES:
            logger.error("Unknown production type %r", name)
            raise ValueError(f"unknown ENTSO-E production type {name!r}")
        pairs.append((str(name), flow))
    values = raw.to_numpy(dtype=float)
    merged: dict[tuple[str, str], pd.Series] = {}
    for position, pair in enumerate(pairs):
        column = pd.Series(values[:, position], index=raw.index)
        if pair not in merged:
            merged[pair] = column
            continue
        previous = merged[pair]
        both = previous.notna() & column.notna()
        if not np.allclose(previous[both], column[both]):
            logger.error("Conflicting duplicate generation columns %s", pair)
            raise ValueError(f"conflicting duplicate generation columns {pair}")
        merged[pair] = previous.combine_first(column)
    if len(merged) < len(pairs):
        logger.debug("merged %d duplicate generation columns", len(pairs) - len(merged))
    if merged:
        out = pd.concat(merged, axis=1)
        out.columns = pd.MultiIndex.from_tuples(
            list(merged), names=["psr_type", "flow"]
        )
    else:
        out = pd.DataFrame(
            index=raw.index,
            columns=pd.MultiIndex.from_tuples([], names=["psr_type", "flow"]),
        )
    out = utc_index(out)
    return out.sort_index(axis=1)


def empty_psr_frame() -> pd.DataFrame:
    """A :func:`psr_frame`-shaped frame without rows or columns."""
    columns = pd.MultiIndex.from_tuples([], names=["psr_type", "flow"])
    return pd.DataFrame(index=pd.DatetimeIndex([], tz="UTC"), columns=columns)


# ---------------------------------------------------------------------------
# Complete hours
# ---------------------------------------------------------------------------


def complete_hour_means(series: pd.Series) -> pd.Series:
    """Hourly means of the hours a series has **completely**.

    An hour is complete when its values sit on one regular grid of the
    hour: four quarter-hours (``:00 :15 :30 :45``), two half-hours, or a
    single ``:00`` value whose neighbouring values are at least an hour
    away (hourly data). A lone ``:00`` value next to quarter-hours is the
    first quarter of a partly published hour, not an hourly value. Each hour
    is judged on its own timestamps, so a series that changes resolution in
    the middle of a day keeps both parts.

    Args:
        series: Values indexed by tz-aware UTC timestamps (NaN = missing).

    Returns:
        The means of the complete hours, indexed by UTC hour starts.
    """
    values = series.dropna().astype(float)
    values = values[~values.index.duplicated(keep="last")].sort_index()
    if values.empty:
        return pd.Series(
            dtype=float, index=pd.DatetimeIndex([], tz="UTC"), name=series.name
        )
    stamps = pd.Series(values.index, index=values.index)
    gap_before = stamps.diff()
    gap_after = -stamps.diff(-1)
    hours = values.index.floor("h")
    minutes = pd.Series(values.index.minute, index=values.index)
    grouped = minutes.groupby(hours)
    counts = grouped.count()
    minute_sets = grouped.agg(frozenset)
    lone_ok = (
        (
            (gap_before.isna() | (gap_before >= _HOUR))
            & (gap_after.isna() | (gap_after >= _HOUR))
        )
        .groupby(hours)
        .all()
    )
    complete = pd.Series(False, index=counts.index)
    for n_values, grid in _GRIDS.items():
        on_grid = (counts == n_values) & minute_sets.map(lambda m, g=grid: m == g)
        if n_values == 1:
            on_grid &= lone_ok
        complete |= on_grid
    means = values.groupby(hours).mean()
    out = means[complete[means.index]]
    out.index.name = TIMESTAMP_COL
    return out.rename(series.name)


def complete_hours(frame: pd.DataFrame) -> pd.DataFrame:
    """:func:`complete_hour_means` for every column of a frame.

    Args:
        frame: Values indexed by tz-aware UTC timestamps (any columns,
            including two-level ones).

    Returns:
        A frame indexed by UTC hour starts (``timestamp``) with the same
        columns; NaN where a column's hour is incomplete or absent.
    """
    columns = {column: complete_hour_means(frame[column]) for column in frame.columns}
    columns = {column: values for column, values in columns.items() if len(values)}
    if not columns:
        empty = pd.DataFrame(columns=frame.columns, dtype=float)
        empty.index = pd.DatetimeIndex([], tz="UTC", name=TIMESTAMP_COL)
        return empty
    out = pd.DataFrame(columns).sort_index()
    if isinstance(frame.columns, pd.MultiIndex):
        out.columns = pd.MultiIndex.from_tuples(
            list(out.columns), names=frame.columns.names
        )
    out.index.name = TIMESTAMP_COL
    return out


def hourly_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Complete-hour means of a ``timestamp``-column frame (ingest shape).

    Args:
        frame: ``timestamp`` (tz-aware UTC) + value columns, any resolution.

    Returns:
        ``timestamp`` + the same value columns, one row per hour in which any
        column is complete (NaN where a column's hour is not).
    """
    if frame.empty:
        return frame
    values = frame.set_index(pd.DatetimeIndex(frame[TIMESTAMP_COL])).drop(
        columns=TIMESTAMP_COL
    )
    hourly = complete_hours(values).reindex(columns=values.columns)
    return hourly.reset_index()


# ---------------------------------------------------------------------------
# Generation sources
# ---------------------------------------------------------------------------


def check_sources(sources: Sequence[str]) -> None:
    """Raise for a generation source without a production-type table entry.

    Raises:
        ValueError: If a source is unknown.
    """
    unknown = sorted(set(sources) - set(SOURCE_PSR_TYPES))
    if unknown:
        logger.error("Unknown generation source(s) %s", unknown)
        raise ValueError(
            f"Unknown generation source(s) {unknown} — known sources: "
            f"{sorted(SOURCE_PSR_TYPES)}"
        )


def _type_known(values: pd.Series, end: pd.Timestamp, name: str) -> pd.Series:
    """Per hour: the type's value, 0 where it does not exist, NaN where unknown.

    Before the type's first value it does not exist yet (0) only when it is
    in :data:`ZERO_WHEN_UNPUBLISHED`; any other type is unpublished there
    (NaN). After its last value it is discontinued (0) when that value lies
    more than :data:`DISCONTINUED_AFTER` before ``end``, otherwise those
    hours are not published yet (NaN). Gaps between values stay NaN.
    """
    before_first = 0.0 if name in ZERO_WHEN_UNPUBLISHED else np.nan
    known = values.dropna()
    if known.empty:
        return pd.Series(before_first, index=values.index)
    first, last = known.index.min(), known.index.max()
    out = values.copy()
    out[values.index < first] = before_first
    if end - last > DISCONTINUED_AFTER:
        out[values.index > last] = 0.0
    return out


def map_generation_sources(
    hourly_psr: pd.DataFrame, sources: Sequence[str]
) -> pd.DataFrame:
    """Hourly generation per configured source from complete per-type hours.

    Only the generation flow counts. A source's hour is the sum of its
    production types and is missing (NaN) when any type that exists at that
    time is unknown for the hour. Where a type is not published (absent
    from the frame, or before its first value) it adds 0 only when it is in
    :data:`ZERO_WHEN_UNPUBLISHED` (not built yet, e.g. offshore wind);
    otherwise the source's hour is missing.

    Args:
        hourly_psr: :func:`complete_hours` of a :func:`psr_frame` (two-level
            columns, hourly UTC index).
        sources: Generation source names (keys of :data:`SOURCE_PSR_TYPES`).

    Returns:
        A frame indexed like ``hourly_psr`` with one float ``{source}_mw``
        column per source.

    Raises:
        ValueError: If a source is unknown.
    """
    check_sources(sources)
    out = pd.DataFrame(index=hourly_psr.index)
    if hourly_psr.empty:
        for source in sources:
            out[f"{source}_mw"] = pd.Series(dtype=float)
        return out
    end = hourly_psr.index.max()
    generation = (
        hourly_psr.xs(GENERATION, axis=1, level="flow")
        if GENERATION in hourly_psr.columns.get_level_values("flow")
        else pd.DataFrame(index=hourly_psr.index)
    )
    columns = {}
    for source in sources:
        names = SOURCE_PSR_TYPES[source]
        absent = pd.Series(np.nan, index=hourly_psr.index)
        start = hourly_psr.index.min()
        for name in names:
            first = (
                generation[name].first_valid_index()
                if name in generation.columns
                else None
            )
            if first is None or first - start > pd.Timedelta(days=1):
                logger.warning(
                    "Production type %r of source %r has no value before %s — "
                    "%s from %s",
                    name,
                    source,
                    first if first is not None else "the data end",
                    "counted as 0 (not built yet)"
                    if name in ZERO_WHEN_UNPUBLISHED
                    else "the source is missing",
                    start,
                )
        parts = [
            _type_known(
                generation[name] if name in generation.columns else absent,
                end,
                name,
            )
            for name in names
        ]
        columns[f"{source}_mw"] = pd.concat(parts, axis=1).sum(
            axis=1, min_count=len(parts)
        )
    for column, values in columns.items():
        out[column] = values.astype(float)
    return out


def missing_hours_report(mapped: pd.DataFrame) -> dict[str, int]:
    """Number of NaN hours per mapped source column (for logs/manifests)."""
    return {column: int(np.isnan(mapped[column]).sum()) for column in mapped.columns}
