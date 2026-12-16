"""ingestion/cross_border.py — ENTSO-E cross-border physical flows (EXP-006).

For every configured neighbour ``Z`` of the bidding zone, the physical flow
is queried in both directions and stored as the **net import**::

    flow_{z}_mw = flow(Z -> PL) - flow(PL -> Z)     (positive = import)

so the columns are signed by design (validation exempts them from the
non-negativity check that applies to load and generation).

Deployment-leakage note: physical flows are published with a real-time lag,
so the raw ``flow_{z}_mw`` columns stored here never become features
directly — featurise replaces them with ``flow_{z}_mw_lag{L}h`` using
``features.external.cross_border.availability_lag_hours`` (family
``external.cross_border``). No dedicated feature block is needed. A deployed
model could instead use the *scheduled commercial exchanges*, known a day
ahead; they would be a separate family (``external.cross_border_scheduled``)
so the two can be compared without one leaking into the other's experiments.

TODO: download scheduled commercial exchanges as a deployable alternative.

The cache lives under ``<raw_dir>/entsoe/cross_border/`` (one ``flows`` key,
manifest records the neighbours and per-zone non-null row counts, see
``ingestion.cache.CsvCache``).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.columns import TIMESTAMP_COL
from src.common.errors import SyntheticDataRefusedError
from src.config.models import EntsoeConfig, ExternalCrossBorderConfig, flow_column
from src.ingestion.cache import (
    DEFAULT_REFRESH,
    CsvCache,
    RefreshPolicy,
    clip_to_window,
    log_plan,
)
from src.ingestion.entsoe import (
    REQUEST_TIMEOUT_SECONDS,
    EntsoeClient,
    InvalidBiddingZoneError,
    MissingApiKeyError,
    _resolve_area_tz,
    _resolve_bidding_zone,
    query_bounds_for,
    query_in_year_chunks,
    require_api_key,
)
from src.ingestion.entsoe_frames import complete_hour_means
from src.ingestion.manifest import SOURCE_ENTSOE, SOURCE_SYNTHETIC

MODULE_LOGGER_NAME = "src.ingestion.cross_border"
logger = logging.getLogger(MODULE_LOGGER_NAME)

_CACHE_DIR_NAME = "entsoe/cross_border"
_CACHE_KEY = "flows"


def _hourly_series(frame: pd.DataFrame, name: str) -> pd.Series:
    """One-column UTC-indexed frame → Series of complete-hour means.

    Physical flows are published per quarter hour since 2024 and hourly
    before; an hour counts only when complete
    (``entsoe_frames.complete_hour_means``, the rule the store uses too).
    """
    if frame.empty:
        series = pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))
    else:
        series = frame.iloc[:, 0].astype(float)
    hourly = complete_hour_means(series)
    hourly.index.name = TIMESTAMP_COL
    return hourly.rename(name)


def _flow_query(
    client: EntsoeClient, origin: str, target: str
) -> Callable[[pd.Timestamp, pd.Timestamp], pd.Series]:
    """A ``(start, end)`` query for the physical flow ``origin -> target``."""

    def query(start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
        flows: pd.Series = client.query_crossborder_flows(
            origin, target, start=start, end=end
        )
        return flows

    return query


def download_flow_direction(
    entsoe: EntsoeConfig,
    origin: str,
    target: str,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Download one direction of a physical flow at its native resolution.

    Unlike :func:`download_cross_border_flows`, nothing is averaged or
    netted: the information store decides when an hour is complete.

    Args:
        entsoe: ``EntsoeConfig`` (bidding zone = the query bounds' timezone).
        origin: Exporting area code.
        target: Importing area code.
        start: Range start (defaults to the ingest window start).
        end: Range end, inclusive (defaults to the ingest window end).

    Returns:
        A one-column frame indexed by tz-aware UTC timestamps (empty when
        ENTSO-E has no data in the range).

    Raises:
        InvalidBiddingZoneError: If an area code is unknown.
        MissingApiKeyError: If no key is configured.
        ValueError: If a query fails.
    """
    bidding_zone = _resolve_bidding_zone(entsoe.bidding_zone)
    origin = _resolve_bidding_zone(origin)
    target = _resolve_bidding_zone(target)
    client = EntsoeClient(api_key=require_api_key(), timeout=REQUEST_TIMEOUT_SECONDS)
    area_tz = _resolve_area_tz(bidding_zone)
    start, end = query_bounds_for(entsoe, start, end, area_tz)
    return query_in_year_chunks(
        _flow_query(client, origin, target),
        start,
        end,
        area_tz,
        "cross-border flow",
        f"{origin}->{target}",
        skip_empty_chunks=True,
    )


def download_cross_border_flows(
    entsoe: EntsoeConfig,
    neighbours: Sequence[str],
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Download net physical import per neighbour from ENTSO-E (year-chunked).

    Args:
        entsoe: ``EntsoeConfig`` with ``bidding_zone`` and the window dates.
        neighbours: ENTSO-E area codes of the neighbouring zones.
        start: Range start (defaults to the ingest window start).
        end: Range end, inclusive (defaults to the ingest window end).

    Returns:
        A DataFrame with ``timestamp`` (tz-aware UTC, hourly) and one float
        ``flow_{zone}_mw`` column per neighbour (net import, signed). Hours
        missing in either direction are NaN; the ingest gap policy handles
        them.

    Raises:
        InvalidBiddingZoneError: If the bidding zone or a neighbour is not
            a known ENTSO-E area code (config error; never falls back).
        MissingApiKeyError: If no key is configured.
        ValueError: If a query fails, or a neighbour has no flow data at all
            in the window — such a column would be all-NaN and
            ``drop_long_gaps`` would delete every row at ingest.
    """
    bidding_zone = _resolve_bidding_zone(entsoe.bidding_zone)
    for zone in neighbours:
        _resolve_bidding_zone(zone)
    client = EntsoeClient(api_key=require_api_key(), timeout=REQUEST_TIMEOUT_SECONDS)
    area_tz = _resolve_area_tz(bidding_zone)
    start, end = query_bounds_for(entsoe, start, end, area_tz)
    logger.info(
        "Downloading ENTSO-E cross-border flows %s <-> %s from %s to %s",
        bidding_zone,
        list(neighbours),
        start,
        end,
    )

    columns: dict[str, pd.Series] = {}
    for zone in neighbours:
        directions = {}
        for origin, target in ((zone, bidding_zone), (bidding_zone, zone)):
            # TODO: Stage 5 - retry per month: entsoe-py splits each yearly
            # chunk into monthly requests, so a transient error repeats the
            # whole year (matters for full refreshes only).
            frame = query_in_year_chunks(
                _flow_query(client, origin, target),
                start,
                end,
                area_tz,
                "cross-border flow",
                f"{origin}->{target}",
                skip_empty_chunks=True,
            )
            directions[origin] = _hourly_series(frame, f"{origin}->{target}")
        imports, exports = directions[zone], directions[bidding_zone]
        if imports.empty and exports.empty:
            raise ValueError(
                f"ENTSO-E returned no cross-border flow data between {zone} and "
                f"{bidding_zone} for {start} .. {end} — remove {zone!r} from "
                "features.external.cross_border.neighbours."
            )
        net = imports.sub(exports)  # aligned on hour; one-sided hours -> NaN
        columns[flow_column(zone)] = net
        logger.info(
            "Cross-border %s: %d hourly net-import values (%d missing)",
            zone,
            int(net.notna().sum()),
            int(net.isna().sum()),
        )

    out = pd.DataFrame(columns).sort_index()
    out.index.name = TIMESTAMP_COL
    return out.reset_index()


def generate_synthetic_flows(
    timestamps: pd.Series | pd.DatetimeIndex,
    neighbours: Sequence[str],
    seed: int = 42,
) -> pd.DataFrame:
    """Signed synthetic net-import columns (offline runs and tests only).

    Each neighbour gets a daily cycle around its own mean (some import on
    average, some export) plus noise, so values cross zero like real flows.

    Args:
        timestamps: Hourly tz-aware UTC timestamps.
        neighbours: ENTSO-E area codes of the neighbouring zones.
        seed: Random seed for reproducibility.

    Returns:
        A DataFrame indexed by ``timestamps`` with one float
        ``flow_{zone}_mw`` column per neighbour.
    """
    rng = np.random.default_rng(seed)
    index = pd.DatetimeIndex(timestamps)
    steps = np.arange(len(index), dtype=float)
    data = {}
    for position, zone in enumerate(neighbours):
        mean = 400.0 * np.cos(position * 1.3)  # signed, differs per zone
        data[flow_column(zone)] = (
            mean
            + 500.0 * np.sin(2 * np.pi * steps / 24.0 + position)
            + rng.normal(0.0, 100.0, size=len(index))
        )
    return pd.DataFrame(data, index=index)


def _cross_border_cache(raw_dir: str | Path) -> CsvCache:
    """The cross-border cache (one ``flows`` key) under ``raw_dir``."""
    return CsvCache(Path(raw_dir) / _CACHE_DIR_NAME, "neighbours")


def ingest_cross_border_flows(
    cross_border: ExternalCrossBorderConfig,
    entsoe: EntsoeConfig,
    raw_dir: str | Path,
    start: pd.Timestamp,
    end: pd.Timestamp,
    refresh: RefreshPolicy = DEFAULT_REFRESH,
) -> tuple[pd.DataFrame, str]:
    """Download-or-cache-hit the cross-border flows (called by ingest main()).

    Reuses the cache when its manifest entry is for the same bidding zone and
    covers the window and every configured neighbour (returning only those
    columns, clipped to ``[start, end]``); otherwise downloads what the cache
    lacks (``CsvCache.refresh_plan``) and persists CSV + manifest.

    Args:
        cross_border: ``features.external.cross_border`` (neighbours).
        entsoe: ``EntsoeConfig`` with bidding zone, start date and
            ``allow_synthetic``.
        raw_dir: Project raw-data directory.
        start: Range start (inclusive).
        end: Range end (inclusive).
        refresh: Refresh overlap and the full-refresh switch.

    Returns:
        ``(df, source)``: the flows (``timestamp`` + ``flow_{zone}_mw``) and
        the source actually used (``"entsoe"`` or ``"synthetic"``).

    Raises:
        InvalidBiddingZoneError: On a bad bidding zone or neighbour code.
        SyntheticDataRefusedError: If no API key is configured and synthetic data is not
            allowed, or a synthetic cache exists while it is not allowed.
        ValueError: If a query fails or a neighbour has no data.
    """
    bidding_zone = _resolve_bidding_zone(entsoe.bidding_zone)
    neighbours = list(cross_border.neighbours)
    wanted = [flow_column(zone) for zone in neighbours]
    cache = _cross_border_cache(raw_dir)
    entry = cache.entry(_CACHE_KEY)
    plan = cache.refresh_plan(
        entry,
        start,
        end,
        neighbours,
        source=SOURCE_ENTSOE,
        require={"bidding_zone": bidding_zone},
        refresh=refresh,
    )
    if entry is not None and plan.is_hit:
        if entry.get("source") == SOURCE_SYNTHETIC and not entsoe.allow_synthetic:
            raise SyntheticDataRefusedError(
                "Cross-border flow cache is SYNTHETIC — refusing to build "
                "training/evaluation features from it. Re-run "
                "`python -m src ingest` with network access, or set "
                "data.entsoe.allow_synthetic: true explicitly."
            )
        logger.info(
            "Cross-border flow cache hit (source=%s, range=%s)",
            entry["source"],
            entry["date_range"],
        )
        df = cache.read(_CACHE_KEY, start, end)
        return df[[TIMESTAMP_COL, *wanted]], entry["source"]

    log_plan("cross-border flows", plan, entry)
    cached_window = plan.window
    try:
        df = cache.assemble(
            _CACHE_KEY,
            plan,
            lambda a, b: download_cross_border_flows(
                entsoe, neighbours, start=a, end=b
            ),
        )
        source = SOURCE_ENTSOE
    except InvalidBiddingZoneError:
        raise
    except MissingApiKeyError as exc:
        if not entsoe.allow_synthetic:
            raise SyntheticDataRefusedError(
                "ENTSO-E cross-border flow download unavailable and "
                "data.entsoe.allow_synthetic is false — provide "
                "ENTSOE_API_KEY (local) or ENTSOE_API_TOKEN_FILE (Docker) "
                "for real data, or set data.entsoe.allow_synthetic: true "
                "explicitly for offline dev/CI runs."
            ) from exc
        logger.warning(
            "ENTSO-E cross-border flow download unavailable (no API key) — "
            "generating SYNTHETIC flows (NOT valid for real training runs)"
        )
        df = generate_synthetic_flows(
            pd.date_range(start=start, end=end, freq="h", tz="UTC"), neighbours
        ).reset_index(names=TIMESTAMP_COL)
        source = SOURCE_SYNTHETIC
        cached_window = (start, end)

    cache.write(
        _CACHE_KEY,
        df,
        source,
        neighbours,
        extra={
            "bidding_zone": bidding_zone,
            "non_null_rows": {col: int(df[col].notna().sum()) for col in wanted},
        },
        window=cached_window,
    )
    return clip_to_window(df, start, end)[[TIMESTAMP_COL, *wanted]], source
