"""ingestion/entsoe.py — ENTSO-E data acquisition.

Downloads day-ahead prices, actual load, and actual generation per type
for the Polish (PL) bidding zone from the ENTSO-E Transparency Platform
via the entsoe-py client, for the ingest window
(``src/ingestion/window.py``). Prices/load and generation each have a
cache under ``<raw_dir>/entsoe/``; an entry is reused only for the same
bidding zone. Falls back to synthetic data (``src.ingestion.synthetic``)
when no API key is available and ``data.entsoe.allow_synthetic`` is true.
Key sourcing, zone validation and the chunked query live in
``src.ingestion.entsoe_client``.

Generation mix — deployment-leakage note: the actual
generation per type is only published with a real-time lag (~1h). The
raw ``{source}_mw`` columns stored here are therefore **aligned to
their availability** by the featurise stage (the ``availability_lag_hours``
of ``features.external.generation`` → ``{source}_mw_lag{L}h``) before they
can become model features; the
raw current-hour values never reach the feature superset.

The day-ahead load forecast (article 6.1.B) and wind/solar forecast
(14.1.D) are downloaded by :func:`download_load_forecast` and
:func:`download_wind_solar_forecast` for the information store
(``src.store``), which collects them as vintages.

The training-side ENTSO-E load forecast lives in ``src.ingestion.forecasts``
(``features.forecast.load``).
"""

import logging
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from src.common.clock import market_tz
from src.common.columns import TIMESTAMP_COL
from src.common.errors import SyntheticDataRefusedError
from src.config.models import LOAD_COLUMN, EntsoeConfig, ExternalGenerationConfig
from src.ingestion.cache import (
    DEFAULT_REFRESH,
    CsvCache,
    RefreshPolicy,
    clip_to_window,
    log_plan,
)
from src.ingestion.entsoe_client import (
    InvalidBiddingZoneError,
    MissingApiKeyError,
    entsoe_client,
    entsoe_query_bounds,
    query_bounds_for,
    query_in_year_chunks,
    require_api_key,
    resolve_bidding_zone,
)
from src.ingestion.entsoe_frames import (
    check_sources,
    complete_hours,
    map_generation_sources,
    missing_hours_report,
    psr_frame,
)
from src.ingestion.manifest import SOURCE_ENTSOE, SOURCE_SYNTHETIC
from src.ingestion.synthetic import (
    generate_synthetic_data,
    generate_synthetic_generation,
)
from src.ingestion.window import IngestWindow

# Stable module name (not `__name__` — under `python -m` it is `"__main__"`
# and would bypass the configured src logger).
MODULE_LOGGER_NAME = "src.ingestion.entsoe"
logger = logging.getLogger(MODULE_LOGGER_NAME)


#: Format of the price/load cache: v2 = prices and load queried in monthly chunks
#: (year-long requests lose the 31 December 00:00 hour, which was then
#: imputed). Older entries are downloaded again, never extended.
PRICES_CACHE_FORMAT = 2

#: Format of the generation cache: v3 = hourly complete-hour means of the
#: exact production-type table (``entsoe_frames``), NaN where an existing
#: type is not published yet. Older entries are downloaded again, never
#: extended.
GENERATION_CACHE_FORMAT = 3

_GENERATION_CACHE_DIR_NAME = "entsoe/generation"
_GENERATION_KEY = "generation"

_PRICES_CACHE_DIR_NAME = "entsoe/prices"
_PRICES_KEY = "prices"
PRICE_COLUMN = "price_eur_mwh"


def _normalize_load_series(
    load: pd.Series | pd.DataFrame,
) -> pd.Series:
    """Normalize the entsoe-py ``query_load`` return value to a Series.

    Explicit boundary adapter: entsoe-py returns either a Series (older
    versions) or a single-column DataFrame with an ``"Actual Load"``
    header (newer versions). This function converts either shape to a
    Series so downstream code has one documented input contract.

    Args:
        load: Raw ``query_load`` result — a Series of load values or a
            DataFrame whose first column holds them.

    Returns:
        The load values as a ``pd.Series`` (unnamed; the caller renames
        it to ``load_mw``).
    """
    if isinstance(load, pd.DataFrame):
        return load.iloc[:, 0]
    return load


def download_entsoe_data(
    entsoe: EntsoeConfig,
    *,
    include_load: bool = True,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Download day-ahead prices and actual load from ENTSO-E (year-chunked).

    Uses the entsoe-py client to fetch data for the configured bidding zone
    (default: PL / Poland). Reads the API key from the single configured
    source: ``ENTSOE_API_KEY`` for local runs, ``ENTSOE_API_TOKEN_FILE``
    (Docker secret file) inside containers.

    Args:
        entsoe: ``EntsoeConfig`` with ``bidding_zone`` and the window dates.
        include_load: Also download actual load as ``load_mw`` (ingest
            passes ``features.external.load.enabled``).
        start: Range start (defaults to the ingest window start).
        end: Range end, inclusive (defaults to the ingest window end).

    Returns:
        A DataFrame with ``timestamp`` (tz-aware UTC) and ``price_eur_mwh``
        (float) columns, plus ``load_mw`` (float) when ``include_load``
        is true. Since the SDAC move to a 15-minute MTU the rows can be
        quarter-hourly; ingest averages them to hourly.

    Raises:
        InvalidBiddingZoneError: If ``bidding_zone`` is not a known
            ENTSO-E Area code. Raised before any client creation or
            network I/O so a config typo fails fast even when no API
            key is set; callers must not fall back to synthetic data.
        MissingApiKeyError: If no key is configured (callers may fall back
            to synthetic data only for this cause, gated by
            ``data.entsoe.allow_synthetic``). Query failures raise plain
            ``ValueError`` and must propagate.
    """
    bidding_zone = resolve_bidding_zone(entsoe.bidding_zone)
    client = entsoe_client(require_api_key())
    area_tz = market_tz(bidding_zone)
    start, end = query_bounds_for(entsoe, start, end, area_tz)

    logger.info(
        "Downloading ENTSO-E data for bidding zone '%s' from %s to %s",
        bidding_zone,
        start,
        end,
    )
    prices = query_in_year_chunks(
        lambda a, b: client.query_day_ahead_prices(bidding_zone, start=a, end=b),
        start,
        end,
        area_tz,
        "day-ahead price",
        bidding_zone,
        months_per_chunk=1,
    )
    df = pd.DataFrame(
        {TIMESTAMP_COL: prices.index, PRICE_COLUMN: prices.iloc[:, 0].to_numpy()}
    )

    if include_load:
        logger.debug("Downloading ENTSO-E actual load for zone %s", bidding_zone)
        load = query_in_year_chunks(
            lambda a, b: client.query_load(bidding_zone, start=a, end=b),
            start,
            end,
            area_tz,
            "load",
            bidding_zone,
            months_per_chunk=1,
        )
        load_df = pd.DataFrame(
            {
                TIMESTAMP_COL: load.index,
                LOAD_COLUMN: _normalize_load_series(load).to_numpy(),
            }
        )
        # Outer join so wider load coverage doesn't silently drop hours;
        # any resulting NaN rows are handled by the gap-filling stage.
        df = df.merge(load_df, on=TIMESTAMP_COL, how="outer")
        logger.info("Downloaded %d load records", len(load_df))
    else:
        logger.debug("Skipping ENTSO-E load download (load disabled)")

    df = df.sort_values(TIMESTAMP_COL).reset_index(drop=True)
    logger.info("Downloaded %d price records", len(prices))
    return df


def _prices_cache(raw_dir: str | Path) -> CsvCache:
    """The price/load cache (one ``prices`` key) under ``raw_dir``."""
    return CsvCache(
        Path(raw_dir) / _PRICES_CACHE_DIR_NAME,
        "columns",
        format_version=PRICES_CACHE_FORMAT,
    )


def ingest_prices(
    entsoe: EntsoeConfig,
    raw_dir: str | Path,
    window: IngestWindow,
    *,
    include_load: bool,
    refresh: RefreshPolicy = DEFAULT_REFRESH,
) -> tuple[pd.DataFrame, str]:
    """Download-or-cache-hit prices and load (called by ingest main()).

    Reuses the cache when its entry is for the same bidding zone and covers
    the window and every requested column (returning only those columns,
    clipped to the window). A cache hit needs no API key. Otherwise
    downloads what the cache lacks from ENTSO-E (``CsvCache.refresh_plan``)
    and persists CSV + manifest.

    Args:
        entsoe: ``EntsoeConfig`` with bidding zone and ``allow_synthetic``.
        raw_dir: Project raw-data directory (cache lives under
            ``<raw_dir>/entsoe/prices/``).
        window: The ingest window.
        include_load: Also acquire ``load_mw``
            (``features.external.load.enabled``).
        refresh: Refresh overlap and the full-refresh switch.

    Returns:
        ``(df, source)``: ``timestamp`` + ``price_eur_mwh`` (+ ``load_mw``)
        and the source actually used (``"entsoe"`` or ``"synthetic"``).

    Raises:
        InvalidBiddingZoneError: If ``bidding_zone`` is not a known ENTSO-E
            Area code (config error; never falls back).
        SyntheticDataRefusedError: If no API key is configured and synthetic data is not
            allowed, or a synthetic cache exists while it is not allowed.
        ValueError: If a query fails (never falls back to synthetic data).
    """
    zone = resolve_bidding_zone(entsoe.bidding_zone)
    columns = [PRICE_COLUMN, *([LOAD_COLUMN] if include_load else [])]
    cache = _prices_cache(raw_dir)
    entry = cache.entry(_PRICES_KEY)
    plan = cache.refresh_plan(
        entry,
        window.start,
        window.end,
        columns,
        source=SOURCE_ENTSOE,
        require={"bidding_zone": zone},
        refresh=refresh,
    )
    if entry is not None and plan.is_hit:
        if entry.get("source") == SOURCE_SYNTHETIC and not entsoe.allow_synthetic:
            raise SyntheticDataRefusedError(
                "Price cache is SYNTHETIC — refusing to build training data "
                "from it. Re-run `python -m src ingest` with an API key, or "
                "set data.entsoe.allow_synthetic: true explicitly."
            )
        logger.info(
            "Price cache hit (source=%s, range=%s)",
            entry["source"],
            entry["date_range"],
        )
        df = cache.read(_PRICES_KEY, window.start, window.end)
        return df[[TIMESTAMP_COL, *columns]], entry["source"]

    log_plan("prices", plan, entry)
    cached_window = plan.window
    try:
        df = cache.assemble(
            _PRICES_KEY,
            plan,
            lambda a, b: download_entsoe_data(
                entsoe, include_load=include_load, start=a, end=b
            ),
        )
        source = SOURCE_ENTSOE
    except InvalidBiddingZoneError:
        raise
    except MissingApiKeyError as exc:
        # No key configured: an all-synthetic run may substitute synthetic
        # data when explicitly opted in. Query/network failures (plain
        # ValueError) propagate — they must never fabricate training data.
        if not entsoe.allow_synthetic:
            raise SyntheticDataRefusedError(
                "ENTSO-E download unavailable (missing ENTSOE_API_KEY locally "
                "or ENTSOE_API_TOKEN_FILE in Docker). "
                "Provide the key for real data, or set "
                "data.entsoe.allow_synthetic: true explicitly for offline "
                "dev/CI runs — never for production training: fabricated "
                "data must not reach a model silently."
            ) from exc
        logger.warning("ENTSO-E download unavailable: %s", exc)
        logger.warning("SYNTHETIC price/load data — not valid for real training runs")
        df = generate_synthetic_data(
            n_hours=window.hours, include_load=include_load, start=window.start
        )
        source = SOURCE_SYNTHETIC
        cached_window = (window.start, window.end)

    if df.empty:
        # Nothing to cache; ingest main() fails with an actionable message.
        return df, source
    cache.write(
        _PRICES_KEY,
        df,
        source,
        columns,
        extra={
            "bidding_zone": zone,
            "non_null_rows": {col: int(df[col].notna().sum()) for col in columns},
        },
        window=cached_window,
    )
    df = clip_to_window(df, window.start, window.end)
    return df[[TIMESTAMP_COL, *columns]], source


# ---------------------------------------------------------------------------
# Generation mix
# ---------------------------------------------------------------------------


def download_generation_psr(
    entsoe: EntsoeConfig,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Download actual generation per production type at its native resolution.

    Queries ``query_generation`` for the bidding zone in calendar-year chunks
    (seven years in one call time out). Every chunk is brought to the
    canonical ``(psr_type, flow)`` columns (``entsoe_frames.psr_frame``)
    **before** the chunks are joined, so years answered in different shapes
    (with and without consumption columns) join correctly.

    Args:
        entsoe: ``EntsoeConfig`` with ``bidding_zone`` and the window dates.
        start: Range start (defaults to the ingest window start).
        end: Range end, inclusive (defaults to the ingest window end).

    Returns:
        The ``(psr_type, flow)`` frame indexed by tz-aware UTC timestamps
        (hourly or quarter-hourly, as published), unmapped
        (``entsoe_frames.map_generation_sources`` maps it).

    Raises:
        InvalidBiddingZoneError: If ``bidding_zone`` is not a known ENTSO-E
            Area code (raised before any network I/O).
        MissingApiKeyError: If no key is configured.
        ValueError: If a query fails.
    """
    bidding_zone = resolve_bidding_zone(entsoe.bidding_zone)
    api_key = require_api_key()
    # Query bounds in the area tz (see download_entsoe_data): entsoe-py
    # truncates in area tz internally; chunks come back normalized to UTC.
    area_tz = market_tz(bidding_zone)
    start, end = query_bounds_for(entsoe, start, end, area_tz)
    client = entsoe_client(api_key)
    logger.info(
        "Downloading ENTSO-E generation mix for '%s' from %s to %s (year-chunked)",
        bidding_zone,
        start,
        end,
    )
    return query_in_year_chunks(
        lambda a, b: psr_frame(client.query_generation(bidding_zone, start=a, end=b)),
        start,
        end,
        area_tz,
        "generation",
        bidding_zone,
    )


def download_load_forecast(
    entsoe: EntsoeConfig, start: pd.Timestamp, end: pd.Timestamp
) -> pd.DataFrame:
    """Download the day-ahead total load forecast (6.1.B) at its native resolution.

    The platform returns only the latest version of a forecast; the caller's
    fetch time is its vintage.

    Args:
        entsoe: ``EntsoeConfig`` with ``bidding_zone``.
        start: Range start (tz-aware).
        end: Range end, inclusive (tz-aware).

    Returns:
        A frame indexed by tz-aware UTC timestamps with one ``load_mw``
        column (hourly or quarter-hourly, as published).

    Raises:
        InvalidBiddingZoneError: If ``bidding_zone`` is not a known ENTSO-E
            Area code (raised before any network I/O).
        MissingApiKeyError: If no key is configured.
        ValueError: If the query fails or returns no data.
    """
    bidding_zone = resolve_bidding_zone(entsoe.bidding_zone)
    api_key = require_api_key()
    area_tz = market_tz(bidding_zone)
    start, end = entsoe_query_bounds(start, end, area_tz)
    client = entsoe_client(api_key)
    logger.info(
        "Downloading ENTSO-E day-ahead load forecast for '%s' from %s to %s",
        bidding_zone,
        start,
        end,
    )
    forecast = query_in_year_chunks(
        lambda a, b: client.query_load_forecast(bidding_zone, start=a, end=b),
        start,
        end,
        area_tz,
        "load forecast",
        bidding_zone,
    )
    return pd.DataFrame(
        {LOAD_COLUMN: _normalize_load_series(forecast).to_numpy(dtype=float)},
        index=forecast.index,
    )


def download_wind_solar_forecast(
    entsoe: EntsoeConfig, start: pd.Timestamp, end: pd.Timestamp
) -> pd.DataFrame:
    """Download the day-ahead wind and solar forecast (14.1.D) per production type.

    The platform returns only the latest version of a forecast; the caller's
    fetch time is its vintage.

    Args:
        entsoe: ``EntsoeConfig`` with ``bidding_zone``.
        start: Range start (tz-aware).
        end: Range end, inclusive (tz-aware).

    Returns:
        The ``(psr_type, flow)`` frame (``Solar``, ``Wind Onshore``, …;
        ``entsoe_frames.psr_frame``) indexed by tz-aware UTC timestamps,
        unmapped (``entsoe_frames.map_generation_sources`` maps it).

    Raises:
        InvalidBiddingZoneError: If ``bidding_zone`` is not a known ENTSO-E
            Area code (raised before any network I/O).
        MissingApiKeyError: If no key is configured.
        ValueError: If the query fails or returns no data.
    """
    bidding_zone = resolve_bidding_zone(entsoe.bidding_zone)
    api_key = require_api_key()
    area_tz = market_tz(bidding_zone)
    start, end = entsoe_query_bounds(start, end, area_tz)
    client = entsoe_client(api_key)
    logger.info(
        "Downloading ENTSO-E day-ahead wind/solar forecast for '%s' from %s to %s",
        bidding_zone,
        start,
        end,
    )
    return query_in_year_chunks(
        lambda a, b: psr_frame(
            client.query_wind_and_solar_forecast(bidding_zone, start=a, end=b)
        ),
        start,
        end,
        area_tz,
        "wind/solar forecast",
        bidding_zone,
    )


def download_generation_mix(
    entsoe: EntsoeConfig,
    sources: Sequence[str],
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Download hourly generation per source from ENTSO-E (year-chunked).

    The per-type answer (:func:`download_generation_psr`) is averaged into
    complete hours per production type and summed per source with the exact
    type table (``entsoe_frames``): the same steps the information store
    takes, so training and serving read one definition.

    Args:
        entsoe: ``EntsoeConfig`` with ``bidding_zone`` and the window dates.
        sources: Generation source names (keys of ``SOURCE_PSR_TYPES``).
        start: Range start (defaults to the ingest window start).
        end: Range end, inclusive (defaults to the ingest window end).

    Returns:
        A DataFrame with ``timestamp`` (tz-aware UTC hour starts) and one
        float ``{source}_mw`` column per requested source; NaN where a
        source's hour is incomplete.

    Raises:
        InvalidBiddingZoneError: If ``bidding_zone`` is not a known
            ENTSO-E Area code. Raised before any client creation or
            network I/O; callers must not fall back to synthetic data.
        MissingApiKeyError: If no key is configured (callers may fall back
            to synthetic data only for this cause, gated by
            ``data.entsoe.allow_synthetic``). Query failures raise plain
            ``ValueError`` and must propagate.
    """
    check_sources(sources)
    psr = download_generation_psr(entsoe, start, end)
    mapped = map_generation_sources(complete_hours(psr), sources)
    mapped.index.name = TIMESTAMP_COL
    mapped = mapped.reset_index()
    logger.info(
        "Downloaded %d hourly generation records (incomplete hours per source: %s)",
        len(mapped),
        missing_hours_report(mapped.drop(columns=TIMESTAMP_COL)),
    )
    return mapped


def _generation_cache(raw_dir: str | Path) -> CsvCache:
    """The generation cache (one ``generation`` key) under ``raw_dir``."""
    return CsvCache(
        Path(raw_dir) / _GENERATION_CACHE_DIR_NAME,
        "generation_sources",
        format_version=GENERATION_CACHE_FORMAT,
    )


def ingest_generation_mix(
    generation: ExternalGenerationConfig,
    entsoe: EntsoeConfig,
    raw_dir: str | Path,
    start: pd.Timestamp,
    end: pd.Timestamp,
    refresh: RefreshPolicy = DEFAULT_REFRESH,
) -> tuple[pd.DataFrame, str]:
    """Download-or-cache-hit the generation mix (called by ingest main()).

    Reuses the cache (``ingestion.cache.CsvCache``) when its manifest entry
    is for the same bidding zone and covers the requested range and
    sources — returning only the configured
    source columns, clipped to ``[start, end]``; otherwise downloads what
    the cache lacks (``CsvCache.refresh_plan``),
    year-chunked from ENTSO-E, and persists CSV + manifest. A failed
    download raises (no silent
    synthetic fallback — the caller decides the fallback policy based
    on the run's overall source consistency).

    Args:
        generation: ``ExternalGenerationConfig`` with the configured sources.
        entsoe: ``EntsoeConfig`` with bidding zone and start date.
        raw_dir: Project raw-data directory (cache lives under
            ``<raw_dir>/entsoe/generation/``).
        start: Range start (inclusive).
        end: Range end (inclusive).
        refresh: Refresh overlap and the full-refresh switch.

    Returns:
        A ``(df, source)`` tuple: the generation DataFrame (tz-aware
        UTC ``timestamp`` + ``{source}_mw`` columns) and the manifest
        ``source`` value actually used (``"entsoe"`` or ``"synthetic"``).

    Raises:
        InvalidBiddingZoneError: If ``bidding_zone`` is not a known
            ENTSO-E Area code. Never falls back to synthetic data —
            a bad zone is a config error, not a missing credential.
        MissingApiKeyError: If no key is configured (caller falls back to
            synthetic generation for all-synthetic runs, gated by
            ``data.entsoe.allow_synthetic``). Query failures raise
            ``EntsoeRequestError`` and must propagate.
        SyntheticDataRefusedError: If no key is configured while synthetic
            data is not allowed, or a synthetic cache entry exists while
            ``data.entsoe.allow_synthetic`` is false.
    """
    zone = resolve_bidding_zone(entsoe.bidding_zone)

    cache = _generation_cache(raw_dir)
    entry = cache.entry(_GENERATION_KEY)
    plan = cache.refresh_plan(
        entry,
        start,
        end,
        generation.sources,
        source=SOURCE_ENTSOE,
        require={"bidding_zone": zone},
        refresh=refresh,
    )
    wanted = [f"{source}_mw" for source in generation.sources]
    if entry is not None and plan.is_hit:
        if entry.get("source") == SOURCE_SYNTHETIC and not entsoe.allow_synthetic:
            logger.error(
                "Generation cache is SYNTHETIC but data.entsoe.allow_synthetic is false"
            )
            raise SyntheticDataRefusedError(
                "Generation cache is SYNTHETIC — refusing to build "
                "training/evaluation features from it. Re-run "
                "`python -m src ingest` with network access, or set "
                "data.entsoe.allow_synthetic: true explicitly."
            )
        logger.info(
            "Generation cache hit (source=%s, range=%s)",
            entry["source"],
            entry["date_range"],
        )
        df = cache.read(_GENERATION_KEY, start, end)
        # The cache may be wider than the current config (e.g. it was
        # written before a source like 'nuclear' was dropped): return only
        # the configured source columns, or an all-NaN stale column would
        # re-enter the frame and drop_long_gaps would delete every row.
        missing = [col for col in wanted if col not in df.columns]
        if missing:
            logger.warning(
                "Generation cache is missing column(s) %s — ignoring cache "
                "and re-downloading",
                missing,
            )
            plan = cache.refresh_plan(
                None, start, end, generation.sources, source=SOURCE_ENTSOE
            )
        else:
            return df[[TIMESTAMP_COL, *wanted]], entry["source"]

    log_plan("generation", plan, entry)
    cached_window = plan.window
    try:
        df = cache.assemble(
            _GENERATION_KEY,
            plan,
            lambda a, b: download_generation_mix(
                entsoe, generation.sources, start=a, end=b
            ),
        )
        source = SOURCE_ENTSOE
    except InvalidBiddingZoneError:
        raise
    except MissingApiKeyError as exc:
        # No key configured: an all-synthetic run may substitute synthetic
        # generation (the source-consistency gate in main() verifies the
        # run stays uniformly synthetic). Query/network failures (plain
        # ValueError) propagate — they must never fabricate training data.
        if not entsoe.allow_synthetic:
            logger.error("ENTSO-E generation download unavailable: %s", exc)
            raise SyntheticDataRefusedError(
                "ENTSO-E generation download unavailable and "
                "data.entsoe.allow_synthetic is false — provide "
                "ENTSOE_API_KEY (local) or ENTSOE_API_TOKEN_FILE (Docker) "
                "for real data, or set "
                "data.entsoe.allow_synthetic: true explicitly for offline "
                "dev/CI runs (never for production training)."
            ) from exc
        logger.warning(
            "ENTSO-E generation download unavailable (no API key) — "
            "generating SYNTHETIC generation columns (NOT valid for real "
            "training runs)"
        )
        df = generate_synthetic_generation(
            pd.date_range(start=start, end=end, freq="h", tz="UTC"),
            generation.sources,
        ).reset_index(names=TIMESTAMP_COL)
        source = SOURCE_SYNTHETIC
        cached_window = (start, end)

    cache.write(
        _GENERATION_KEY,
        df,
        source,
        generation.sources,
        # Per-source non-null row counts make per-source coverage visible
        # (ENTSO-E per-type data has gaps and missing PSR types).
        extra={
            "bidding_zone": zone,
            "non_null_rows": {
                col: int(df[col].notna().sum())
                for col in df.columns
                if col != TIMESTAMP_COL
            },
        },
        window=cached_window,
    )
    return clip_to_window(df, start, end)[[TIMESTAMP_COL, *wanted]], source
