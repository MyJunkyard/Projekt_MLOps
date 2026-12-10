"""ingestion/main.py — Ingest orchestration.

Orchestrates: download → validate → fill → drop → save → manifest.
The only place in the ingestion package that knows the run order.

Every source (prices and load, generation, cross-border flows, weather) is
acquired for one window, resolved once from ``data.entsoe.start_date`` /
``end_date`` (``src/ingestion/window.py``), and every frame is clipped to it.
"""

import logging
from pathlib import Path

from src.common.logsetup import setup_logging
from src.config import load_config
from src.ingestion.cache import RefreshPolicy, clip_to_window
from src.ingestion.cross_border import ingest_cross_border_flows
from src.ingestion.entsoe import ingest_generation_mix, ingest_prices
from src.ingestion.entsoe_frames import hourly_frame
from src.ingestion.forecasts.cache import ingest_forecast_inputs
from src.ingestion.manifest import (
    ensure_consistent_sources,
    save_raw_data,
    write_manifest,
)
from src.ingestion.validation import (
    RAW_FREQ,
    fill_gaps,
    unpublished_mask,
    validate_entsoe_data,
)
from src.ingestion.weather import ingest_weather
from src.ingestion.window import ingest_window

# Stable module name (not `__name__` — under `python -m` it is `"__main__"`
# and would bypass the configured src logger).
MODULE_LOGGER_NAME = "src.ingestion.main"
logger = logging.getLogger(MODULE_LOGGER_NAME)


def _refresh_policy(
    overlap_days: int, pinned: bool, full_refresh: bool
) -> RefreshPolicy:
    """The run's cache refresh policy, logged.

    Args:
        overlap_days: ``data.entsoe.refresh_overlap_days``.
        pinned: Whether the window end comes from ``end_date``.
        full_refresh: Ignore the caches and download everything.

    Returns:
        The policy every ingest function receives.
    """
    if full_refresh:
        logger.info("Full refresh: the raw caches are downloaded anew")
    elif not pinned:
        logger.info(
            "The window ends at the current hour, so it moves on every run: "
            "the caches are extended (last %d day(s) downloaded again) — pin "
            "data.entsoe.end_date for reproducible data.",
            overlap_days,
        )
    return RefreshPolicy.from_days(overlap_days, full=full_refresh)


def main(full_refresh: bool = False) -> None:
    """Orchestrate: download → validate → fill → drop → save → manifest.

    Args:
        full_refresh: Ignore the raw caches and download the whole window
            (default: download only what the caches lack, plus the refresh
            overlap).
    """
    cfg = load_config()
    # Configure the *package* logger by explicit name (never `__name__` —
    # under `python -m` that resolves to "__main__" and would bypass the
    # configured handlers; see MODULE_LOGGER_NAME above). Package scope so
    # every sibling module logger (entsoe, validation, manifest, ...)
    # inherits the handlers and level; leaf-scope would leave them
    # unconfigured (effective WARNING, INFO logs silently dropped).
    setup_logging(cfg.logging, logger_name="src.ingestion")
    raw_path = cfg.data.raw_path
    # Raw data is always stored at the native hourly grid; aggregation to
    # temporal.resolution (daily/weekly) happens only in featurise step 0.
    # Reindexing hourly data onto a D/W grid here would keep one
    # row per period and silently discard the rest.
    freq = RAW_FREQ

    logger.info("Stage: ingestion")

    window = ingest_window(cfg.data.entsoe)
    logger.info("Ingest window: %s .. %s (UTC)", window.start, window.end)
    refresh = _refresh_policy(
        cfg.data.entsoe.refresh_overlap_days, window.pinned, full_refresh
    )

    # Prices and load: download-or-cache-hit. Without an API key an
    # all-synthetic run may substitute synthetic data (allow_synthetic).
    # The source is recorded in the manifest so runs are auditable and
    # the source-consistency gate below can reject real/synthetic mixes.
    df, entsoe_source = ingest_prices(
        cfg.data.entsoe,
        raw_path,
        window,
        include_load=cfg.features.external.load.enabled,
        refresh=refresh,
    )
    df = clip_to_window(df, window.start, window.end)
    logger.info("Price data: %s rows (source=%s)", f"{len(df):,}", entsoe_source)

    # Guard against empty data: a successful download can
    # still return zero rows (e.g. no data in the requested date range),
    # which would otherwise crash later in reindex_to_grid with an opaque
    # ValueError from df["timestamp"].min() on an empty series.
    if df.empty:
        logger.error(
            "Ingestion produced an empty DataFrame (no rows in the requested "
            "date range)"
        )
        raise ValueError(
            "Ingestion produced an empty DataFrame (no rows in the requested "
            "date range). Check data.entsoe.start_date / end_date / "
            "bidding_zone or "
            "API availability."
        )

    # Quarter-hourly series (load from 2024, prices from 2025-10-01) become
    # complete-hour means; a partly published hour is missing, never a mean
    # of the quarter-hours that happen to be there (the store's rule too).
    df = hourly_frame(df)

    # Generation mix: download-or-cache-hit per-source generation, then
    # outer-join onto the main frame on timestamp (same pattern as
    # load_mw, which the download merges). This runs BEFORE validation
    # and gap-filling so the {source}_mw columns are validated,
    # gap-filled, and persisted in entsoe_prices.csv with the price
    # frame; featurise reads them from there to build the
    # availability-lagged {source}_mw_lag{L}h features. The raw {source}_mw
    # columns are aligned to their availability lag by the featurise
    # stage — they never become features unlagged.
    run_sources = {"entsoe": entsoe_source}
    # Generation series may start later than the window (ENTSO-E Solar for
    # PL from 2020-04-10): those leading hours are "not published", not gaps.
    late_start_cols: list[str] = []
    if cfg.features.external.generation.enabled:
        logger.info(
            "Fetching generation mix for sources: %s",
            cfg.features.external.generation.sources,
        )
        generation_df, generation_source = ingest_generation_mix(
            cfg.features.external.generation,
            cfg.data.entsoe,
            raw_path,
            window.start,
            window.end,
            refresh,
        )
        generation_df = clip_to_window(generation_df, window.start, window.end)
        df = df.merge(hourly_frame(generation_df), on="timestamp", how="outer")
        run_sources["entsoe/generation"] = generation_source
        late_start_cols = [
            f"{source}_mw" for source in cfg.features.external.generation.sources
        ]
    else:
        logger.debug("external.generation disabled — skipping generation ingest")

    # Cross-border flows: same pattern as generation — signed net imports
    # flow_{zone}_mw, validated and gap-filled with the price frame, aligned
    # to their publication lag by featurise.
    if cfg.features.external.cross_border.enabled:
        logger.info(
            "Fetching cross-border flows for neighbours: %s",
            cfg.features.external.cross_border.neighbours,
        )
        flows_df, flows_source = ingest_cross_border_flows(
            cfg.features.external.cross_border,
            cfg.data.entsoe,
            raw_path,
            window.start,
            window.end,
            refresh,
        )
        flows_df = clip_to_window(flows_df, window.start, window.end)
        df = df.merge(hourly_frame(flows_df), on="timestamp", how="outer")
        run_sources["entsoe/cross_border"] = flows_source
    else:
        logger.debug("external.cross_border disabled — skipping flow ingest")

    # Validate
    logger.debug("Data columns: %s", list(df.columns))
    logger.info("Validating data")
    validate_entsoe_data(df, cfg.data)
    logger.info("Validation passed")

    # fill_gaps reindexes to the hourly grid. Input gaps of at most
    # max_gap_periods hours are filled (default 0: none); the target is never
    # filled, and a missing target hour stops the ingest.
    logger.info(
        "Filling gaps (max_gap_periods=%d, fill_method=%s, freq=%s)",
        cfg.data.max_gap_periods,
        cfg.data.fill_method,
        freq,
    )
    df, imputation_stats = fill_gaps(
        df,
        max_gap_periods=cfg.data.max_gap_periods,
        fill_method=cfg.data.fill_method,
        freq=freq,
        add_is_imputed_flag=cfg.data.add_is_imputed_flag,
        late_start_cols=late_start_cols,
        never_fill=[cfg.data.target_col],
    )
    target_missing = df.loc[df[cfg.data.target_col].isna(), "timestamp"]
    if not target_missing.empty:
        shown = ", ".join(f"{t:%Y-%m-%d %H:%M}Z" for t in target_missing.iloc[:10])
        logger.error(
            "%d hour(s) without %s: %s", len(target_missing), cfg.data.target_col, shown
        )
        raise ValueError(
            f"{len(target_missing)} hour(s) of the target {cfg.data.target_col!r} "
            f"are missing ({shown}{', ...' if len(target_missing) > 10 else ''}); "
            "the target is never imputed — check the price download"
        )

    # Explicitly drop (or retain) rows that remain NaN after imputation —
    # governed by the data.drop_long_gaps config flag.
    n_unfilled = imputation_stats["n_unfilled"]
    if cfg.data.drop_long_gaps:
        before = len(df)
        late = unpublished_mask(df, late_start_cols)
        gap_rows = (df.isna() & ~late).any(axis=1)
        df = df.loc[~gap_rows].reset_index(drop=True)
        if df.empty:
            raise ValueError(
                f"All {before} rows were dropped as NaN after imputation — "
                "at least one data column has no values for any row (e.g. a "
                "generation source the ENTSO-E data does not cover, or a gap "
                "longer than max_gap_periods spanning the whole range). Fix "
                "the source coverage or drop the column from "
                "features.external.generation.sources."
            )
        n_dropped = before - len(df)
        if n_dropped > 0:
            logger.warning(
                "Dropped %d rows with remaining NaN values "
                "(gaps longer than max_gap_periods=%d)",
                n_dropped,
                cfg.data.max_gap_periods,
            )
        # All unfilled rows were removed, so nothing remains unfilled
        imputation_stats["n_unfilled_rows"] = 0
    else:
        n_dropped = 0
        imputation_stats["n_unfilled_rows"] = n_unfilled
        if n_unfilled > 0:
            logger.info(
                "Retaining %d unfilled row(s) (drop_long_gaps=false); "
                "downstream stages may drop them.",
                n_unfilled,
            )
    imputation_stats["n_dropped_rows"] = n_dropped

    # Save
    output_path = Path(raw_path) / "entsoe_prices.csv"
    csv_hash = save_raw_data(df, str(output_path))

    # Write manifest — includes imputation/drop stats and the provenance
    # source
    write_manifest(
        raw_path,
        df,
        sha256_hash=csv_hash,
        imputation_stats=imputation_stats,
        source=entsoe_source,
    )

    # Weather acquisition: ingest owns all network I/O; featurise later
    # reads the cache strictly offline, for the range of the saved prices.
    if cfg.features.weather.acquired:
        logger.info(
            "Fetching weather for locations: %s", cfg.features.weather.locations
        )
        _, weather_sources = ingest_weather(
            cfg.features.weather, raw_path, window.start, window.end, refresh
        )
        run_sources.update(
            {f"weather/{loc}": src for loc, src in weather_sources.items()}
        )
    else:
        logger.debug("weather.level disabled — skipping weather ingest")

    # Day-ahead forecasts for the target hour (features.forecast.*): the
    # training history of the forecast leaves, cached for featurise.
    if cfg.features.forecast.enabled:
        run_sources.update(
            ingest_forecast_inputs(cfg, raw_path, window.start, window.end, refresh)
        )

    # Source-consistency gate: all-synthetic runs are a
    # valid offline mode; any real+synthetic mix poisons training and is
    # rejected outright.
    ensure_consistent_sources(run_sources)

    logger.info("Ingestion complete")


if __name__ == "__main__":
    main()
