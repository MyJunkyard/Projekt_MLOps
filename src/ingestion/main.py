"""ingestion/main.py — Ingest orchestration.

Orchestrates: download → validate → fill → drop → save → manifest.
The only place in the ingestion package that knows the run order.
"""

import logging
from pathlib import Path

from src.common.logsetup import setup_logging
from src.config import load_config
from src.ingestion.cross_border import ingest_cross_border_flows
from src.ingestion.entsoe import (
    InvalidBiddingZoneError,
    MissingApiKeyError,
    download_entsoe_data,
    generate_synthetic_data,
    ingest_generation_mix,
)
from src.ingestion.manifest import (
    SOURCE_ENTSOE,
    SOURCE_SYNTHETIC,
    ensure_consistent_sources,
    save_raw_data,
    write_manifest,
)
from src.ingestion.validation import (
    RAW_FREQ,
    fill_gaps,
    normalise_to_hourly,
    validate_entsoe_data,
)
from src.ingestion.weather import ingest_weather

# Stable module name (not `__name__` — under `python -m` it is `"__main__"`
# and would bypass the configured src logger).
MODULE_LOGGER_NAME = "src.ingestion.main"
logger = logging.getLogger(MODULE_LOGGER_NAME)


def main():
    """Orchestrate: download → validate → fill → drop → save → manifest."""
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

    # Try to download real data; fall back to synthetic if no API key.
    # The source is recorded in the manifest so runs are auditable and
    # the source-consistency gate below can reject real/synthetic mixes.
    try:
        logger.info("Attempting ENTSO-E data download")
        df = download_entsoe_data(
            cfg.data.entsoe, include_load=cfg.features.external.load.enabled
        )
        logger.info("Downloaded %s rows from ENTSO-E", f"{len(df):,}")
        entsoe_source = SOURCE_ENTSOE
    except InvalidBiddingZoneError:
        # Config error — never mask as missing credentials with synthetic data.
        raise
    except MissingApiKeyError as e:
        # No key configured: an all-synthetic run may substitute synthetic
        # data when explicitly opted in. Query/network failures (plain
        # ValueError) propagate — they must never fabricate training data.
        if not cfg.data.entsoe.allow_synthetic:
            raise RuntimeError(
                "ENTSO-E download unavailable (missing ENTSOE_API_KEY locally "
                "or ENTSOE_API_TOKEN_FILE in Docker). "
                "Provide the key for real data, or set "
                "data.entsoe.allow_synthetic: true explicitly for offline "
                "dev/CI runs — never for production training: fabricated "
                "data must not reach a model silently."
            ) from e
        logger.warning("ENTSO-E download unavailable: %s", e)
        logger.warning(
            "SYNTHETIC price/load data — not valid for real training runs"
        )
        # The fallback mirrors download_entsoe_data's output only
        # (timestamp + price + load). Generation has its own step below
        # (ingest_generation_mix); generating it here too would duplicate
        # {source}_mw on the merge (wind_mw_x / wind_mw_y suffixes).
        df = generate_synthetic_data(
            include_load=cfg.features.external.load.enabled,
        )
        logger.info("Generated %s synthetic rows", f"{len(df):,}")
        entsoe_source = SOURCE_SYNTHETIC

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
            "date range). Check data.entsoe.start_date / bidding_zone or "
            "API availability."
        )

    # 15-minute MTU (SDAC, from 2025-10-01): average to hourly first so the
    # hourly grid below does not keep only the :00 quarter-hours.
    df = normalise_to_hourly(df)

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
    if cfg.features.external.generation.enabled:
        logger.info(
            "Fetching generation mix for sources: %s",
            cfg.features.external.generation.sources,
        )
        generation_df, generation_source = ingest_generation_mix(
            cfg.features.external.generation,
            cfg.data.entsoe,
            raw_path,
            df["timestamp"].min(),
            df["timestamp"].max(),
        )
        df = df.merge(
            normalise_to_hourly(generation_df), on="timestamp", how="outer"
        )
        run_sources["entsoe/generation"] = generation_source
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
            df["timestamp"].min(),
            df["timestamp"].max(),
        )
        df = df.merge(normalise_to_hourly(flows_df), on="timestamp", how="outer")
        run_sources["entsoe/cross_border"] = flows_source
    else:
        logger.debug("external.cross_border disabled — skipping flow ingest")

    # Validate
    logger.debug("Data columns: %s", list(df.columns))
    logger.info("Validating data")
    validate_entsoe_data(df, cfg.data)
    logger.info("Validation passed")

    # Fill short gaps only (long gaps remain NaN — never ffilled). fill_gaps
    # reindexes to the hourly grid; max_gap_periods counts hours.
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
    )

    # Explicitly drop (or retain) rows that remain NaN after imputation —
    # governed by the data.drop_long_gaps config flag.
    n_unfilled = imputation_stats["n_unfilled"]
    if cfg.data.drop_long_gaps:
        before = len(df)
        df = df.dropna().reset_index(drop=True)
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

    # Weather acquisition: ingest owns
    # all network I/O; featurise later reads the cache strictly offline.
    # The range comes from the frame just downloaded and validated, so
    # weather exactly covers the price data.
    if cfg.features.weather.acquired:
        logger.info(
            "Fetching weather for locations: %s", cfg.features.weather.locations
        )
        _, weather_sources = ingest_weather(
            cfg.features.weather,
            raw_path,
            df["timestamp"].min(),
            df["timestamp"].max(),
        )
        run_sources.update(
            {f"weather/{loc}": src for loc, src in weather_sources.items()}
        )
    else:
        logger.debug("weather.level disabled — skipping weather ingest")

    # Source-consistency gate: all-synthetic runs are a
    # valid offline mode; any real+synthetic mix poisons training and is
    # rejected outright.
    ensure_consistent_sources(run_sources)

    logger.info("Ingestion complete")


if __name__ == "__main__":
    main()
