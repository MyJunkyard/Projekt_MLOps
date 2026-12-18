"""features/main.py — the featurise stage.

Load raw → build the feature superset (``features.build.build_features``,
every enabled leaf, warm-up NaNs kept) → materialise it → save the
reference. The only place in the features package that knows the run order.

Output: featurise writes **one feature superset** into
``data.superset_dir`` — ``features_{resolution}.parquet`` plus its
``FeatureSchema`` sidecar and manifest. Training and evaluation read that
superset and apply their own ``features.select`` subset; neither stage
imports this package. ``data.reference_path`` keeps the NaN-free train split
as the fallback reference of ``monitor`` when no champion exists (a
champion's own training rows are the reference otherwise).

``enabled`` in the feature config means "what the superset contains", not
"what this run uses": experimenting is a ``features.select`` edit plus
``make train``, and ``make featurise`` is only re-run when a leaf changes.
"""

import logging

import pandas as pd

from src.common.atomic import write_parquet_atomic
from src.common.clock import market_tz
from src.common.columns import TIMESTAMP_COL
from src.common.forecast_inputs import ForecastInputs
from src.common.logsetup import setup_logging
from src.common.paths import raw_prices_csv
from src.common.schema import FeatureSchema
from src.common.splits import get_split_masks, resolve_split_for_frame
from src.common.superset import (
    SupersetPaths,
    build_manifest,
    superset_paths,
    write_manifest,
)
from src.config import load_config
from src.config.models import DataConfig, PipelineConfig
from src.features.build import build_features, drop_nan_rows
from src.features.raw import load_raw_data
from src.ingestion.forecasts.cache import load_forecast_inputs
from src.ingestion.weather import load_weather_cache

# Stable module name (not `__name__` — under `python -m` it becomes
# `"__main__"` and would bypass the configured src logger).
MODULE_LOGGER_NAME = "src.features.main"
logger = logging.getLogger(MODULE_LOGGER_NAME)


def train_split(df: pd.DataFrame, data: DataConfig) -> pd.DataFrame:
    """The train rows of ``df``.

    Args:
        df: Frame with a tz-aware UTC ``timestamp`` column.
        data: ``DataConfig`` with resolved split boundaries
            (``common.splits.resolve_split``).

    Returns:
        A copy of the rows before ``data.train_end``.
    """
    train_mask, _, _ = get_split_masks(df, data)
    train = df[train_mask].copy()
    logger.info(
        "Train split: %s rows (%s to %s)",
        f"{len(train):,}",
        train[TIMESTAMP_COL].min(),
        train[TIMESTAMP_COL].max(),
    )
    return train


def materialize_superset(
    df: pd.DataFrame,
    schema: FeatureSchema,
    cfg: PipelineConfig,
    config_path: str | None = None,
) -> SupersetPaths:
    """Write the feature superset: parquet + schema sidecar + manifest.

    The single artifact training and evaluation read. The frame is written
    exactly as produced by :func:`build_features` (warm-up NaNs retained) —
    this function performs no filtering, so the superset stays a faithful
    superset of every enabled feature block.

    Args:
        df: The featurised frame (identifier + target + all features).
        schema: ``FeatureSchema`` pinned to ``df`` columns.
        cfg: Loaded pipeline configuration (paths, hashes, resolution).
        config_path: Config file for the provenance hash (``None`` = the
            active config).

    Returns:
        The :class:`SupersetPaths` written to disk.

    Raises:
        ValueError: If the frame is empty (nothing worth materialising).
        AssertionError: If the schema and frame disagree on columns.
    """
    if df.empty:
        raise ValueError(
            "Refusing to materialise an empty superset: build_features "
            "produced no rows. Check the raw data and temporal.resolution."
        )
    schema.assert_matches_dataframe(df)

    paths = superset_paths(cfg)
    paths.ensure_dir()
    write_parquet_atomic(df, paths.parquet, index=False)
    schema.save(paths.schema)
    logger.info(
        "Saved superset: %s (%s rows x %s columns)",
        paths.parquet,
        f"{len(df):,}",
        df.shape[1],
    )

    raw_csv = raw_prices_csv(cfg.data.raw_path)
    manifest = build_manifest(
        paths, cfg, config_path=config_path, raw_csv_path=raw_csv
    )
    write_manifest(paths, manifest)
    return paths


def save_reference_data(train: pd.DataFrame, reference_path: str) -> None:
    """Save the train split as the reference dataset for drift detection.

    Args:
        train: Training split DataFrame (NaN-free, all superset columns).
        reference_path: Path to write the reference Parquet.
    """
    reference_path_obj = write_parquet_atomic(train, reference_path, index=False)
    logger.info(
        "Saved reference dataset: %s (%s rows)",
        reference_path_obj,
        f"{len(train):,}",
    )


def main() -> None:
    """Orchestrate the feature engineering pipeline (superset output)."""
    cfg = load_config()
    # The whole ``src`` logger tree: every package this stage calls logs
    # with the same handlers and level.
    setup_logging(cfg.logging)
    raw_path = raw_prices_csv(cfg.data.raw_path)
    reference_path = cfg.data.reference_path

    logger.info("Stage: featurisation")
    logger.info("Loading raw data")
    df = load_raw_data(str(raw_path))
    logger.info("Loaded %s rows from %s", f"{len(df):,}", raw_path)
    logger.debug("Raw data columns: %s", list(df.columns))

    # Weather: the ingest stage owns all network I/O and persists the
    # per-location cache; featurise only reads
    # it — never the network.
    weather: dict[str, pd.DataFrame] | None = None
    if cfg.features.weather.acquired:
        logger.info(
            "Loading weather cache for locations: %s",
            cfg.features.weather.locations,
        )
        weather = {
            location: load_weather_cache(
                cfg.data.raw_path,
                location,
                df[TIMESTAMP_COL].min(),
                df[TIMESTAMP_COL].max(),
                cfg.features.weather.variables,
                allow_synthetic=cfg.features.weather.allow_synthetic,
            )
            for location in cfg.features.weather.locations
        }
    else:
        logger.debug("Weather features disabled — no weather merge")

    forecasts: ForecastInputs | None = None
    if cfg.features.forecast.enabled:
        logger.info("Loading the forecast caches (features.forecast)")
        forecasts = load_forecast_inputs(
            cfg, cfg.data.raw_path, df[TIMESTAMP_COL].min(), df[TIMESTAMP_COL].max()
        )

    logger.info("Engineering features (superset: all enabled leaves, NaNs kept)")
    df, schema = build_features(
        df,
        cfg.features,
        cfg.data.target_col,
        temporal=cfg.temporal,
        weather=weather,
        drop_na=False,
        tz=market_tz(cfg.data.entsoe.bidding_zone),
        forecasts=forecasts,
    )

    logger.debug("Superset columns after engineering: %s", list(df.columns))
    superset = materialize_superset(df, schema, cfg)
    logger.info(
        "Superset ready: %s (%s rows, %s columns) — training/evaluation apply "
        "features.select against it",
        superset.parquet,
        f"{len(df):,}",
        df.shape[1],
    )

    # The reference dataset is the only artifact that needs a single
    # canonical row set: drift detection compares against the train split.
    # It uses the union-dropna policy (drop rows NaN in ANY column) and is
    # deliberately select-agnostic.
    logger.info("Building reference dataset (union-dropna train split)")
    df_clean = drop_nan_rows(df)

    # A rolling split is anchored to the superset's newest complete day (the
    # full frame, so the union-dropna above cannot move it).
    split_data = resolve_split_for_frame(cfg.data, df)
    train = train_split(df_clean, split_data)

    logger.info("Saving reference data")
    save_reference_data(train, reference_path)
    logger.info("Featurisation complete")


if __name__ == "__main__":
    main()
