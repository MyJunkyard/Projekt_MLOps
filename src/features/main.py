"""features/main.py — Featurisation orchestration.

Orchestrates: load raw → period frame → external, calendar, weather and
price-history leaves → materialise superset → split → save reference. The
only place in the features package that knows the run order.

**Day-ahead information set.** Every superset row is one target period of
``temporal.resolution`` — an hour ``(delivery_date, slot)``, a delivery day,
or a delivery week (``features.resample.period_frame``) — and every feature of
it is computed from what is known at the period's forecast origin, 12:00
local on the day before its first delivery day (``common.clock``):

- prices up to 23:00 local of the day before (all published at the origin);
- actual load, generation, flows and weather observations up to the leaf's
  publication cutoff (``availability_lag_hours`` after the hour ends);
- the calendar of the target period itself.

Each observed series yields origin-relative features (recent values,
rolling statistics, derivatives at its last known hour) and target-relative
same-slot values of earlier periods (``features.asof``). Each feature column
records its ``alignment`` — how it moves when a later period is forecast from
an earlier origin (``training.horizon``). The raw external and weather
columns never reach the superset.

Output: featurise writes **one feature superset** into
``data.superset_dir`` — ``features_{resolution}.parquet`` plus its
``FeatureSchema`` sidecar and manifest — covering every enabled feature
leaf with warm-up NaNs retained. Training and evaluation read that superset
and apply their own ``features.select`` subset; neither stage imports this
package. ``data.reference_path`` keeps the NaN-free train split as the
fallback reference of ``monitor`` when no champion exists (a champion's own
training rows are the reference otherwise).

The feature config mirrors the feature families: each
``features.<area>.<leaf>`` declares exactly the family ``<area>.<leaf>``.
``enabled`` means "what the superset contains", not "what this run uses":
experimenting is a ``features.select`` edit plus ``make train``, and
``make featurise`` is only re-run when a leaf changes.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.clock import (
    DELIVERY_DATE_COL,
    DST_FILLED_COL,
    SLOT_COL,
    cutoff_utc,
    day_start_utc,
    market_tz,
)
from src.common.logsetup import setup_logging
from src.common.schema import ColumnRole, ColumnSpec, FeatureSchema
from src.common.splits import get_split_masks, resolve_split_for_frame
from src.common.superset import (
    SupersetPaths,
    build_manifest,
    superset_paths,
    write_manifest,
)
from src.config import load_config
from src.config.models import (
    LOAD_COLUMN,
    RES_SHARE_COLUMN,
    RESIDUAL_LOAD_COLUMN,
    DataConfig,
    ExternalConfig,
    FeaturesConfig,
    PipelineConfig,
    TemporalConfig,
)
from src.features.asof import (
    FeatureColumns,
    derivative_features,
    hourly_series,
    normalise_columns,
    recent_features,
    relative_features,
    robust_scale_features,
    rolling_features,
    seasonal_features,
)
from src.features.calendar import (
    _get_holiday_dates,
    add_calendar_features,
    add_holiday_proximity_features,
    add_long_weekend_feature,
)
from src.features.forecast import forecast_blocks
from src.features.naming import make_rolling_name
from src.features.resample import period_frame
from src.ingestion.forecasts import ForecastInputs
from src.ingestion.forecasts.cache import load_forecast_inputs
from src.ingestion.weather import (
    load_weather_cache,
    weather_feature_name,
)

# Stable module name (not `__name__` — under `python -m` it becomes
# `"__main__"` and would bypass the configured src logger).
MODULE_LOGGER_NAME = "src.features.main"
logger = logging.getLogger(MODULE_LOGGER_NAME)

#: Market timezone used when ``build_features`` is called without one.
DEFAULT_MARKET_TZ = "Europe/Warsaw"

_ONE_HOUR = pd.Timedelta(hours=1)

#: Temporary wall-clock column the calendar functions read.
_LOCAL_TIME_COL = "_local_time"


def load_raw_data(path: str) -> pd.DataFrame:
    """Load raw CSV and parse the timestamp column.

    Input contract: the CSV must contain a ``timestamp`` column
    (produced by the ingest stage, alongside ``price_eur_mwh`` and
    optionally ``load_mw`` / ``is_imputed``).

    Args:
        path: Path to the raw CSV file.

    Returns:
        A DataFrame with ``timestamp`` parsed as tz-aware UTC datetime
        (explicitly normalized via ``pd.to_datetime(..., utc=True)``, ns resolution) and
        the remaining columns as written by ingest.
    """
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.as_unit("ns")
    return df


def train_val_test_split(
    df: pd.DataFrame, data: DataConfig
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split data into train/val/test sets based on date boundaries in config.

    Args:
        df: DataFrame with a tz-aware UTC ``timestamp`` column (the
            featurisation output contract: ``timestamp``, target column,
            and all engineered feature columns).
        data: ``DataConfig`` with resolved split boundaries
            (``common.splits.resolve_split``).

    Returns:
        A tuple ``(train_df, val_df, test_df)`` of disjoint DataFrames
        with the same columns as the input.
    """
    train_mask, val_mask, test_mask = get_split_masks(df, data)

    train = df[train_mask].copy()
    val = df[val_mask].copy()
    test = df[test_mask].copy()

    logger.info(
        "Train split: %s rows (%s to %s)",
        f"{len(train):,}",
        train["timestamp"].min(),
        train["timestamp"].max(),
    )
    logger.info(
        "Val split: %s rows (%s to %s)",
        f"{len(val):,}",
        val["timestamp"].min(),
        val["timestamp"].max(),
    )
    logger.info(
        "Test split: %s rows (%s to %s)",
        f"{len(test):,}",
        test["timestamp"].min(),
        test["timestamp"].max(),
    )

    return train, val, test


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
    df.to_parquet(paths.parquet, index=False)
    schema.save(paths.schema)
    logger.info(
        "Saved superset: %s (%s rows x %s columns)",
        paths.parquet,
        f"{len(df):,}",
        df.shape[1],
    )

    raw_csv = Path(cfg.data.raw_path) / "entsoe_prices.csv"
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
    reference_path_obj = Path(reference_path)
    reference_path_obj.parent.mkdir(parents=True, exist_ok=True)
    train.to_parquet(reference_path_obj, index=False)
    logger.info(
        "Saved reference dataset: %s (%s rows)",
        reference_path_obj,
        f"{len(train):,}",
    )


# ---------------------------------------------------------------------------
# Column declaration
# ---------------------------------------------------------------------------


def _possible_raw_externals(external: ExternalConfig) -> set[str]:
    """Every raw external column any external leaf could produce."""
    return {
        col
        for leaf in external.leaves().values()
        for col in leaf.possible_raw_columns()
    }


def _base_specs(
    df: pd.DataFrame, target_col: str, external: ExternalConfig
) -> dict[str, ColumnSpec]:
    """Declare the non-engineered columns of the superset.

    Raw external columns are left undeclared: they only feed the external
    leaves and never reach the superset.

    Args:
        df: The raw hourly frame (before any feature block ran).
        target_col: Name of the target column.
        external: The external feature area (defines the raw vocabulary).

    Returns:
        The initial name→spec registry: ``timestamp``, ``delivery_date`` and
        ``slot`` (identifiers), the target, ``is_imputed`` (meta, when
        present) and ``is_dst_filled`` (meta).

    Raises:
        ValueError: If the frame has a column that is neither a base column
            nor a known raw external column — an ingest-contract violation
            that would otherwise reach the superset undeclared.
    """
    if "timestamp" not in df.columns:
        raise ValueError("Raw data has no 'timestamp' column — fix the ingest output.")
    raw_externals = _possible_raw_externals(external)
    unknown = sorted(
        c
        for c in df.columns
        if c not in ("timestamp", target_col, "is_imputed") and c not in raw_externals
    )
    if unknown:
        raise ValueError(
            f"Raw data has unknown column(s) {unknown} — expected only "
            f"timestamp, {target_col}, is_imputed and the raw external columns "
            f"{sorted(raw_externals)}. Fix the ingest output."
        )
    declared: dict[str, ColumnSpec] = {
        "timestamp": ColumnSpec(
            name="timestamp",
            role=ColumnRole.IDENTIFIER,
            dtype="datetime64[ns, UTC]",
            description="UTC start of the target period",
        ),
        DELIVERY_DATE_COL: ColumnSpec(
            name=DELIVERY_DATE_COL,
            role=ColumnRole.IDENTIFIER,
            dtype="datetime64[ns]",
            description="first local delivery date of the target period",
        ),
        SLOT_COL: ColumnSpec(
            name=SLOT_COL,
            role=ColumnRole.IDENTIFIER,
            dtype="int64",
            description="local hour of the target period (0 above hourly)",
        ),
        target_col: ColumnSpec(
            name=target_col, role=ColumnRole.TARGET, family="target"
        ),
    }
    if "is_imputed" in df.columns:
        declared["is_imputed"] = ColumnSpec(
            name="is_imputed", role=ColumnRole.META, family="meta", dtype="bool"
        )
    declared[DST_FILLED_COL] = ColumnSpec(
        name=DST_FILLED_COL,
        role=ColumnRole.META,
        family="meta",
        dtype="bool",
        description="slot interpolated on the spring DST day",
    )
    return declared


def _add_columns(
    rows: pd.DataFrame,
    declared: dict[str, ColumnSpec],
    columns: FeatureColumns,
    family: str,
    description: str,
    *,
    derived_from: list[str],
    availability_lag_hours: int = 0,
) -> None:
    """Add feature columns to ``rows`` and declare them under ``family``.

    Args:
        rows: The period frame (mutated).
        declared: The running name→spec registry (mutated).
        columns: ``{name: (values, alignment)}`` from ``features.asof``.
        family: Registered feature family of the columns.
        description: Human-readable description.
        derived_from: Source columns of the features.
        availability_lag_hours: Publication delay of the source series.

    Raises:
        ValueError: If a column name is already declared.
    """
    for name, (values, alignment) in columns.items():
        if name in declared:
            raise ValueError(f"feature column {name!r} is produced twice")
        rows[name] = values
        declared[name] = ColumnSpec(
            name=name,
            role=ColumnRole.FEATURE,
            family=family,
            alignment=alignment,  # type: ignore[arg-type]
            dtype=str(rows[name].dtype),
            availability_lag_hours=availability_lag_hours,
            derived_from=derived_from,
            description=description,
        )
    if columns:
        logger.debug("%s: added %s", family, sorted(columns))


# ---------------------------------------------------------------------------
# Block runners (one per feature area, in build_features run order)
# ---------------------------------------------------------------------------


def _run_external(
    rows: pd.DataFrame,
    raw: pd.DataFrame,
    external: ExternalConfig,
    declared: dict[str, ColumnSpec],
    resolution: str,
    tz: str,
) -> None:
    """External leaves (families ``external.load|generation|cross_border``,
    ``external.residual`` and ``external.relative``).

    Every configured raw column of an enabled acquisition leaf yields recent
    values and rolling means at the leaf's publication cutoff, and its
    same-slot lags. The residual series (load − wind − solar, wind + solar
    share) get the same features at the later of the load and generation
    cutoffs. ``external.relative`` adds the deviation and z-score of every
    one of these series against its rolling window, each at its own cutoff.

    Raises:
        ValueError: If an enabled leaf's configured raw column is missing
            from the raw data (the ingest did not acquire it).
    """
    relative_sources: list[tuple[str, pd.Series, int]] = []
    for name, leaf in external.leaves().items():
        if not leaf.enabled:
            continue
        family = f"external.{name}"
        missing = sorted(set(leaf.raw_columns()) - set(raw.columns))
        if missing:
            raise ValueError(
                f"features.{family} is enabled but the raw data has no "
                f"{missing} — re-run `make ingest` with this leaf enabled."
            )
        lag = leaf.availability_lag_hours
        cutoffs = cutoff_utc(rows[DELIVERY_DATE_COL], tz, lag)
        logger.info("Adding %s (cutoff: %dh publication delay)", family, lag)
        for col in leaf.raw_columns():
            series = hourly_series(raw, col)
            columns: FeatureColumns = {}
            columns.update(recent_features(col, series, cutoffs, leaf.recent_hours))
            columns.update(rolling_features(col, series, cutoffs, leaf.rolling_windows))
            columns.update(
                seasonal_features(col, rows, col, leaf.seasonal, resolution, lag)
            )
            _add_columns(
                rows,
                declared,
                columns,
                family,
                f"{col} as known at the origin",
                derived_from=[col],
                availability_lag_hours=lag,
            )
            relative_sources.append((col, series, lag))
    if external.residual.enabled:
        relative_sources.extend(
            _run_residual(rows, raw, external, declared, resolution, tz)
        )
    if external.relative.enabled:
        windows = external.relative.windows
        logger.info("Adding external.relative (windows %s h)", windows)
        for col, series, lag in relative_sources:
            cutoffs = cutoff_utc(rows[DELIVERY_DATE_COL], tz, lag)
            _add_columns(
                rows,
                declared,
                relative_features(col, series, cutoffs, windows),
                "external.relative",
                f"{col} relative to its rolling window at the cutoff",
                derived_from=[col],
                availability_lag_hours=lag,
            )


#: Raw generation columns the residual series subtract from the load.
_RES_COLUMNS = ("wind_mw", "solar_mw")

#: Raw series each derived residual series is computed from.
DERIVED_SERIES_SOURCES: dict[str, tuple[str, ...]] = {
    RESIDUAL_LOAD_COLUMN: (LOAD_COLUMN, *_RES_COLUMNS),
    RES_SHARE_COLUMN: (LOAD_COLUMN, *_RES_COLUMNS),
}

#: Lower bound of the rolling MAD of each residual series
#: (``external.residual_relative``): 1 MW, and 0.1 percentage point of share.
_RESIDUAL_SCALE_FLOORS = {RESIDUAL_LOAD_COLUMN: 1.0, RES_SHARE_COLUMN: 1e-3}


def residual_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Residual load and RES share from load, wind and solar columns.

    Args:
        frame: Frame with ``load_mw``, ``wind_mw`` and ``solar_mw``.

    Returns:
        Frame aligned with ``frame``: ``residual_load_mw`` (load − wind −
        solar) and ``res_share`` ((wind + solar) / load; NaN where the load is
        not positive).
    """
    load = frame[LOAD_COLUMN].to_numpy(dtype=float)
    res = sum(frame[col].to_numpy(dtype=float) for col in _RES_COLUMNS)
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.where(load > 0, res / load, np.nan)
    return pd.DataFrame(
        {RESIDUAL_LOAD_COLUMN: load - res, RES_SHARE_COLUMN: share},
        index=frame.index,
    )


def _run_residual(
    rows: pd.DataFrame,
    raw: pd.DataFrame,
    external: ExternalConfig,
    declared: dict[str, ColumnSpec],
    resolution: str,
    tz: str,
) -> list[tuple[str, pd.Series, int]]:
    """Leaves ``external.residual`` and ``external.residual_relative``.

    Residual load and RES share as known at the origin. The hourly series
    come from the raw frame; the period columns used by the same-slot lags are
    computed on the period frame (temporary columns, removed when the frame is
    reduced to its declared columns). With ``residual_relative`` enabled,
    every residual column is also added in units of its series' rolling
    median and (floored) MAD at the cutoff.

    Returns:
        ``(column, hourly series, publication lag)`` per residual series, for
        ``external.relative``.
    """
    leaf = external.residual
    lag = external.residual_lag_hours
    cutoffs = cutoff_utc(rows[DELIVERY_DATE_COL], tz, lag)
    logger.info("Adding external.residual (cutoff: %dh publication delay)", lag)
    hourly = residual_frame(raw)
    hourly.insert(0, "timestamp", raw["timestamp"].to_numpy())
    periods = residual_frame(rows)
    sources = []
    for col in (RESIDUAL_LOAD_COLUMN, RES_SHARE_COLUMN):
        rows[col] = periods[col].to_numpy()
        series = hourly_series(hourly, col)
        columns: FeatureColumns = {}
        columns.update(recent_features(col, series, cutoffs, leaf.recent_hours))
        columns.update(rolling_features(col, series, cutoffs, leaf.rolling_windows))
        columns.update(
            seasonal_features(col, rows, col, leaf.seasonal, resolution, lag)
        )
        _add_columns(
            rows,
            declared,
            columns,
            "external.residual",
            f"{col} (load, wind, solar) as known at the origin",
            derived_from=[LOAD_COLUMN, *_RES_COLUMNS],
            availability_lag_hours=lag,
        )
        if external.residual_relative.enabled:
            window = external.residual_relative.window_hours
            stats = robust_scale_features(col, series, cutoffs, window)
            level = stats[make_rolling_name(col, "median", window)][0]
            scale = np.maximum(
                stats[make_rolling_name(col, "mad", window)][0],
                _RESIDUAL_SCALE_FLOORS[col],
            )
            _add_columns(
                rows,
                declared,
                normalise_columns(columns, level, scale, window),
                "external.residual_relative",
                f"{col} feature in units of its {window} h rolling median/MAD",
                derived_from=[LOAD_COLUMN, *_RES_COLUMNS],
                availability_lag_hours=lag,
            )
        sources.append((col, series, lag))
    return sources


#: Calendar columns that carry no information at a given resolution (daily
#: periods have no hour; weekly periods all start on Monday, so day-of-week,
#: workday and the Monday's long-weekend flag say nothing about the week).
_CALENDAR_DROPPED_AT: dict[str, frozenset[str]] = {
    "hourly": frozenset(),
    "daily": frozenset({"hour"}),
    "weekly": frozenset({"hour", "day_of_week", "is_workday", "is_long_weekend"}),
}


def _run_calendar(
    rows: pd.DataFrame,
    features: FeaturesConfig,
    declared: dict[str, ColumnSpec],
    resolution: str,
) -> pd.DataFrame:
    """Calendar leaves ``calendar.basic`` and ``calendar.holiday_adjacent``.

    Computed on the local delivery date and slot of the target period (a
    property of the target: ``alignment="target"``). Columns that are
    constant at the resolution are dropped (``_CALENDAR_DROPPED_AT``).
    """
    calendar = features.calendar
    rows[_LOCAL_TIME_COL] = pd.DatetimeIndex(rows[DELIVERY_DATE_COL]) + pd.to_timedelta(
        rows[SLOT_COL], unit="h"
    )
    holidays = _get_holiday_dates(rows, time_col=_LOCAL_TIME_COL)
    leaves = []
    if calendar.basic.enabled:
        leaves.append(
            (
                "calendar.basic",
                "calendar/holiday feature of the target period",
                [lambda d: add_calendar_features(d, holidays, _LOCAL_TIME_COL)],
            )
        )
    if calendar.holiday_adjacent.enabled:
        leaves.append(
            (
                "calendar.holiday_adjacent",
                "holiday-adjacent feature of the target period",
                [
                    lambda d: add_holiday_proximity_features(
                        d, holidays, _LOCAL_TIME_COL
                    ),
                    lambda d: add_long_weekend_feature(d, holidays, _LOCAL_TIME_COL),
                ],
            )
        )
    for family, description, steps in leaves:
        logger.info("Adding %s", family)
        before = set(rows.columns)
        for step in steps:
            rows = step(rows)
        new_cols = [c for c in rows.columns if c not in before]
        dropped = _CALENDAR_DROPPED_AT[resolution]
        for col in new_cols:
            if col in dropped:
                rows = rows.drop(columns=[col])
                continue
            declared[col] = ColumnSpec(
                name=col,
                role=ColumnRole.FEATURE,
                family=family,
                alignment="target",
                dtype=str(rows[col].dtype),
                description=description,
            )
    return rows.drop(columns=[_LOCAL_TIME_COL])


def _run_weather(
    rows: pd.DataFrame,
    features: FeaturesConfig,
    weather: dict[str, pd.DataFrame],
    declared: dict[str, ColumnSpec],
    resolution: str,
    tz: str,
) -> pd.DataFrame:
    """Weather leaves ``weather.level`` and ``weather.derivative``.

    Observations up to the weather cutoff: recent values, rolling means and
    same-slot lags per variable and location (``weather.level``), and
    smoothed derivatives at the cutoff (``weather.derivative``).

    Raises:
        ValueError: If a configured location has no weather frame, or a
            configured variable is missing from it.
    """
    area = features.weather
    lag = area.availability_lag_hours
    cutoffs = cutoff_utc(rows[DELIVERY_DATE_COL], tz, lag)
    temporary: list[str] = []
    for location in area.locations:
        if location not in weather:
            raise ValueError(
                f"features.weather.locations includes {location!r} but "
                "no weather frame was supplied for it — check the "
                "cache load in features.main()."
            )
        frame = weather[location]
        missing = [v for v in area.variables if v not in frame.columns]
        if missing:
            raise ValueError(
                f"weather cache for {location!r} lacks variables {missing} — "
                "re-run `make ingest`."
            )
        renamed = frame[["timestamp", *area.variables]].rename(
            columns={v: weather_feature_name(v, location) for v in area.variables}
        )
        sources = [weather_feature_name(v, location) for v in area.variables]
        periods = period_frame(renamed, resolution, tz)
        rows = rows.merge(
            periods[[DELIVERY_DATE_COL, SLOT_COL, *sources]],
            on=[DELIVERY_DATE_COL, SLOT_COL],
            how="left",
        )
        temporary.extend(sources)
        logger.info("Adding weather.level for %s", location)
        for variable, source in zip(area.variables, sources, strict=True):
            series = hourly_series(renamed, source)
            columns: FeatureColumns = {}
            leaf = area.level
            columns.update(recent_features(source, series, cutoffs, leaf.recent_hours))
            columns.update(
                rolling_features(source, series, cutoffs, leaf.rolling_windows)
            )
            columns.update(
                seasonal_features(source, rows, source, leaf.seasonal, resolution, lag)
            )
            _add_columns(
                rows,
                declared,
                columns,
                "weather.level",
                f"{variable} at {location} as observed by the origin",
                derived_from=[source],
                availability_lag_hours=lag,
            )
            if area.derivative.enabled and variable in area.derivative.variables:
                _add_columns(
                    rows,
                    declared,
                    derivative_features(
                        source,
                        series,
                        cutoffs,
                        area.derivative.order,
                        area.derivative.smooth_windows,
                    ),
                    "weather.derivative",
                    f"smoothed derivative of {variable} at {location}",
                    derived_from=[source],
                    availability_lag_hours=lag,
                )
    return rows.drop(columns=temporary)


def _run_target(
    rows: pd.DataFrame,
    raw: pd.DataFrame,
    features: FeaturesConfig,
    target_col: str,
    declared: dict[str, ColumnSpec],
    resolution: str,
    tz: str,
    weight_lag_hours: int | None = None,
) -> None:
    """Price-history leaves ``target.recent|rolling|derivative|scale|seasonal``.

    Every price of the day before the first delivery day is known at the
    origin, so the anchor is 23:00 local of that day. Recent values, rolling
    statistics and derivatives read the hourly price series; seasonal lags
    read the period target (the aggregated price above hourly). A
    load-weighted period target is known only once its actual load is
    published, so its seasonal lags follow the load leaf's publication delay
    (``weight_lag_hours``).
    """
    target = features.target
    anchors = day_start_utc(rows[DELIVERY_DATE_COL], tz) - _ONE_HOUR
    series = hourly_series(raw, target_col)
    blocks: list[tuple[str, FeatureColumns]] = []
    if target.recent.enabled:
        blocks.append(
            (
                "target.recent",
                recent_features(target_col, series, anchors, target.recent.hours),
            )
        )
    if target.rolling.enabled:
        blocks.append(
            (
                "target.rolling",
                rolling_features(
                    target_col,
                    series,
                    anchors,
                    target.rolling.windows,
                    stats=("mean", "std"),
                ),
            )
        )
    if target.derivative.enabled:
        blocks.append(
            (
                "target.derivative",
                derivative_features(
                    target_col,
                    series,
                    anchors,
                    target.derivative.order,
                    target.derivative.smooth_windows,
                ),
            )
        )
    if target.scale.enabled:
        blocks.append(
            (
                "target.scale",
                robust_scale_features(
                    target_col, series, anchors, target.scale.window_hours
                ),
            )
        )
    if target.seasonal.enabled:
        blocks.append(
            (
                "target.seasonal",
                seasonal_features(
                    target_col,
                    rows,
                    target_col,
                    target.seasonal,
                    resolution,
                    weight_lag_hours,
                ),
            )
        )
    for family, columns in blocks:
        logger.info("Adding %s", family)
        weight_lag = weight_lag_hours if family == "target.seasonal" else None
        _add_columns(
            rows,
            declared,
            columns,
            family,
            f"price history known at the origin ({family})",
            derived_from=(
                [target_col] if weight_lag is None else [target_col, LOAD_COLUMN]
            ),
            availability_lag_hours=0 if weight_lag is None else weight_lag,
        )


def _drop_nan_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows with any NaN (warm-up); fail on an empty result.

    Raises:
        ValueError: If every row is dropped (the configured windows and lags
            exceed the available history).
    """
    before = len(df)
    df = df.dropna().reset_index(drop=True)
    dropped = before - len(df)
    if dropped > 0:
        logger.info("Dropped %d rows with NaN (feature warm-up)", dropped)
    if df.empty:
        raise ValueError(
            "Feature engineering produced an empty DataFrame (dropped all "
            f"{before} rows as NaN) — the longest configured window or lag "
            "exceeds the available history; shorten it or provide more raw data."
        )
    return df


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def _run_forecast(
    rows: pd.DataFrame,
    features: FeaturesConfig,
    forecasts: ForecastInputs,
    declared: dict[str, ColumnSpec],
    tz: str,
) -> None:
    """Forecast leaves ``forecast.weather`` / ``forecast.load`` / ``forecast.implied``.

    Values for the target hour itself (``alignment="target"``; lead 0 only,
    see ``features.forecast``).
    """
    for block in forecast_blocks(rows, features, forecasts, tz):
        logger.info("Adding %s (%d columns)", block.family, len(block.columns))
        _add_columns(
            rows,
            declared,
            {name: (values, "target") for name, values in block.columns.items()},
            block.family,
            block.description,
            derived_from=block.derived_from,
        )


def build_features(
    df: pd.DataFrame,
    features: FeaturesConfig,
    target_col: str,
    temporal: TemporalConfig | None = None,
    weather: dict[str, pd.DataFrame] | None = None,
    drop_na: bool = True,
    tz: str = DEFAULT_MARKET_TZ,
    forecasts: ForecastInputs | None = None,
) -> tuple[pd.DataFrame, FeatureSchema]:
    """Build the period frame and every enabled feature leaf (pre-split).

    Pure transformation (no I/O). The caller splits the returned frame into
    train/val/test.

    Run order:

    1. **period frame**: one row per target period of ``temporal.resolution``
       (24 local slots per delivery day at hourly; delivery days or weeks
       above), with the load-weighted or mean target;
    2. external leaves (at each leaf's publication cutoff);
    3. calendar leaves (of the target period);
    4. weather leaves (at the weather cutoff);
    5. forecast leaves (forecasts for the target hour);
    6. price-history leaves (prices up to the end of the day before).

    The returned :class:`FeatureSchema` is the metadata counterpart of the
    frame (pinned equal to ``df.columns`` before return — drift fails fast).

    NaN policy is the caller's choice (``drop_na``). The superset path passes
    ``drop_na=False`` and keeps warm-up NaNs on purpose: which rows are
    usable depends on the *selected* features, and that is only known at
    train time (see ``common.selection.drop_selected_nan_rows``).

    Args:
        df: Raw hourly frame with ``timestamp`` (UTC), ``target_col``, raw
            external columns and optionally ``is_imputed``.
        features: ``FeaturesConfig``, the feature tree of leaves.
        target_col: Name of the target column.
        temporal: Optional ``TemporalConfig`` (resolution and target
            aggregation); hourly when ``None``.
        weather: Optional per-location weather frames (``timestamp`` +
            variable columns), keyed by location name. Required when
            ``features.weather.level`` is enabled; the caller loads them from
            the cache (never the network).
        drop_na: Drop rows with any NaN (``True``, default) or keep them for
            superset materialisation (``False``).
        tz: Market timezone of the bidding zone.
        forecasts: The forecast series of the ``forecast.*`` leaves
            (``ingestion.forecasts``); required when one is enabled.

    Returns:
        A ``(df, schema)`` tuple: the featurised period frame and the
        :class:`FeatureSchema` describing its columns.

    Raises:
        ValueError: If the raw data has unknown columns or lacks a column an
            enabled leaf needs, if weather is enabled but no weather data was
            supplied or a location is missing, if the schema and the frame
            disagree on columns, or — only when ``drop_na`` is true — if every
            row is dropped as NaN.
    """
    raw = df.sort_values("timestamp").reset_index(drop=True)
    # The output contract is ns; pandas infers us for frames built from strings.
    raw["timestamp"] = raw["timestamp"].dt.as_unit("ns")
    declared = _base_specs(raw, target_col, features.external)
    resolution = temporal.resolution if temporal is not None else "hourly"

    enabled_externals = [
        col
        for leaf in features.external.leaves().values()
        if leaf.enabled
        for col in leaf.raw_columns()
        if col in raw.columns
    ]
    weighted_target = None
    if (
        temporal is not None
        and resolution != "hourly"
        and temporal.effective_target_aggregation == "load_weighted"
    ):
        if LOAD_COLUMN not in raw.columns:
            raise ValueError(
                "temporal.target_aggregation is load_weighted but the raw data "
                f"has no {LOAD_COLUMN!r} column — re-run `make ingest` with "
                "features.external.load.enabled: true."
            )
        weighted_target = (target_col, LOAD_COLUMN)
    value_cols = [target_col, *enabled_externals]
    if weighted_target is not None and LOAD_COLUMN not in value_cols:
        value_cols.append(LOAD_COLUMN)
    if "is_imputed" in raw.columns:
        value_cols.append("is_imputed")
    logger.info("Building the %s period frame (market time %s)", resolution, tz)
    rows = period_frame(
        raw[["timestamp", *value_cols]],
        resolution,
        tz,
        weighted_target=weighted_target,
    )

    _run_external(rows, raw, features.external, declared, resolution, tz)

    calendar = features.calendar
    if calendar.basic.enabled or calendar.holiday_adjacent.enabled:
        rows = _run_calendar(rows, features, declared, resolution)

    if features.weather.level.enabled:
        if not weather:
            raise ValueError(
                "features.weather.level is enabled but no weather data was "
                "supplied — load the weather cache in features.main() and "
                "pass it as `weather`."
            )
        rows = _run_weather(rows, features, weather, declared, resolution, tz)

    if features.forecast.enabled:
        if forecasts is None:
            raise ValueError(
                "features.forecast.* is enabled but no forecast inputs were "
                "supplied — load them in features.main() and pass `forecasts`."
            )
        _run_forecast(rows, features, forecasts, declared, tz)

    weight_lag_hours = (
        features.external.load.availability_lag_hours
        if weighted_target is not None
        else None
    )
    _run_target(
        rows, raw, features, target_col, declared, resolution, tz, weight_lag_hours
    )

    raw_values = [c for c in value_cols if c not in (target_col, "is_imputed")]
    rows = rows.drop(columns=raw_values)
    rows = rows[list(declared)]

    if drop_na:
        rows = _drop_nan_rows(rows)
    elif rows.isna().any().any():
        nan_cols = [c for c in rows.columns if rows[c].isna().any()]
        logger.info(
            "Keeping %d rows with NaN in %d column(s) (superset materialisation)",
            int(rows.isna().any(axis=1).sum()),
            len(nan_cols),
        )
        logger.debug("Columns with NaN: %s", nan_cols)

    schema = FeatureSchema(columns=declared)
    schema.assert_matches_dataframe(rows)
    return rows, schema


def main() -> None:
    """Orchestrate the feature engineering pipeline (superset output)."""
    cfg = load_config()
    # Configure the *package* logger by explicit name (never `__name__` —
    # under `python -m` that resolves to "__main__" and would bypass the
    # configured handlers; see MODULE_LOGGER_NAME above). Package scope so
    # every sibling module logger (calendar, lags, derivatives, ...)
    # inherits the handlers and level; leaf-scope would leave them
    # unconfigured (effective WARNING, INFO logs silently dropped).
    setup_logging(cfg.logging, logger_name="src.features")
    raw_path = Path(cfg.data.raw_path) / "entsoe_prices.csv"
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
                df["timestamp"].min(),
                df["timestamp"].max(),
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
            cfg, cfg.data.raw_path, df["timestamp"].min(), df["timestamp"].max()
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
    df_clean = _drop_nan_rows(df)

    logger.info("Splitting into train/val/test")
    # A rolling split is anchored to the superset's newest complete day (the
    # full frame, so the union-dropna above cannot move it).
    split_data = resolve_split_for_frame(cfg.data, df)
    train, _, _ = train_val_test_split(df_clean, split_data)

    logger.info("Saving reference data")
    save_reference_data(train, reference_path)
    logger.info("Featurisation complete")


if __name__ == "__main__":
    main()
