"""features/main.py — Featurisation orchestration.

Orchestrates: load raw → resample → external alignment → calendar →
weather merge → weather derivative → target lag/rolling/derivative →
materialise superset →
split → save reference. The only place in the features package that knows
the run order.

Output: featurise writes **one feature superset** into
``data.superset_dir`` — ``features_{resolution}.parquet`` plus its
``FeatureSchema`` sidecar and manifest — covering every enabled feature
leaf with warm-up NaNs retained. Training and evaluation read that superset
and apply their own ``features.select`` subset; neither stage imports this
package. ``data.reference_path`` keeps the NaN-free train split as the
reference dataset for drift detection.

TODO: Stage 5 - drift detection against the reference dataset.

The feature config mirrors the feature families: each
``features.<area>.<leaf>`` has its own runner, which declares exactly the
family ``<area>.<leaf>``. ``enabled`` means "what the superset contains",
not "what this run uses": experimenting is a ``features.select`` edit plus
``make train``, and ``make featurise`` is only re-run when a leaf changes.

Two mechanisms beyond the runners:

- **External alignment** (``features.external.*``): every raw external
  column of an enabled leaf (``load_mw``, ``{source}_mw``,
  ``flow_{zone}_mw``) is replaced by ``{col}_lag{L}h`` — the value
  actually known at prediction time, ``L`` being the leaf's
  ``availability_lag_hours``. Raw columns of disabled leaves are dropped,
  so a current-hour value that does not exist at serving time never
  reaches the superset.
- **Column metadata registry**: each runner declares the columns it
  produced as ``ColumnSpec`` records (``src/common/schema.py``);
  ``build_features`` returns ``(df, FeatureSchema)`` and ``main()``
  saves the sidecar next to the superset parquet. Downstream consumers
  query the schema instead of parsing name patterns.

Structure: ``build_features`` keeps the explicit ``if enabled`` dispatch
in run order (order is load-bearing for the no-leakage guarantee — kept
visible, no registry). A runner applies its transformation(s) via
``_apply_step`` and then declares every column it added via
:func:`_declare_new_columns` — specs are derived from the actual column
diff, so a runner can never declare a column it failed to add (and the
final drift guard catches the inverse).
"""

import logging
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd

from src.common.logsetup import setup_logging
from src.common.schema import ColumnRole, ColumnSpec, FeatureSchema
from src.common.splits import get_split_masks
from src.common.superset import (
    SupersetPaths,
    build_manifest,
    superset_paths,
    write_manifest,
)
from src.config import load_config
from src.config.models import (
    LOAD_COLUMN,
    DataConfig,
    ExternalConfig,
    FeaturesConfig,
    PipelineConfig,
    TemporalConfig,
)
from src.features.calendar import (
    _get_holiday_dates,
    add_calendar_features,
    add_holiday_proximity_features,
    add_long_weekend_feature,
)
from src.features.derivatives import (
    add_derivative_features,
    add_derivative_features_for_columns,
)
from src.features.lags import add_lag_features, add_rolling_features
from src.features.naming import make_availability_lag_name
from src.features.resample import HOURS_PER_PERIOD, resample_frame
from src.ingestion.weather import (
    load_weather_cache,
    merge_weather,
    weather_feature_name,
)

# Stable module name (not `__name__` — under `python -m` it becomes
# `"__main__"` and would bypass the configured src logger).
MODULE_LOGGER_NAME = "src.features.main"
logger = logging.getLogger(MODULE_LOGGER_NAME)

# Bookkeeping columns with dedicated roles (declared by _base_specs, so
# block runners must never re-declare them).
_META_COLUMNS = frozenset({"timestamp", "is_imputed"})


def _apply_step(
    df: pd.DataFrame,
    label: str,
    fn: Callable[..., pd.DataFrame],
    *args: Any,
    **kwargs: Any,
) -> pd.DataFrame:
    """Run one feature-group step with uniform logging.

    Standard block mechanics for every group in ``build_features``:
    INFO-log the step label, apply ``fn``, DEBUG-log exactly the columns
    it added. Spec declaration happens in the block runner (via
    :func:`_declare_new_columns`), keeping this helper mechanics-only.

    Args:
        df: Input frame.
        label: Human-readable step description, INFO-logged before running.
        fn: Pure transformation applied to ``df``.
        *args: Extra positional arguments forwarded to ``fn``.
        **kwargs: Extra keyword arguments forwarded to ``fn``.

    Returns:
        The transformed DataFrame.
    """
    logger.info("Adding %s", label)
    before = set(df.columns)
    df = fn(df, *args, **kwargs)
    logger.debug("Added %s: %s", label, sorted(set(df.columns) - before))
    return df


def _declare_new_columns(
    df: pd.DataFrame,
    declared: dict[str, ColumnSpec],
    family: str,
    description: str,
    **extra: Any,
) -> list[ColumnSpec]:
    """Declare specs for the frame's not-yet-declared columns.

    The spec-declaration primitive: after a block runner applied its
    transformation, this declares every column the block added (columns
    already in ``declared`` — base, meta, or earlier blocks — are
    skipped and left untouched). Because declaration is driven by the
    actual frame contents, a block can never declare a column it failed
    to add; the final drift guard in ``build_features`` catches the
    inverse (added-but-undeclared is impossible by construction,
    dropped-but-still-declared is popped by the runner).

    Args:
        df: The frame *after* the block ran.
        declared: The running name→spec registry (mutated: new columns
            are added).
        family: Registered feature family of the new columns
            (``common/families.py``); availability follows from it.
        description: Human-readable description for the new columns.
        **extra: Extra ``ColumnSpec`` fields (e.g.
            ``availability_lag_hours``, ``derived_from``).

    Returns:
        The specs declared by this call (also added to ``declared``).
    """
    new: list[ColumnSpec] = []
    for col in df.columns:
        if col in declared:
            continue
        spec = ColumnSpec(
            name=col,
            role=ColumnRole.FEATURE,
            family=family,
            dtype=str(df[col].dtype),
            description=description,
            **extra,
        )
        declared[col] = spec
        new.append(spec)
    return new


def align_availability(
    df: pd.DataFrame, raw_col: str, lag_periods: int, resolution: str = "hourly"
) -> pd.DataFrame:
    """Replace a raw external column with its availability-lagged form.

    Adds ``{raw_col}_lag{L}{suffix}`` = ``df[raw_col].shift(L)`` and **drops**
    ``raw_col``, so the current-hour value (unknown at prediction time)
    can never become a feature. The first ``L`` rows are NaN and are
    removed by the final ``dropna()`` in ``build_features``.

    No-leakage contract: the shift is past-only and the raw column is
    removed in the same step — pinned by
    ``tests/unit/features/test_availability.py``.

    Args:
        df: DataFrame containing ``raw_col``, sorted by ``timestamp``
            (the shift is order-dependent).
        raw_col: Raw external column name (e.g. ``load_mw``, ``wind_mw``).
        lag_periods: Publication lag in native periods (≥ 1) — hours at
            hourly resolution; see :func:`availability_lag_periods`.
        resolution: Temporal resolution (name suffix).

    Returns:
        The same DataFrame (mutated in place and returned) with the raw
        column replaced by the lagged one.

    Raises:
        ValueError: If ``lag_periods`` < 1 (via
            ``features.naming.make_availability_lag_name``).
    """
    lagged_col = make_availability_lag_name(raw_col, lag_periods, resolution)
    df[lagged_col] = df[raw_col].shift(lag_periods)
    return df.drop(columns=[raw_col])


def availability_lag_periods(lag_hours: int, resolution: str) -> int:
    """Convert an hour-denominated publication lag to native periods.

    Rounded **up**: a value published 1h late is not known for the period
    that contains that hour, so at daily resolution it lags a whole day.
    Lagging happens after resampling (never before — that would let
    same-period hours leak into a daily feature).

    Args:
        lag_hours: Publication lag in hours (an external leaf's
            ``availability_lag_hours``).
        resolution: Temporal resolution of the frame.

    Returns:
        ``ceil(lag_hours / hours_per_period)`` (≥ 1 for lag_hours ≥ 1).
    """
    return math.ceil(lag_hours / HOURS_PER_PERIOD[resolution])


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
        data: ``DataConfig`` with the ``train_end`` and ``val_end``
            boundaries.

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
# Base-column declaration
# ---------------------------------------------------------------------------


def _possible_raw_externals(external: ExternalConfig) -> set[str]:
    """Every raw external column any external leaf could align."""
    return {
        col
        for leaf in external.leaves().values()
        for col in leaf.possible_raw_columns()
    }


def _base_specs(
    df: pd.DataFrame, target_col: str, external: ExternalConfig
) -> dict[str, ColumnSpec]:
    """Declare the non-engineered columns present after ingest.

    Raw external columns (``load_mw``, ``{source}_mw``, ``flow_{zone}_mw``)
    are left undeclared: the external block aligns them (enabled leaf) or
    drops them (disabled leaf) before any other block runs.

    Args:
        df: The frame *before* any feature block ran (base columns only).
        target_col: Name of the target column.
        external: The external feature area (defines the raw vocabulary).

    Returns:
        The initial name→spec registry: ``timestamp`` (identifier), the
        target, and ``is_imputed`` (meta, when present).

    Raises:
        ValueError: If the frame has a column that is neither a base column
            nor a known raw external column — an ingest-contract violation
            that would otherwise reach the superset undeclared.
    """
    declared: dict[str, ColumnSpec] = {}
    raw_externals = _possible_raw_externals(external)
    unknown: list[str] = []
    for col in df.columns:
        if col == "timestamp":
            declared[col] = ColumnSpec(
                name=col,
                role=ColumnRole.IDENTIFIER,
                family="base",
                dtype="datetime64[ns, UTC]",
            )
        elif col == target_col:
            declared[col] = ColumnSpec(
                name=col, role=ColumnRole.TARGET, family="target"
            )
        elif col == "is_imputed":
            declared[col] = ColumnSpec(
                name=col, role=ColumnRole.META, family="meta", dtype="bool"
            )
        elif col not in raw_externals:
            unknown.append(col)
    if unknown:
        raise ValueError(
            f"Raw data has unknown column(s) {sorted(unknown)} — expected only "
            f"timestamp, {target_col}, is_imputed and the raw external columns "
            f"{sorted(raw_externals)}. Fix the ingest output."
        )
    return declared


def _run_resample(
    df: pd.DataFrame, temporal: TemporalConfig, target_col: str
) -> pd.DataFrame:
    """Resampling (step 0) — aggregate to ``temporal.resolution``.

    Daily/weekly aggregate numeric columns by mean and ``is_imputed`` by an
    any-hour rule; with ``temporal.target_aggregation: load_weighted`` the
    target is weighted by the raw ``load_mw`` (still unlagged here — the
    external step runs next). Resampling adds no columns, so it declares
    nothing.

    Raises:
        ValueError: If the target is load-weighted but ``load_mw`` is absent.
    """
    aggregation = temporal.effective_target_aggregation
    weighted_target = None
    if aggregation == "load_weighted":
        if LOAD_COLUMN not in df.columns:
            raise ValueError(
                "temporal.target_aggregation is load_weighted but the raw data "
                f"has no {LOAD_COLUMN!r} column — re-run `make ingest` with "
                "features.external.load.enabled: true."
            )
        weighted_target = (target_col, LOAD_COLUMN)
    return _apply_step(
        df,
        f"resampling to {temporal.resolution} (target: {aggregation})",
        lambda d: resample_frame(
            d,
            temporal.resolution,
            date_col="timestamp",
            weighted_target=weighted_target,
        ),
    )


# ---------------------------------------------------------------------------
# Block runners (one per feature leaf, in build_features run order)
# ---------------------------------------------------------------------------


def _run_external(
    df: pd.DataFrame,
    external: ExternalConfig,
    declared: dict[str, ColumnSpec],
    resolution: str,
) -> pd.DataFrame:
    """External leaves (families ``external.load|generation|cross_border``).

    For each enabled leaf, every configured raw column is replaced by
    ``{col}_lag{L}{suffix}`` — the value known at prediction time — with the
    leaf's ``availability_lag_hours`` converted to native periods (rounded
    up). Raw columns of a disabled leaf, or not configured on an enabled
    one, are dropped: a raw external never reaches the superset unlagged.

    Raises:
        ValueError: If an enabled leaf's configured raw column is missing
            from the raw data (the ingest did not acquire it).
    """
    hours_per_period = HOURS_PER_PERIOD[resolution]
    for name, leaf in external.leaves().items():
        family = f"external.{name}"
        wanted = set(leaf.raw_columns()) if leaf.enabled else set()
        missing = sorted(wanted - set(df.columns))
        if missing:
            raise ValueError(
                f"features.{family} is enabled but the raw data has no "
                f"{missing} — re-run `make ingest` with this leaf enabled."
            )
        for raw_col in leaf.possible_raw_columns():
            if raw_col not in df.columns:
                continue
            if raw_col not in wanted:
                logger.debug("%s: dropping raw %s (not enabled)", family, raw_col)
                df = df.drop(columns=[raw_col])
                continue
            lag_periods = availability_lag_periods(
                leaf.availability_lag_hours, resolution
            )
            effective_hours = lag_periods * hours_per_period
            lagged_col = make_availability_lag_name(raw_col, lag_periods, resolution)
            df = _apply_step(
                df,
                f"{family}: align {raw_col} (lag {leaf.availability_lag_hours}h "
                f"-> {lag_periods} {resolution} period(s))",
                align_availability,
                raw_col,
                lag_periods,
                resolution,
            )
            declared[lagged_col] = ColumnSpec(
                name=lagged_col,
                role=ColumnRole.FEATURE,
                family=family,
                dtype="float64",
                availability_lag_hours=effective_hours,
                derived_from=[raw_col],
                description=(
                    f"{raw_col} as known {effective_hours}h before the row "
                    "timestamp (real-time publication lag)"
                ),
            )
    return df


#: Calendar columns that carry no information at a given resolution (daily
#: bins have no hour; weekly bins all start on Monday, so day-of-week,
#: workday and the Monday's long-weekend flag say nothing about the week).
_CALENDAR_DROPPED_AT: dict[str, frozenset[str]] = {
    "hourly": frozenset(),
    "daily": frozenset({"hour"}),
    "weekly": frozenset({"hour", "day_of_week", "is_workday", "is_long_weekend"}),
}


def _drop_constant_calendar_columns(
    df: pd.DataFrame,
    declared: dict[str, ColumnSpec],
    resolution: str,
    leaf: str,
) -> pd.DataFrame:
    """Drop calendar columns with no information at ``resolution``."""
    constant = sorted(_CALENDAR_DROPPED_AT[resolution] & set(df.columns))
    if constant:
        logger.debug("%s: dropping %s at %s", leaf, constant, resolution)
        df = df.drop(columns=constant)
        for name in constant:
            declared.pop(name, None)
    return df


def _run_calendar_basic(
    df: pd.DataFrame,
    declared: dict[str, ColumnSpec],
    holidays: pd.DatetimeIndex,
    resolution: str,
) -> pd.DataFrame:
    """Calendar leaf ``calendar.basic``.

    Drops the columns that are constant at the resolution
    (``_CALENDAR_DROPPED_AT``). Fields come from UTC timestamps — a
    documented limitation, see ``features/calendar.py``.
    """
    df = _apply_step(
        df, "calendar features", lambda d: add_calendar_features(d, holidays)
    )
    _declare_new_columns(df, declared, "calendar.basic", "calendar/holiday feature")
    return _drop_constant_calendar_columns(df, declared, resolution, "calendar.basic")


def _run_calendar_holiday_adjacent(
    df: pd.DataFrame,
    declared: dict[str, ColumnSpec],
    holidays: pd.DatetimeIndex,
    resolution: str,
) -> pd.DataFrame:
    """Calendar leaf ``calendar.holiday_adjacent``.

    Distance to the nearest holidays and ``is_long_weekend`` (a run of >= 3
    days off, bridge days included — see ``features.calendar``).
    """
    df = _apply_step(
        df,
        "holiday proximity features",
        lambda d: add_holiday_proximity_features(d, holidays),
    )
    df = _apply_step(
        df, "long-weekend flag", lambda d: add_long_weekend_feature(d, holidays)
    )
    _declare_new_columns(
        df, declared, "calendar.holiday_adjacent", "holiday-adjacent feature"
    )
    return _drop_constant_calendar_columns(
        df, declared, resolution, "calendar.holiday_adjacent"
    )


def _run_weather_level(
    df: pd.DataFrame,
    features: FeaturesConfig,
    weather: dict[str, pd.DataFrame],
    declared: dict[str, ColumnSpec],
    resolution: str,
) -> pd.DataFrame:
    """Weather leaf ``weather.level`` — one merge step per location.

    At daily/weekly resolution each per-location frame is resampled before
    the merge — weather is never merged at hourly then downsampled.
    """
    for location in features.weather.locations:
        if location not in weather:
            raise ValueError(
                f"features.weather.locations includes {location!r} but "
                "no weather frame was supplied for it — check the "
                "cache load in features.main()."
            )
        location_frame = weather[location]
        if resolution != "hourly":
            location_frame = resample_frame(
                location_frame, resolution, date_col="timestamp"
            )
        df = _apply_step(
            df,
            f"weather features for {location}",
            merge_weather,
            location_frame,
            location,
        )
        _declare_new_columns(
            df, declared, "weather.level", f"weather variable for {location}"
        )
    return df


def _run_weather_derivative(
    df: pd.DataFrame,
    features: FeaturesConfig,
    declared: dict[str, ColumnSpec],
) -> pd.DataFrame:
    """Weather leaf ``weather.derivative`` — smoothed derivatives of the
    level columns.

    One column per configured variable × location × order × window, named
    ``{location}__{variable}_diff_{n}_w{w}``. Runs after ``weather.level``
    (whose columns it differentiates), at the frame's resolution.

    Raises:
        ValueError: If a configured level column is missing from the frame.
    """
    weather = features.weather
    leaf = weather.derivative
    columns = [
        weather_feature_name(variable, location)
        for location in weather.locations
        for variable in leaf.variables
    ]
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(
            f"features.weather.derivative needs weather columns {missing}, "
            "which the weather.level merge did not produce — check that the "
            "weather cache holds these variables (re-run `make ingest`)."
        )
    df = _apply_step(
        df,
        f"weather derivative features (variables={leaf.variables}, "
        f"order={leaf.order}, smooth_windows={leaf.smooth_windows})",
        lambda d: add_derivative_features_for_columns(
            d, columns, order=leaf.order, smooth_windows=leaf.smooth_windows
        ),
    )
    _declare_new_columns(
        df, declared, "weather.derivative", "smoothed weather derivative"
    )
    return df


def _run_target_lag(
    df: pd.DataFrame,
    features: FeaturesConfig,
    target_col: str,
    declared: dict[str, ColumnSpec],
    resolution: str,
) -> pd.DataFrame:
    """Target leaf ``target.lag`` — periods in native steps, names carry the
    resolution suffix."""
    periods = features.target.lag.periods
    df = _apply_step(
        df,
        f"lag features for periods: {periods}",
        lambda d: add_lag_features(d, target_col, periods, resolution),
    )
    _declare_new_columns(df, declared, "target.lag", "target lag feature")
    return df


def _run_target_rolling(
    df: pd.DataFrame,
    features: FeaturesConfig,
    target_col: str,
    declared: dict[str, ColumnSpec],
    resolution: str,
) -> pd.DataFrame:
    """Target leaf ``target.rolling`` — trailing rolling mean/std over the
    known history (rows ``t-w … t-1``, never the row's own target)."""
    windows = features.target.rolling.windows
    df = _apply_step(
        df,
        f"rolling features for windows: {windows}",
        lambda d: add_rolling_features(d, target_col, windows, resolution),
    )
    _declare_new_columns(
        df, declared, "target.rolling", "trailing rolling statistic of the target"
    )
    return df


def _run_target_derivative(
    df: pd.DataFrame,
    features: FeaturesConfig,
    target_col: str,
    declared: dict[str, ColumnSpec],
) -> pd.DataFrame:
    """Target leaf ``target.derivative``.

    One column per ``(order, window)`` pair, named ``{target}_diff_{n}_w{w}``;
    the run book picks the variant via ``features.select`` (EXP-008/009).
    Computed on the target shifted by ``TARGET_ORIGIN_OFFSET``, so a row
    never sees its own target.
    """
    order = features.target.derivative.order
    smooth_windows = features.target.derivative.smooth_windows
    df = _apply_step(
        df,
        f"derivative features (order={order}, smooth_windows={smooth_windows})",
        lambda d: add_derivative_features(
            d, target_col, order=order, smooth_windows=smooth_windows
        ),
    )
    _declare_new_columns(
        df, declared, "target.derivative", "smoothed target derivative"
    )
    return df


def _drop_nan_rows(
    df: pd.DataFrame, features: FeaturesConfig, resolution: str = "hourly"
) -> pd.DataFrame:
    """Drop NaN rows from lag/derivative creation; fail on an empty result.

    Raises:
        ValueError: If every row is dropped (e.g. the longest configured
            lag period exceeds the available history) — with an
            actionable hint when target lags are enabled.
    """
    before = len(df)
    df = df.dropna().reset_index(drop=True)
    dropped = before - len(df)
    if dropped > 0:
        logger.info(
            "Dropped %d rows with NaN from lag/derivative creation", dropped
        )
    if df.empty:
        lag = features.target.lag
        longest_lag = max(lag.periods) if lag.enabled else None
        hint = (
            f" The longest configured lag period is {longest_lag} "
            f"{resolution} period(s), which "
            "exceeds the available history — shorten "
            "features.target.lag.periods or provide more raw data."
            if longest_lag is not None
            else ""
        )
        raise ValueError(
            "Feature engineering produced an empty DataFrame "
            f"(dropped all {before} rows as NaN from lag/derivative "
            f"creation).{hint}"
        )
    return df


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def build_features(
    df: pd.DataFrame,
    features: FeaturesConfig,
    target_col: str,
    temporal: TemporalConfig | None = None,
    weather: dict[str, pd.DataFrame] | None = None,
    drop_na: bool = True,
) -> tuple[pd.DataFrame, FeatureSchema]:
    """Apply every enabled feature leaf to the full frame (pre-split).

    Pure transformation (no I/O): sorts by ``timestamp`` and applies each
    enabled leaf in run order. The caller splits the returned frame into
    train/val/test.

    Run order (load-bearing for the no-leakage guarantee — kept visible,
    no registry):

    1. **resampling** (step 0): resample to ``temporal.resolution``
    2. **external leaves**: raw externals → ``{col}_lag{L}h`` (or dropped)
    3. calendar leaves (with resolution guard)
    4. weather merge (fed resampled per-location frames)
    5. weather derivative (from the merged level columns)
    6. target lag, rolling and derivative leaves

    Lag/rolling/availability features are computed here on the **full
    frame before splitting** — see ``features.lags`` (module) and
    ``TestNoLeakageAcrossSplits``.

    Each runner declares the columns it produced under its leaf's family;
    the returned :class:`FeatureSchema` is the metadata counterpart of the
    frame (pinned equal to ``df.columns`` before return — drift fails fast).

    NaN policy is the caller's choice (``drop_na``). The default
    ``drop_na=True`` returns a NaN-free frame. The superset path passes
    ``drop_na=False`` and keeps warm-up NaNs on purpose: which rows are
    usable depends on the *selected* features, and that is only known at
    train time (see ``common.selection.drop_selected_nan_rows``).

    Args:
        df: Raw DataFrame with ``timestamp`` and ``target_col`` columns.
        features: ``FeaturesConfig``, the feature tree of leaves.
        target_col: Name of the target column to derive lags, rolling
            statistics, and derivatives from.
        temporal: Optional ``TemporalConfig`` (resolution/horizon/strategy).
            When supplied, resampling is applied as step 0 and calendar
            features honour the resolution guard. Defaults to hourly
            behaviour when ``None``.
        weather: Optional per-location weather frames (``timestamp`` +
            float variable columns), keyed by location name. Required
            when ``features.weather.level`` is enabled; the caller loads
            them from the cache (never the network).
        drop_na: Drop rows left NaN by lag/derivative creation at the
            series start. ``True`` (default) returns a NaN-free frame;
            ``False`` retains those rows for superset materialisation.

    Returns:
        A ``(df, schema)`` tuple: the featurised DataFrame (NaN-free when
        ``drop_na`` is true) and the :class:`FeatureSchema` describing its
        columns.

    Raises:
        ValueError: If the raw data has unknown columns or lacks a column an
            enabled external leaf needs, if weather is enabled but no
            weather data was supplied or a location is missing, if the
            schema and the frame disagree on columns, or — only when
            ``drop_na`` is true — if every row is dropped as NaN.
    """
    # Sort by timestamp to ensure correct lag computation
    df = df.sort_values("timestamp").reset_index(drop=True)
    declared = _base_specs(df, target_col, features.external)
    resolution = temporal.resolution if temporal is not None else "hourly"

    # Step 0: resampling — downstream blocks see the target-resolution frame.
    if temporal is not None and resolution != "hourly":
        df = _run_resample(df, temporal, target_col)

    # Raw externals first: aligned or dropped before any block declares
    # "every new column" — so they can never be declared unlagged.
    df = _run_external(df, features.external, declared, resolution)

    calendar = features.calendar
    if calendar.basic.enabled or calendar.holiday_adjacent.enabled:
        # One holiday calendar (data years padded ±1) shared by both leaves.
        holidays = _get_holiday_dates(df)
        if calendar.basic.enabled:
            df = _run_calendar_basic(df, declared, holidays, resolution)
        if calendar.holiday_adjacent.enabled:
            df = _run_calendar_holiday_adjacent(df, declared, holidays, resolution)

    if features.weather.level.enabled:
        if not weather:
            raise ValueError(
                "features.weather.level is enabled but no weather data was "
                "supplied — load the weather cache in features.main() and "
                "pass it as `weather`."
            )
        df = _run_weather_level(df, features, weather, declared, resolution)
        if features.weather.derivative.enabled:
            df = _run_weather_derivative(df, features, declared)

    target = features.target
    if target.lag.enabled:
        df = _run_target_lag(df, features, target_col, declared, resolution)
    if target.rolling.enabled:
        df = _run_target_rolling(df, features, target_col, declared, resolution)
    if target.derivative.enabled:
        df = _run_target_derivative(df, features, target_col, declared)

    # NaN policy is the caller's decision. The superset path keeps warm-up
    # NaNs (drop_na=False) so the usable row set can be decided later, per
    # selection; everything else wants the historical NaN-free frame.
    if drop_na:
        df = _drop_nan_rows(df, features, resolution)
    elif df.isna().any().any():
        nan_cols = [c for c in df.columns if df[c].isna().any()]
        logger.info(
            "Keeping %d rows with NaN (superset materialisation); columns: %s",
            int(df.isna().any(axis=1).sum()),
            nan_cols,
        )

    schema = FeatureSchema(columns=declared)
    # Drift guard: the declared schema must cover exactly the frame
    # columns — a block that drops a column without popping its
    # declaration (or otherwise diverges) fails here, not downstream.
    schema.assert_matches_dataframe(df)
    return df, schema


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

    logger.info("Engineering features (superset: all enabled leaves, NaNs kept)")
    df, schema = build_features(
        df,
        cfg.features,
        cfg.data.target_col,
        temporal=cfg.temporal,
        weather=weather,
        drop_na=False,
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
    df_clean = _drop_nan_rows(df, cfg.features)

    logger.info("Splitting into train/val/test")
    train, _, _ = train_val_test_split(df_clean, cfg.data)

    logger.info("Saving reference data")
    save_reference_data(train, reference_path)
    logger.info("Featurisation complete")


if __name__ == "__main__":
    main()
