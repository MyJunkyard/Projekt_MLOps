"""features/main.py — Featurisation orchestration.

Orchestrates: load raw → calendar/holiday features → availability
alignment → weather merge → lag/rolling features → derivative features
→ materialise superset → split → save reference. The only place in the
features package that knows the run order.

Output: featurise writes **one feature superset** into
``data.superset_dir`` — ``features_{resolution}.parquet`` plus its
``FeatureSchema`` sidecar and manifest — covering every enabled
feature block with warm-up NaNs retained. Training and evaluation read that
superset and apply their own ``features.select`` subset; neither stage
imports this package. ``data.reference_path`` keeps the NaN-free train split
as the reference dataset for drift detection.

TODO: Stage 5 - drift detection against the reference dataset.

The ``enabled`` flags therefore mean "what the superset contains", not "what
this run uses": experimenting is a ``features.select`` edit plus
``make train``, and ``make featurise`` is only re-run when a feature block
itself changes.

Two mechanisms beyond the block runners:

- **Availability alignment** (``features.availability_lags``): every
  configured raw external column (``load_mw``, ``{source}_mw``) is
  replaced by ``{col}_lag{L}h`` — the value actually known at
  prediction time. Actual load and generation are published with a
  ~1h real-time lag; merging the raw current-hour value would leak
  information that does not exist at serving time. The raw columns
  never reach the superset.
- **Column metadata registry**: each block runner declares the columns
  it produced as ``ColumnSpec`` records (``src/common/schema.py``);
  ``build_features`` returns ``(df, FeatureSchema)`` and ``main()``
  saves the sidecar next to the superset parquet. Downstream consumers
  query the schema instead of parsing name patterns.

Structure: ``build_features`` keeps the explicit ``if enabled`` dispatch
in run order (order is load-bearing for the no-leakage guarantee — kept
visible, no registry) and delegates each group to a ``_run_*`` block
runner. A runner applies its transformation(s) via ``_apply_step`` and
then declares every column it added via :func:`_declare_new_columns` —
specs are derived from the actual column diff, so a block can never
declare a column it failed to add (and the final drift guard catches
the inverse).
"""

import logging
import math
from collections.abc import Callable, Sequence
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
    DataConfig,
    FeaturesConfig,
    PipelineConfig,
    TemporalConfig,
)
from src.features.calendar import (
    _get_holiday_dates,
    add_calendar_features,
    add_holiday_proximity_features,
)
from src.features.derivatives import add_derivative_features
from src.features.lags import add_lag_features, add_rolling_features
from src.features.naming import make_availability_lag_name
from src.features.resample import HOURS_PER_PERIOD, resample_frame
from src.ingestion.weather import load_weather_cache, merge_weather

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
    group: str,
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
        group: Feature family label for the new columns.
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
            group=group,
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
        lag_hours: Publication lag in hours (``features.availability_lags``).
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
        (explicitly normalized via ``pd.to_datetime(..., utc=True)``) and
        the remaining columns as written by ingest.
    """
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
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


def _base_specs(df: pd.DataFrame, target_col: str) -> dict[str, ColumnSpec]:
    """Declare the non-engineered columns present after ingest.

    Args:
        df: The frame *before* any feature block ran (base columns only).
        target_col: Name of the target column.

    Returns:
        The initial name→spec registry: ``timestamp`` (identifier), the
        target, ``is_imputed`` (meta, when present), and every remaining
        raw external column (feature, group ``external``).
    """
    declared: dict[str, ColumnSpec] = {}
    for col in df.columns:
        if col == "timestamp":
            declared[col] = ColumnSpec(
                name=col,
                role=ColumnRole.IDENTIFIER,
                group="base",
                dtype="datetime64[ns, UTC]",
            )
        elif col == target_col:
            declared[col] = ColumnSpec(
                name=col, role=ColumnRole.TARGET, group="base"
            )
        elif col == "is_imputed":
            declared[col] = ColumnSpec(
                name=col, role=ColumnRole.META, group="imputation", dtype="bool"
            )
        else:
            declared[col] = ColumnSpec(
                name=col,
                role=ColumnRole.FEATURE,
                group="external",
                description="raw external column from ingest",
            )
    return declared


def _run_resample(
    df: pd.DataFrame,
    features: FeaturesConfig,
    temporal: TemporalConfig,
    target_col: str,
    declared: dict[str, ColumnSpec],
) -> pd.DataFrame:
    """Resampling block (step 0) — resample to ``temporal.resolution``.

    Hourly is the identity; daily/weekly aggregate numeric columns by mean
    and ``is_imputed`` by an any-hour rule. The resampled frame is declared
    so the schema/drift guard covers resampled columns.
    """
    df = _apply_step(
        df,
        f"resampling to {temporal.resolution}",
        lambda d: resample_frame(d, temporal.resolution, date_col="timestamp"),
    )
    _declare_new_columns(
        df, declared, "resample", "resampled feature column"
    )
    return df


# ---------------------------------------------------------------------------
# Block runners (one per feature group, in build_features run order)
# ---------------------------------------------------------------------------


#: Calendar columns that carry no information at a given resolution (daily
#: bins have no hour; weekly bins all start on Monday, so day-of-week and
#: workday are constant).
_CALENDAR_DROPPED_AT: dict[str, frozenset[str]] = {
    "hourly": frozenset(),
    "daily": frozenset({"hour"}),
    "weekly": frozenset({"hour", "day_of_week", "is_workday"}),
}


def _run_calendar(
    df: pd.DataFrame,
    declared: dict[str, ColumnSpec],
    temporal: TemporalConfig | None = None,
    include: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Calendar + holiday-proximity block (group ``calendar``).

    Computes every calendar feature, then keeps only those listed in
    ``include`` (``features.calendar.include``; ``None`` keeps all) that are
    meaningful at the resolution (see ``_CALENDAR_DROPPED_AT``). Calendar
    fields are derived from UTC timestamps — a documented limitation, see
    ``features/calendar.py``.
    """
    # Build the holiday calendar once for the data's year range (padded
    # by one year on each side) and share it across all holiday features
    holidays = _get_holiday_dates(df)
    df = _apply_step(
        df, "calendar features", lambda d: add_calendar_features(d, holidays)
    )
    _declare_new_columns(df, declared, "calendar", "calendar/holiday feature")
    df = _apply_step(
        df,
        "holiday proximity features",
        lambda d: add_holiday_proximity_features(d, holidays),
    )
    _declare_new_columns(
        df, declared, "calendar", "holiday proximity feature"
    )

    resolution = temporal.resolution if temporal is not None else "hourly"
    produced = [n for n, spec in declared.items() if spec.group == "calendar"]
    unwanted = [
        name
        for name in produced
        if (include is not None and name not in include)
        or name in _CALENDAR_DROPPED_AT[resolution]
    ]
    if unwanted:
        logger.debug("calendar: dropping %s (include/resolution)", unwanted)
        df = df.drop(columns=unwanted)
        for name in unwanted:
            declared.pop(name, None)
    return df


def _run_availability(
    df: pd.DataFrame,
    features: FeaturesConfig,
    declared: dict[str, ColumnSpec],
    temporal: TemporalConfig | None = None,
) -> pd.DataFrame:
    """Availability-alignment block (group ``availability_lag``).

    Replaces each configured raw external column with
    ``{col}_lag{L}{suffix}`` BEFORE the lag block, so target lags/rollings
    are computed on the aligned frame. The configured lag is in hours and is
    converted to native periods (rounded up) at daily/weekly resolution.
    Columns configured but absent from the frame (e.g. ``load_mw`` with
    ``include_load: false``, generation sources not downloaded) are skipped
    with a DEBUG log.
    """
    resolution = temporal.resolution if temporal is not None else "hourly"
    for raw_col in sorted(features.availability_lags):
        lag_hours = features.availability_lags[raw_col]
        lag_periods = availability_lag_periods(lag_hours, resolution)
        effective_hours = lag_periods * HOURS_PER_PERIOD[resolution]
        if raw_col not in df.columns:
            logger.debug(
                "availability_lags: %s not present in frame — skipping",
                raw_col,
            )
            continue
        lagged_col = make_availability_lag_name(raw_col, lag_periods, resolution)
        df = _apply_step(
            df,
            f"availability alignment for {raw_col} (lag {lag_hours}h -> "
            f"{lag_periods} {resolution} period(s))",
            align_availability,
            raw_col,
            lag_periods,
            resolution,
        )
        # The raw column no longer exists — its base declaration must go,
        # or the final drift guard would flag a declared-but-absent column.
        declared.pop(raw_col, None)
        declared[lagged_col] = ColumnSpec(
            name=lagged_col,
            role=ColumnRole.FEATURE,
            group="availability_lag",
            dtype="float64",
            availability_lag_hours=effective_hours,
            derived_from=[raw_col],
            description=(
                f"{raw_col} as known {effective_hours}h before the row "
                "timestamp (real-time publication lag)"
            ),
        )
    return df


def _run_weather(
    df: pd.DataFrame,
    features: FeaturesConfig,
    weather: dict[str, pd.DataFrame],
    declared: dict[str, ColumnSpec],
    temporal: TemporalConfig | None = None,
) -> pd.DataFrame:
    """Weather-merge block (group ``weather``), one step per location.

    When ``temporal`` is set and resolution is not ``hourly``, each
    per-location weather frame is resampled to the target resolution before
    merge — weather is never merged at hourly then downsampled.
    """
    for location in features.weather.locations:
        if location not in weather:
            raise ValueError(
                f"features.weather.locations includes {location!r} but "
                "no weather frame was supplied for it — check the "
                "cache load in features.main()."
            )
        location_frame = weather[location]
        if temporal is not None and temporal.resolution != "hourly":
            location_frame = resample_frame(
                location_frame, temporal.resolution, date_col="timestamp"
            )
        df = _apply_step(
            df,
            f"weather features for {location}",
            merge_weather,
            location_frame,
            location,
        )
        _declare_new_columns(
            df, declared, "weather", f"weather variable for {location}"
        )
    return df


def _run_lags(
    df: pd.DataFrame,
    features: FeaturesConfig,
    target_col: str,
    declared: dict[str, ColumnSpec],
    resolution: str = "hourly",
) -> pd.DataFrame:
    """Target lag + rolling block (groups ``lag`` / ``rolling``).

    Periods/windows are native steps; names carry the resolution suffix.
    """
    periods = features.lags.periods
    windows = features.lags.rolling_windows
    df = _apply_step(
        df,
        f"lag features for periods: {periods}",
        lambda d: add_lag_features(d, target_col, periods, resolution),
    )
    _declare_new_columns(df, declared, "lag", "target lag feature")
    df = _apply_step(
        df,
        f"rolling features for windows: {windows}",
        lambda d: add_rolling_features(d, target_col, windows, resolution),
    )
    _declare_new_columns(
        df, declared, "rolling", "trailing rolling statistic of the target"
    )
    return df


def _run_derivatives(
    df: pd.DataFrame,
    features: FeaturesConfig,
    target_col: str,
    declared: dict[str, ColumnSpec],
) -> pd.DataFrame:
    """Derivative block (group ``derivative``).

    One column per ``(order, window)`` pair, named ``{target}_diff_{n}_w{w}``;
    the run book picks the variant via ``features.select`` (EXP-008/009).
    """
    order = features.derivatives.order
    smooth_windows = features.derivatives.smooth_windows
    df = _apply_step(
        df,
        f"derivative features (order={order}, smooth_windows={smooth_windows})",
        lambda d: add_derivative_features(
            d, target_col, order=order, smooth_windows=smooth_windows
        ),
    )
    _declare_new_columns(df, declared, "derivative", "smoothed target derivative")
    return df


def _drop_nan_rows(
    df: pd.DataFrame, features: FeaturesConfig, resolution: str = "hourly"
) -> pd.DataFrame:
    """Drop NaN rows from lag/derivative creation; fail on an empty result.

    Raises:
        ValueError: If every row is dropped (e.g. the longest configured
            lag period exceeds the available history) — with an
            actionable hint when lags are enabled.
    """
    before = len(df)
    df = df.dropna().reset_index(drop=True)
    dropped = before - len(df)
    if dropped > 0:
        logger.info(
            "Dropped %d rows with NaN from lag/derivative creation", dropped
        )
    if df.empty:
        longest_lag = max(features.lags.periods) if features.lags.enabled else None
        hint = (
            f" The longest configured lag period is {longest_lag} "
            f"{resolution} period(s), which "
            "exceeds the available history — shorten "
            "features.lags.periods or provide more raw data."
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
    """Apply all enabled feature groups to the full frame (pre-split).

    Pure transformation (no I/O): sorts by ``timestamp`` and applies each
    enabled feature group in run order. The caller splits the returned frame
    into train/val/test.

    Run order (load-bearing for the no-leakage guarantee — kept visible,
    no registry):

    1. **resampling** (step 0): resample to ``temporal.resolution``
    2. calendar/holiday features (with resolution guard)
    3. **availability alignment**: raw externals → ``{col}_lag{L}h``
    4. weather merge (fed resampled per-location frames)
    5. target lag + rolling features
    6. derivative features

    Lag/rolling/availability features are computed here on the **full
    frame before splitting** — see ``features.lags`` and
    ``TestNoLeakageAcrossSplits``.

    Each block runner declares the columns it produced; the returned
    :class:`FeatureSchema` is the metadata counterpart of the frame
    (pinned equal to ``df.columns`` before return — drift fails fast).

    NaN policy is the caller's choice (``drop_na``). The default
    ``drop_na=True`` returns a NaN-free frame. The superset path passes
    ``drop_na=False`` and keeps warm-up NaNs on purpose: which rows are
    usable depends on the *selected* features, and that is only known at
    train time (see ``common.selection.drop_selected_nan_rows``).

    Args:
        df: Raw DataFrame with ``timestamp`` and ``target_col`` columns.
        features: ``FeaturesConfig`` with the per-group toggles/settings.
        target_col: Name of the target column to derive lags, rolling
            statistics, and derivatives from.
        temporal: Optional ``TemporalConfig`` (resolution/horizon/strategy).
            When supplied, resampling is applied as step 0 and calendar
            features honour the resolution guard. Defaults to hourly
            behaviour when ``None``.
        weather: Optional per-location weather frames (``timestamp`` +
            float variable columns), keyed by location name. Required
            when ``features.weather.enabled`` is true; the caller loads
            them from the cache (never the network).
        drop_na: Drop rows left NaN by lag/derivative creation at the
            series start. ``True`` (default) returns a NaN-free frame;
            ``False`` retains those rows for superset materialisation.

    Returns:
        A ``(df, schema)`` tuple: the featurised DataFrame (NaN-free when
        ``drop_na`` is true) and the :class:`FeatureSchema` describing its
        columns.

    Raises:
        ValueError: If ``features.weather.enabled`` is true but no
            weather data was supplied, if a configured location is
            missing from ``weather``, if the schema and the frame
            disagree on columns, or — only when ``drop_na`` is true — if
            every row is dropped as NaN (e.g. the longest configured lag
            period exceeds the available history).
    """
    # Sort by timestamp to ensure correct lag computation
    df = df.sort_values("timestamp").reset_index(drop=True)
    declared = _base_specs(df, target_col)

    # Step 0: resampling — before calendar so downstream blocks see
    # the target-resolution frame. Hourly is the identity.
    if temporal is not None and temporal.resolution != "hourly":
        df = _run_resample(df, features, temporal, target_col, declared)

    resolution = temporal.resolution if temporal is not None else "hourly"

    if features.calendar.enabled:
        df = _run_calendar(df, declared, temporal, features.calendar.include)

    if features.availability_lags:
        df = _run_availability(df, features, declared, temporal)

    if features.weather.enabled:
        if not weather:
            raise ValueError(
                "features.weather.enabled is true but no weather data was "
                "supplied — load the weather cache in features.main() and "
                "pass it as `weather`."
            )
        df = _run_weather(df, features, weather, declared, temporal)

    if features.lags.enabled:
        df = _run_lags(df, features, target_col, declared, resolution)

    if features.derivatives.enabled:
        df = _run_derivatives(df, features, target_col, declared)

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
    if cfg.features.weather.enabled:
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

    logger.info("Engineering features (superset: all enabled blocks, NaNs kept)")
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
