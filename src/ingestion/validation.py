"""ingestion/validation.py — Schema checks, grid reindexing, and gap filling.

Raw data is always validated and gap-filled on the native **hourly** grid,
whatever ``temporal.resolution`` says: aggregation to daily/weekly happens
only in featurise step 0 (``features.resample``). Gap
thresholds and ``data.max_gap_periods`` therefore count hours.

Plausibility: load and generation must be non-negative. Prices are not
range-checked. The SDAC harmonised max/min clearing prices move automatically
(ACER Decision 02/2026, Annex I, Art. 4: the max rises by 500 EUR/MWh and the
min falls by 100 EUR/MWh after repeated spikes past 70% of the limit), so no
fixed bound holds over the data history, and a "plausible" band would reject
real extremes (2022 crisis peaks, negative-price hours).
"""

import logging
from collections.abc import Sequence

import pandas as pd

from src.common.columns import IS_IMPUTED_COL, TIMESTAMP_COL
from src.config.models import SIGNED_FLOW_PREFIX, DataConfig

MODULE_LOGGER_NAME = "src.ingestion.validation"
logger = logging.getLogger(MODULE_LOGGER_NAME)

#: Native period of the raw ENTSO-E / weather data.
RAW_PERIOD = pd.Timedelta(hours=1)
RAW_FREQ = "h"


def validate_schema(df: pd.DataFrame, target_col: str = "price_eur_mwh") -> bool:
    """Validate that the DataFrame has the expected schema.

    Required DataFrame contract:
        - ``timestamp``: datetime column, no nulls, monotonically
          increasing, no duplicates.
        - ``target_col``: numeric column, no nulls.

    Checks:
    - timestamp column exists and is datetime
    - the target column exists and is numeric
    - No nulls in either column
    - Timestamps are monotonically increasing
    - No duplicate timestamps

    Args:
        df: DataFrame to validate (contract above).
        target_col: Name of the target column (``data.target_col``).

    Returns:
        True if all checks pass.

    Raises:
        ValueError: If any schema check fails.
    """
    # Column existence
    if TIMESTAMP_COL not in df.columns:
        logger.error("Schema check failed: missing column timestamp")
        raise ValueError("Missing required column: timestamp")
    if target_col not in df.columns:
        logger.error("Schema check failed: missing column %s", target_col)
        raise ValueError(f"Missing required column: {target_col}")

    # Column types
    if not pd.api.types.is_datetime64_any_dtype(df[TIMESTAMP_COL]):
        logger.error(
            "Schema check failed: timestamp dtype is %s (expected datetime)",
            df[TIMESTAMP_COL].dtype,
        )
        raise ValueError("timestamp column must be datetime type")

    if not pd.api.types.is_numeric_dtype(df[target_col]):
        logger.error(
            "Schema check failed: %s dtype is %s (expected numeric)",
            target_col,
            df[target_col].dtype,
        )
        raise ValueError(f"{target_col} column must be numeric type")

    # Null checks
    if df[TIMESTAMP_COL].isnull().any():
        logger.error(
            "Schema check failed: %d null timestamp value(s)",
            int(df[TIMESTAMP_COL].isnull().sum()),
        )
        raise ValueError("timestamp column contains null values")
    if df[target_col].isnull().any():
        logger.error(
            "Schema check failed: %d null %s value(s)",
            int(df[target_col].isnull().sum()),
            target_col,
        )
        raise ValueError(f"{target_col} column contains null values")

    # Monotonically increasing timestamps
    if not df[TIMESTAMP_COL].is_monotonic_increasing:
        logger.error("Schema check failed: timestamps not monotonically increasing")
        raise ValueError("timestamps are not monotonically increasing")

    # Duplicate timestamps
    if df[TIMESTAMP_COL].duplicated().any():
        logger.error(
            "Schema check failed: %d duplicate timestamp(s)",
            int(df[TIMESTAMP_COL].duplicated().sum()),
        )
        raise ValueError("duplicate timestamps found")

    logger.debug("Schema check passed (%d rows)", len(df))
    return True


def validate_entsoe_data(df: pd.DataFrame, data: DataConfig) -> bool:
    """Validate raw ENTSO-E data: schema, timezone, gaps, plausibility.

    Required DataFrame contract:
        - ``timestamp``: tz-aware UTC datetime column, no duplicates, hourly.
        - ``data.target_col``: numeric column.
        - ``*_mw`` columns (``load_mw``, generation ``{source}_mw``,
          cross-border ``flow_{zone}_mw``): numeric when present; NaNs
          allowed (gaps are handled by ``fill_gaps``).

    Checks:
    - Required columns present (timestamp, target)
    - Every ``*_mw`` column is numeric; all but the signed cross-border
      ``flow_*_mw`` net imports are non-negative (ignoring NaN)
    - Timestamp is tz-aware UTC
    - No duplicate timestamps
    - Gaps larger than ``data.max_gap_periods`` hours are *warned* about,
      not raised on — ``fill_gaps`` is responsible for them.

    Args:
        df: DataFrame to validate (contract above).
        data: ``DataConfig``; ``target_col`` names the price column and
            ``max_gap_periods`` sets the gap threshold in **hours** (raw data
            is always hourly; resampling happens in featurise).

    Returns:
        True if all checks pass.

    Raises:
        ValueError: If any validation check fails.
    """
    target_col = data.target_col
    # Column existence
    if TIMESTAMP_COL not in df.columns:
        logger.error("ENTSO-E validation failed: missing column timestamp")
        raise ValueError("Missing required column: timestamp")
    if target_col not in df.columns:
        logger.error("ENTSO-E validation failed: missing column %s", target_col)
        raise ValueError(f"Missing required column: {target_col}")
    if not pd.api.types.is_numeric_dtype(df[target_col]):
        logger.error(
            "ENTSO-E validation failed: %s dtype is %s (expected numeric)",
            target_col,
            df[target_col].dtype,
        )
        raise ValueError(f"{target_col} column must be numeric type")

    # Physical quantities: numeric; load and generation are non-negative,
    # cross-border net imports are signed (negative = export). NaNs are
    # allowed here — gaps are handled by the gap-filling stage.
    for col in [c for c in df.columns if c.endswith("_mw")]:
        if not pd.api.types.is_numeric_dtype(df[col]):
            logger.error(
                "ENTSO-E validation failed: %s dtype is %s (expected numeric)",
                col,
                df[col].dtype,
            )
            raise ValueError(f"{col} column must be numeric type")
        if col.startswith(SIGNED_FLOW_PREFIX):
            continue
        n_negative = int((df[col] < 0).sum())
        if n_negative:
            logger.error(
                "ENTSO-E validation failed: %d negative value(s) in %s",
                n_negative,
                col,
            )
            raise ValueError(f"{col} has {n_negative} negative value(s)")

    # TODO: Data validation - cross-check ingested prices (and load/generation)
    # against an independent source, if one can be found (e.g. the TGE/PSE
    # publications for PL), to catch unit, currency and parsing errors. Prices
    # are not range-checked because the SDAC clearing-price limits move
    # automatically (see the module docstring).

    # Timezone check
    if df[TIMESTAMP_COL].dt.tz is None:
        logger.error("ENTSO-E validation failed: timestamp column is tz-naive")
        raise ValueError("timestamp column must be timezone-aware (UTC)")
    if str(df[TIMESTAMP_COL].dt.tz) != "UTC":
        logger.error(
            "ENTSO-E validation failed: timestamp tz is %s (expected UTC)",
            df[TIMESTAMP_COL].dt.tz,
        )
        raise ValueError("timestamp column must be in UTC timezone")

    # Duplicate timestamps
    if df[TIMESTAMP_COL].duplicated().any():
        logger.error(
            "ENTSO-E validation failed: %d duplicate timestamp(s)",
            int(df[TIMESTAMP_COL].duplicated().sum()),
        )
        raise ValueError("duplicate timestamps found in ENTSO-E data")

    time_diffs = df[TIMESTAMP_COL].sort_values().diff().dropna()
    max_gap = time_diffs.max() if len(time_diffs) > 0 else pd.Timedelta(0)
    # A gap of k missing hours appears as a timestamp diff of (k+1) hours.
    # Warn on gaps that fill_gaps will NOT impute: k > max_gap_periods, i.e.
    # diff > (max_gap_periods + 1) hours — consistent with fill_gaps.
    gap_threshold = (data.max_gap_periods + 1) * RAW_PERIOD
    gap_count = int((time_diffs > gap_threshold).sum())
    if gap_count > 0:
        logger.warning(
            "Found %d gap(s) larger than %d hour(s) in ENTSO-E data. "
            "Maximum gap: %s. These will be handled by the gap-filling stage; "
            "check the manifest for imputation stats.",
            gap_count,
            data.max_gap_periods,
            max_gap,
        )

    logger.debug("ENTSO-E validation passed (%d rows, max gap %s)", len(df), max_gap)
    return True


def reindex_to_grid(df: pd.DataFrame, freq: str = "h") -> pd.DataFrame:
    """Reindex a DataFrame to a complete, regular time grid.

    Builds a continuous grid from the min to max timestamp at the given
    frequency and reindexes the data onto it, inserting NaN rows for any
    missing periods. This is the foundation for gap detection and
    imputation: after reindexing, a gap of ``k`` missing periods appears as
    ``k`` consecutive NaN rows.

    Args:
        df: DataFrame with a tz-aware UTC ``timestamp`` column and at
            least one data column.
        freq: Pandas frequency string for the grid (e.g. ``"h"``, ``"D"``).

    Returns:
        A DataFrame reindexed to a complete regular grid, with the same
        columns as the input. Missing periods are filled with NaN.
    """
    df = df.sort_values(TIMESTAMP_COL).reset_index(drop=True)

    # Build complete grid from min to max timestamp
    full_range = pd.date_range(
        start=df[TIMESTAMP_COL].min(),
        end=df[TIMESTAMP_COL].max(),
        freq=freq,
        tz="UTC",
    )

    # Reindex to fill missing periods
    df_indexed = df.set_index(TIMESTAMP_COL)
    df_reindexed = df_indexed.reindex(full_range)
    df_reindexed = df_reindexed.reset_index().rename(columns={"index": TIMESTAMP_COL})

    return df_reindexed


def unpublished_mask(df: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Cells of ``columns`` before each column's first value (not published).

    A series that the source starts publishing later than the window start
    (ENTSO-E Solar for PL from 2020-04-10) is unknown there, but that is not
    a gap of the data: it must neither turn neighbouring short gaps into a
    long run nor remove the rows for runs that do not use the series. The
    NaNs stay; training drops rows per selected feature.

    Args:
        df: Frame with the columns (row order = time order).
        columns: Columns to check; names missing from ``df`` are ignored.

    Returns:
        A boolean frame shaped like ``df[data columns]``: True where the cell
        lies before its column's first non-NaN value. An all-NaN column is
        not exempt (it is no later start, it is missing).
    """
    mask = pd.DataFrame(False, index=df.index, columns=df.columns)
    for column in columns:
        if column not in df.columns:
            continue
        has_value = df[column].notna()
        if has_value.any():
            mask[column] = ~has_value.cummax()
    return mask


def fill_gaps(
    df: pd.DataFrame,
    max_gap_periods: int = 2,
    fill_method: str = "ffill",
    freq: str = "h",
    add_is_imputed_flag: bool = True,
    late_start_cols: Sequence[str] = (),
    never_fill: Sequence[str] = (),
) -> tuple[pd.DataFrame, dict]:
    """Impute short gaps by reindexing to a grid and filling only short runs.

    Gaps of any size are never forward-filled blindly:

    1. The data is reindexed to a complete grid of the given frequency.
    2. Contiguous runs of missing values are identified.
    3. Only runs of at most ``max_gap_periods`` periods are imputed using the
       configured ``fill_method``. Longer runs remain NaN (they are dropped
       downstream, never silently filled with stale values).
    4. If ``add_is_imputed_flag``, an ``is_imputed`` boolean column is added
       marking which rows were fabricated by imputation. This makes the
       imputed-vs-real distinction visible and auditable downstream.

    ``fill_method`` is pluggable so the imputation strategy can be swapped
    (e.g. ``"ffill"`` vs ``"interpolate"``) without changing the callers.
    This matters for later time-derivative features, where linear
    interpolation of a smooth signal is more principled than carrying the
    last value forward.

    Args:
        df: DataFrame with a tz-aware UTC ``timestamp`` column and at
            least one data column (e.g. ``price_eur_mwh``, ``load_mw``).
        max_gap_periods: Maximum number of consecutive missing periods to impute.
        fill_method: Imputation strategy. Supports ``"ffill"`` (forward-fill)
            and ``"interpolate"`` (linear interpolation). Extensible to any
            pandas ``fillna``/``interpolate`` keyword.
        freq: Frequency of the grid used to detect gaps (``"h"`` for hourly).
        add_is_imputed_flag: Whether to add the ``is_imputed`` column.
        late_start_cols: Columns whose NaNs before their first value are
            "not published yet" (:func:`unpublished_mask`): those cells are
            no gap, are left NaN and are not counted as unfilled.
        never_fill: Columns never imputed (the target); their NaNs stay.

    Returns:
        A tuple ``(df, stats)`` where ``df`` has short gaps imputed and longer
        gaps left as NaN (plus an ``is_imputed`` boolean column when
        ``add_is_imputed_flag`` is true), and ``stats`` is a dict with keys
        ``n_imputed``, ``n_unfilled``, ``max_gap_periods``, ``fill_method``,
        and ``freq`` for recording in the manifest.
    """
    if fill_method not in {"ffill", "interpolate"}:
        logger.error("Unsupported fill_method %r", fill_method)
        raise ValueError(
            f"Unsupported fill_method: {fill_method!r}. "
            f"Supported: 'ffill', 'interpolate'."
        )

    df = df.sort_values(TIMESTAMP_COL).reset_index(drop=True)
    df = reindex_to_grid(df, freq=freq)

    data_cols = [c for c in df.columns if c != TIMESTAMP_COL]
    if not data_cols:
        logger.error("Gap fill failed: DataFrame has no data columns")
        raise ValueError("DataFrame has no data columns to fill")

    # Boolean mask of rows that are missing data (any data column is NaN,
    # except cells of a series not published yet)
    late = unpublished_mask(df, late_start_cols)[data_cols]
    missing_mask = (df[data_cols].isna() & ~late).any(axis=1)
    # Identify contiguous runs of missing rows
    run_ids = (missing_mask & ~missing_mask.shift(fill_value=False)).cumsum()
    # Length of each contiguous missing run, broadcast to every row in the run
    run_lengths = missing_mask.groupby(run_ids).transform("sum")

    # Only runs that are short enough are eligible for imputation. Filling is
    # applied to the whole frame (so isolated NaN rows see their non-NaN
    # neighbours), then rows in long runs are blanked back out to NaN.
    fillable = missing_mask & (run_lengths <= max_gap_periods)

    if fill_method == "ffill":
        filled = df.ffill()
    else:  # interpolate
        filled = df.interpolate(method="linear")

    for col in data_cols:
        if col in never_fill:
            continue
        col_missing = df[col].isna()
        # Keep the filled value only where we are allowed to impute;
        # non-fillable missing rows (long gaps) revert to NaN.
        df[col] = filled[col].where(~col_missing | fillable)

    # A row counts as imputed if it was fillable AND actually received a value
    # (e.g. leading NaN rows have nothing to forward-fill from).
    gaps = df[data_cols].isna() & ~late
    imputed_mask = fillable & ~gaps.any(axis=1)
    n_imputed = int(imputed_mask.sum())

    # Rows still NaN after imputation are the "long gaps" we refuse to fill
    n_unfilled = int(gaps.any(axis=1).sum())
    n_unpublished = int(late.any(axis=1).sum())
    if n_unpublished > 0:
        logger.info(
            "%d row(s) precede the first value of a late-starting series "
            "(%s) — left NaN, not a gap",
            n_unpublished,
            ", ".join(c for c in late_start_cols if c in late and late[c].any()),
        )

    if n_imputed > 0:
        logger.info(
            "Imputed %d row(s) using %s (max_gap_periods=%d)",
            n_imputed,
            fill_method,
            max_gap_periods,
        )
    if n_unfilled > 0:
        logger.warning(
            "%d row(s) in gaps longer than max_gap_periods=%d were not imputed "
            "and remain as NaN (to be dropped downstream).",
            n_unfilled,
            max_gap_periods,
        )

    if add_is_imputed_flag:
        df[IS_IMPUTED_COL] = imputed_mask

    stats = {
        "n_imputed": n_imputed,
        "n_unfilled": n_unfilled,
        "n_unpublished": n_unpublished,
        "max_gap_periods": max_gap_periods,
        "fill_method": fill_method,
        "freq": freq,
    }
    return df, stats


def forward_fill_gaps(df: pd.DataFrame, max_gap_periods: int = 2) -> pd.DataFrame:
    """Forward-fill short gaps; a thin wrapper around ``fill_gaps``.

    Forward-fills gaps up to ``max_gap_periods``; longer gaps remain as NaN.
    For callers that only need the filled DataFrame. ``fill_gaps`` also
    returns imputation statistics and supports pluggable fill methods.

    Args:
        df: DataFrame with a ``timestamp`` column and at least one data column.
        max_gap_periods: Maximum gap size (in periods) to forward-fill.

    Returns:
        A DataFrame with short gaps forward-filled. Longer gaps remain as NaN.
    """
    filled, _ = fill_gaps(
        df,
        max_gap_periods=max_gap_periods,
        fill_method="ffill",
        add_is_imputed_flag=False,
    )
    return filled
