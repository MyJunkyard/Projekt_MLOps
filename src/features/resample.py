"""
features/resample.py — Temporal resolution resampling (Workstream 1).

Resamples the raw feature frame to the configured temporal resolution
(hourly / daily / weekly). Hourly is the identity; daily/weekly aggregate
numeric columns by mean and ``is_imputed`` by an any-hour rule.
"""

from __future__ import annotations

import pandas as pd


def resample_frame(
    df: pd.DataFrame,
    resolution: str,
    target_col: str,
    date_col: str = "timestamp",
) -> pd.DataFrame:
    """Resample ``df`` to the given temporal resolution.

    ``hourly`` returns the input untouched (byte-identical).
    ``daily``/``weekly`` aggregate numeric columns by mean over the
    resolution period; ``is_imputed`` uses an any-hour rule (a period is
    flagged imputed if any hour in it was imputed).

    Args:
        df: DataFrame with a tz-aware UTC ``date_col`` column and numeric
            feature columns.
        resolution: One of ``"hourly"``, ``"daily"``, ``"weekly"``.
        target_col: Name of the target column (aggregated like other
            numerics at daily/weekly).
        date_col: Name of the timestamp column (default ``"timestamp"``).

    Returns:
        A DataFrame with a sorted, tz-aware UTC ``date_col`` column at the
        target resolution.

    Raises:
        ValueError: If ``resolution`` is not one of the supported values.
    """
    if resolution == "hourly":
        return df

    if resolution not in ("daily", "weekly"):
        raise ValueError(
            "temporal.resolution must be 'hourly', 'daily' or 'weekly', "
            f"got {resolution!r}"
        )

    freq = {"daily": "D", "weekly": "W"}[resolution]

    # Work on a copy indexed by timestamp for resampling.
    indexed = df.set_index(date_col).sort_index()

    numeric_cols = indexed.select_dtypes(include="number").columns.tolist()

    # is_imputed: any-hour rule (period flagged if any hour was imputed).
    # Boolean columns are not included by select_dtypes("number"), so check
    # is_imputed separately.
    if "is_imputed" in indexed.columns:
        is_imputed_resampled = indexed["is_imputed"].resample(freq).max()
    else:
        is_imputed_resampled = None

    # Numeric columns (including the target): mean over the period.
    resampled = indexed[numeric_cols].resample(freq).mean()

    if is_imputed_resampled is not None:
        resampled["is_imputed"] = is_imputed_resampled

    # Re-assert sorted, tz-aware UTC index (project convention: UTC
    # end-to-end, no DST handling).
    resampled.index = resampled.index.tz_convert("UTC")
    resampled = resampled.sort_index()

    return resampled.reset_index()


def vwap(df: pd.DataFrame, price_col: str, volume_col: str) -> pd.Series:
    """Volume-weighted average price helper.

    Documented but **not wired**: the plan names VWAP as the alternative
    daily target aggregator; ``mean`` remains the default. This helper
    lives here for when a future experiment opts in.

    Args:
        df: DataFrame with price and volume columns.
        price_col: Name of the price column.
        volume_col: Name of the volume column.

    Returns:
        Per-row VWAP contribution series (price * volume / total_volume).
    """
    volume = df[volume_col]
    total = volume.sum()
    if total == 0:
        return pd.Series(index=df.index, dtype="float64")
    return df[price_col] * volume / total
