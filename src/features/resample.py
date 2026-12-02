"""features/resample.py — Temporal resolution resampling.

Resamples the raw (always hourly) feature frame to the configured temporal
resolution (hourly / daily / weekly). Hourly is the identity; daily/weekly
aggregate numeric columns by mean and ``is_imputed`` by an any-hour rule.

Bins are UTC periods (project convention: UTC end-to-end). Daily bins are
UTC days labelled at 00:00. Weekly bins are ISO weeks — Monday 00:00 to
Monday 00:00 — labelled by their **Monday** (``W-MON``, left-closed,
left-labelled); pandas' default ``"W"`` would label each week by its Sunday,
making ``day_of_week`` constant 6 and ``is_workday`` always false.
"""

from __future__ import annotations

import pandas as pd

#: Hours in one period of each temporal resolution (availability lags and
#: other hour-denominated settings convert through this).
HOURS_PER_PERIOD: dict[str, int] = {"hourly": 1, "daily": 24, "weekly": 168}

#: pandas resample rule + bin options per non-hourly resolution.
_RESAMPLE_RULES: dict[str, tuple[str, dict[str, str]]] = {
    "daily": ("D", {}),
    "weekly": ("W-MON", {"closed": "left", "label": "left"}),
}


def resample_frame(
    df: pd.DataFrame,
    resolution: str,
    date_col: str = "timestamp",
) -> pd.DataFrame:
    """Resample ``df`` to the given temporal resolution.

    ``hourly`` returns the input untouched (byte-identical).
    ``daily``/``weekly`` aggregate numeric columns (target included) by mean
    over the resolution period; ``is_imputed`` uses an any-hour rule (a
    period is flagged imputed if any hour in it was imputed).

    Args:
        df: DataFrame with a tz-aware UTC ``date_col`` column and numeric
            feature columns, at hourly resolution.
        resolution: One of ``"hourly"``, ``"daily"``, ``"weekly"``.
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

    freq, bin_options = _RESAMPLE_RULES[resolution]

    # Work on a copy indexed by timestamp for resampling.
    indexed = df.set_index(date_col).sort_index()

    numeric_cols = indexed.select_dtypes(include="number").columns.tolist()

    # is_imputed: any-hour rule (period flagged if any hour was imputed).
    # Boolean columns are not included by select_dtypes("number"), so check
    # is_imputed separately.
    if "is_imputed" in indexed.columns:
        is_imputed_resampled = (
            indexed["is_imputed"].resample(freq, **bin_options).max()
        )
    else:
        is_imputed_resampled = None

    # Numeric columns (including the target): mean over the period.
    resampled = indexed[numeric_cols].resample(freq, **bin_options).mean()

    if is_imputed_resampled is not None:
        resampled["is_imputed"] = is_imputed_resampled

    # Re-assert sorted, tz-aware UTC index (project convention: UTC
    # end-to-end, no DST handling).
    resampled.index = resampled.index.tz_convert("UTC")
    resampled = resampled.sort_index()

    return resampled.reset_index()


def vwap(df: pd.DataFrame, price_col: str, volume_col: str) -> pd.Series:
    """Volume-weighted average price helper.

    Not wired into the pipeline: ``mean`` is the daily target aggregator.

    TODO: wire VWAP in as an opt-in alternative daily target aggregator.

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
