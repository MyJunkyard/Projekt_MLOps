"""features/resample.py — Temporal resolution resampling.

Resamples the raw (always hourly) feature frame to the configured temporal
resolution (hourly / daily / weekly). Hourly is the identity; daily/weekly
aggregate numeric columns by mean and ``is_imputed`` by an any-hour rule.
The target can instead be load-weighted (``temporal.target_aggregation``):
each hour's price weighted by its actual load, the closest available
stand-in for a volume-weighted price — ENTSO-E publishes no PL day-ahead
volume.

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
    *,
    weighted_target: tuple[str, str] | None = None,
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
        weighted_target: Optional ``(target_col, weight_col)``. The target is
            then aggregated as ``sum(target * weight) / sum(weight)`` over the
            hours where both are present; a period with no such hour (or zero
            total weight) gets NaN. Every other column is still the mean,
            the weight column included.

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

    if weighted_target is not None:
        target_col, weight_col = weighted_target
        resampled[target_col] = _weighted_mean(
            indexed[target_col], indexed[weight_col], freq, bin_options
        )

    if is_imputed_resampled is not None:
        resampled["is_imputed"] = is_imputed_resampled

    # Re-assert sorted, tz-aware UTC index (project convention: UTC
    # end-to-end, no DST handling).
    resampled.index = resampled.index.tz_convert("UTC")
    resampled = resampled.sort_index()

    return resampled.reset_index()


def _weighted_mean(
    values: pd.Series,
    weights: pd.Series,
    freq: str,
    bin_options: dict[str, str],
) -> pd.Series:
    """Per-period ``sum(values * weights) / sum(weights)`` over hours where
    both are present; NaN for a period without such hours or weight."""
    valid = values.notna() & weights.notna()
    weight = weights.where(valid)
    numerator = (values * weight).resample(freq, **bin_options).sum(min_count=1)
    denominator = weight.resample(freq, **bin_options).sum(min_count=1)
    return numerator / denominator.where(denominator > 0)
