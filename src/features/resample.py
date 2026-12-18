"""features/resample.py — The period frame: one row per target period.

The superset has one row per target period of ``temporal.resolution``:

- **hourly**: one row per ``(delivery_date, slot)``, the 24 normalised local
  hours of every delivery day (``common.clock.slot_frame``);
- **daily**: one row per local delivery day;
- **weekly**: one row per delivery week, Monday to Sunday in local time.

Every row carries ``delivery_date`` — the first delivery date of its period
(the Monday of a week), which defines the period's origin — and ``slot`` (the
local hour at hourly resolution, ``0`` otherwise). Daily and weekly periods
aggregate the 24 slots of their delivery days: numeric columns by mean,
booleans by ``any``; a week not fully inside the data is dropped. The target
can instead be load-weighted (``temporal.target_aggregation``): each
hour's price weighted by its actual load, the closest available stand-in for
a volume-weighted price — ENTSO-E publishes no PL day-ahead volume.
"""

from __future__ import annotations

import pandas as pd

from src.common.clock import day_start_utc, delivery_week, slot_frame
from src.common.columns import DELIVERY_DATE_COL, SLOT_COL, TIMESTAMP_COL

RESOLUTIONS: tuple[str, ...] = ("hourly", "daily", "weekly")


def period_frame(
    df: pd.DataFrame,
    resolution: str,
    tz: str,
    *,
    weighted_target: tuple[str, str] | None = None,
) -> pd.DataFrame:
    """Build the period frame of an hourly UTC frame.

    Args:
        df: Hourly frame with a tz-aware UTC ``timestamp`` column and numeric
            or boolean value columns.
        resolution: ``"hourly"``, ``"daily"`` or ``"weekly"``.
        tz: Market timezone.
        weighted_target: Optional ``(target_col, weight_col)`` for daily/weekly:
            the target is ``sum(target * weight) / sum(weight)`` over the slots
            where both are present (NaN without such a slot or with zero total
            weight). Every other column is still the mean.

    Returns:
        Frame sorted by period with ``timestamp`` (UTC start of the period),
        ``delivery_date`` (first delivery date of the period), ``slot``, the
        value columns and ``is_dst_filled``.

    Raises:
        ValueError: If ``resolution`` is unknown.
    """
    if resolution not in RESOLUTIONS:
        raise ValueError(
            f"temporal.resolution must be one of {list(RESOLUTIONS)}, "
            f"got {resolution!r}"
        )
    slots = slot_frame(df, tz)
    if resolution == "hourly":
        return slots

    dates = pd.DatetimeIndex(slots[DELIVERY_DATE_COL])
    keys = dates if resolution == "daily" else delivery_week(dates)
    value_cols = [
        c
        for c in slots.columns
        if c not in (TIMESTAMP_COL, DELIVERY_DATE_COL, SLOT_COL)
    ]
    bool_cols = [c for c in value_cols if pd.api.types.is_bool_dtype(slots[c])]
    num_cols = [c for c in value_cols if c not in bool_cols]
    grouped = slots.groupby(keys)
    out = grouped[num_cols].mean()
    for col in bool_cols:
        out[col] = grouped[col].any()
    if weighted_target is not None:
        target_col, weight_col = weighted_target
        valid = slots[target_col].notna() & slots[weight_col].notna()
        weight = slots[weight_col].where(valid)
        numerator = (slots[target_col] * weight).groupby(keys).sum(min_count=1)
        denominator = weight.groupby(keys).sum(min_count=1)
        out[target_col] = numerator / denominator.where(denominator > 0)
    if resolution == "weekly":
        # A week cut by the data window would aggregate fewer days.
        complete = grouped[DELIVERY_DATE_COL].nunique() == 7
        out = out[complete]
    out.index.name = DELIVERY_DATE_COL
    out = out.reset_index()
    out.insert(0, TIMESTAMP_COL, day_start_utc(out[DELIVERY_DATE_COL], tz))
    out.insert(2, SLOT_COL, 0)
    return out.sort_values(DELIVERY_DATE_COL).reset_index(drop=True)
