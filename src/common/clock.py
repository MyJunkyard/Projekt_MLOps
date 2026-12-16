"""common/clock.py — The market clock: delivery days, slots and the forecast origin.

Timestamps are stored as tz-aware UTC everywhere. The day-ahead market works in
the bidding zone's local time, so this module derives the market keys from them:

- **Delivery date** ``D``: the local calendar day a price is delivered on. Its
  periods run from 00:00 to 24:00 local time (23 or 25 hours on DST days).
- **Slot**: the local hour of the day, ``0..23``.
- **Origin** of ``D``: gate closure of the day-ahead auction, 12:00 local on
  ``D - 1``. Every feature of ``D`` is computed from what is known then.
- **Cutoff** of ``D``: the start of the latest period whose actual value is
  published by the origin, given a publication delay.

:func:`slot_frame` turns an hourly UTC frame into exactly 24 slots per
delivery day. On the spring DST day (local 02:00 does not exist) slot 2 is the
midpoint of slots 1 and 3; on the autumn day (02:00 occurs twice) slot 2 is the
mean of the two hours.

Delivery dates are represented as tz-naive ``datetime64`` midnights, which
compare directly with ``pd.Timestamp(date)``.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.common.columns import (
    DELIVERY_DATE_COL,
    DST_FILLED_COL,
    IS_IMPUTED_COL,
    SLOT_COL,
    TIMESTAMP_COL,
)

MODULE_LOGGER_NAME = "src.common.clock"
logger = logging.getLogger(MODULE_LOGGER_NAME)

#: Local hour of day-ahead gate closure on ``D - 1`` (SDAC: 12:00 CET/CEST).
ORIGIN_LOCAL_HOUR = 12

#: Slots per normalised delivery day.
SLOTS_PER_DAY = 24

#: The local hour that is missing (spring) or repeated (autumn) on DST days.
DST_SLOT = 2

#: One hour and one day, for timestamp arithmetic.
ONE_HOUR = pd.Timedelta(hours=1)
ONE_DAY = pd.Timedelta(days=1)


def market_tz(zone: str) -> str:
    """Return the IANA timezone of an ENTSO-E bidding zone.

    Args:
        zone: Bidding-zone code, e.g. ``"PL"``.

    Returns:
        The IANA timezone name, e.g. ``"Europe/Warsaw"``.

    Raises:
        ValueError: If the zone is not a known ENTSO-E Area code.
    """
    from entsoe.mappings import Area

    code = zone.strip().upper()
    try:
        return str(Area[code].tz)
    except KeyError:
        logger.error("unknown bidding zone %r: no market timezone", zone)
        raise ValueError(
            f"unknown bidding zone {zone!r}: not an ENTSO-E Area code"
        ) from None


def _as_utc_index(timestamps: pd.Series | pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Return the timestamps as a UTC ``DatetimeIndex`` (naive input = UTC)."""
    index = pd.DatetimeIndex(timestamps)
    if index.tz is None:
        return index.tz_localize("UTC")
    return index.tz_convert("UTC")


def delivery_dates(
    timestamps: pd.Series | pd.DatetimeIndex, tz: str
) -> pd.DatetimeIndex:
    """Return the local delivery date of every UTC timestamp.

    Args:
        timestamps: Period start times (tz-aware; naive values are read as UTC).
        tz: Market timezone (see :func:`market_tz`).

    Returns:
        Tz-naive midnights of the local delivery dates, aligned with the input.
    """
    local = _as_utc_index(timestamps).tz_convert(tz)
    return local.tz_localize(None).normalize()


def slots(timestamps: pd.Series | pd.DatetimeIndex, tz: str) -> np.ndarray:
    """Return the local hour (``0..23``) of every UTC timestamp.

    Args:
        timestamps: Period start times (tz-aware; naive values are read as UTC).
        tz: Market timezone.

    Returns:
        Integer array of local hours, aligned with the input.
    """
    return np.asarray(_as_utc_index(timestamps).tz_convert(tz).hour, dtype=np.int64)


def _local_to_utc(local_naive: pd.DatetimeIndex, tz: str) -> pd.DatetimeIndex:
    """Localise naive local times that are never ambiguous (00:00, 12:00)."""
    return local_naive.tz_localize(tz).tz_convert("UTC")


def day_start_utc(dates: pd.DatetimeIndex | pd.Series, tz: str) -> pd.DatetimeIndex:
    """Return 00:00 local of each delivery date, in UTC.

    Args:
        dates: Delivery dates (anything ``pd.DatetimeIndex`` accepts).
        tz: Market timezone.

    Returns:
        UTC timestamps of the local day starts.
    """
    return _local_to_utc(pd.DatetimeIndex(dates).normalize(), tz)


def origin_utc(dates: pd.DatetimeIndex | pd.Series, tz: str) -> pd.DatetimeIndex:
    """Return the forecast origin of each delivery date: 12:00 local on ``D - 1``.

    Args:
        dates: Delivery dates.
        tz: Market timezone.

    Returns:
        UTC timestamps of the origins.
    """
    local = (
        pd.DatetimeIndex(dates).normalize()
        - ONE_DAY
        + pd.Timedelta(hours=ORIGIN_LOCAL_HOUR)
    )
    return _local_to_utc(local, tz)


def cutoff_utc(
    dates: pd.DatetimeIndex | pd.Series, tz: str, publication_lag_hours: int
) -> pd.DatetimeIndex:
    """Return the start of the latest hourly period known at each origin.

    A period starting at ``s`` ends at ``s + 1h`` and is published
    ``publication_lag_hours`` later; it is known when that is at or before the
    origin. With a 1-hour delay the cutoff is 10:00 local on ``D - 1``.

    Args:
        dates: Delivery dates.
        tz: Market timezone.
        publication_lag_hours: Delay between the end of a period and the
            publication of its value (>= 0).

    Returns:
        UTC period starts.

    Raises:
        ValueError: If ``publication_lag_hours`` is negative.
    """
    if publication_lag_hours < 0:
        raise ValueError(
            f"publication_lag_hours must be >= 0, got {publication_lag_hours}"
        )
    origins = origin_utc(dates, tz)
    return origins - ONE_HOUR - pd.Timedelta(hours=publication_lag_hours)


def cutoff_slot(publication_lag_hours: int) -> int:
    """Return the last slot of ``D - 1`` whose value is known at the origin of ``D``.

    The cutoff is a fixed local hour (gate closure is at a fixed local time),
    so it does not depend on the date or on DST.

    Args:
        publication_lag_hours: Publication delay in hours (>= 0).

    Returns:
        The local hour of the cutoff period (10 for a 1-hour delay); negative
        when no period of ``D - 1`` is known.
    """
    return ORIGIN_LOCAL_HOUR - 1 - publication_lag_hours


#: Days in one period of each resolution (the step of same-slot lags).
DAYS_PER_PERIOD: dict[str, int] = {"hourly": 1, "daily": 1, "weekly": 7}


def fresh_lag(
    resolution: str, slot: np.ndarray | int, publication_lag_hours: int | None
) -> np.ndarray:
    """Return the smallest period lag of a same-slot value known at the origin.

    Prices of ``D - 1`` are all known at the origin of ``D``, so the target
    (``publication_lag_hours=None``) always has lag 1. An actual measurement of
    period ``P - 1`` is known only when it ends before the cutoff: at hourly
    resolution that holds for slots up to :func:`cutoff_slot`, otherwise the
    freshest value is ``P - 2``. A daily or weekly period ``P - 1`` ends after
    the cutoff, so it is never complete.

    Args:
        resolution: ``"hourly"``, ``"daily"`` or ``"weekly"``.
        slot: Local hour(s) of the target period (ignored unless hourly).
        publication_lag_hours: Publication delay of the measurement, or
            ``None`` for the price itself.

    Returns:
        Integer array of lags in periods (1 or 2), shaped like ``slot``.
    """
    slots_arr = np.asarray(slot)
    if publication_lag_hours is None:
        return np.ones_like(slots_arr, dtype=np.int64)
    if resolution != "hourly":
        return np.full_like(slots_arr, 2, dtype=np.int64)
    known = slots_arr <= cutoff_slot(publication_lag_hours)
    return np.where(known, 1, 2).astype(np.int64)


def delivery_week(dates: pd.DatetimeIndex | pd.Series) -> pd.DatetimeIndex:
    """Return the Monday that starts the delivery week of each date.

    Args:
        dates: Delivery dates.

    Returns:
        Tz-naive Monday midnights, aligned with the input.
    """
    index = pd.DatetimeIndex(dates).normalize()
    return index - pd.to_timedelta(index.dayofweek, unit="D")


def slot_frame(df: pd.DataFrame, tz: str) -> pd.DataFrame:
    """Normalise an hourly UTC frame to exactly 24 slots per delivery day.

    Rows are grouped by ``(delivery_date, slot)``: numeric columns take the
    mean (the two autumn 02:00 hours collapse into one slot), boolean columns
    take ``any`` (so ``is_imputed`` is OR-ed), and ``timestamp`` keeps the first
    hour. Every delivery day present in ``df`` is completed to 24 slots:

    - The spring slot 2 (no such local hour) is the midpoint of slots 1 and 3,
      its ``timestamp`` is slot 1 + 30 minutes, and it is flagged in
      ``is_dst_filled`` (and in ``is_imputed`` when that column exists).
    - Any other missing slot gets its real timestamp and NaN values.

    Args:
        df: Frame with a tz-aware UTC ``timestamp`` column at hourly resolution
            and numeric or boolean value columns.
        tz: Market timezone.

    Returns:
        Frame sorted by ``(delivery_date, slot)`` with columns ``timestamp``,
        ``delivery_date``, ``slot``, the value columns and ``is_dst_filled``.

    Raises:
        ValueError: If ``timestamp`` is missing or a value column is neither
            numeric nor boolean.
    """
    if TIMESTAMP_COL not in df.columns:
        raise ValueError("slot_frame needs a 'timestamp' column")
    value_cols = [c for c in df.columns if c != TIMESTAMP_COL]
    bool_cols = [c for c in value_cols if pd.api.types.is_bool_dtype(df[c])]
    num_cols = [
        c
        for c in value_cols
        if c not in bool_cols and pd.api.types.is_numeric_dtype(df[c])
    ]
    other = sorted(set(value_cols) - set(bool_cols) - set(num_cols))
    if other:
        logger.error("slot_frame: non-numeric value columns %s", other)
        raise ValueError(f"slot_frame: columns {other} are neither numeric nor bool")

    work = df.sort_values(TIMESTAMP_COL).copy()
    work[DELIVERY_DATE_COL] = delivery_dates(work[TIMESTAMP_COL], tz)
    work[SLOT_COL] = slots(work[TIMESTAMP_COL], tz)
    aggregations: dict[str, str] = {TIMESTAMP_COL: "first"}
    aggregations.update(dict.fromkeys(num_cols, "mean"))
    aggregations.update(dict.fromkeys(bool_cols, "any"))
    grouped = work.groupby([DELIVERY_DATE_COL, SLOT_COL], sort=True).agg(aggregations)

    days = grouped.index.get_level_values(DELIVERY_DATE_COL).unique()
    full_index = pd.MultiIndex.from_product(
        [days, range(SLOTS_PER_DAY)], names=[DELIVERY_DATE_COL, SLOT_COL]
    )
    out = grouped.reindex(full_index)
    missing = out[TIMESTAMP_COL].isna().to_numpy()

    local_naive = pd.DatetimeIndex(
        full_index.get_level_values(DELIVERY_DATE_COL)
    ) + pd.to_timedelta(full_index.get_level_values(SLOT_COL), unit="h")
    expected = local_naive.tz_localize(
        tz, nonexistent="NaT", ambiguous=np.ones(len(local_naive), dtype=bool)
    ).tz_convert("UTC")
    nonexistent = np.asarray(expected.isna())
    dst_filled = missing & nonexistent

    timestamps = pd.Series(out[TIMESTAMP_COL].to_numpy(), index=out.index)
    fill_gaps = missing & ~nonexistent
    timestamps[fill_gaps] = expected[fill_gaps]
    if dst_filled.any():
        before = out[num_cols].shift(1)
        after = out[num_cols].shift(-1)
        midpoint = (before + after) / 2.0
        out.loc[dst_filled, num_cols] = midpoint.loc[dst_filled].to_numpy()
        prev_ts = pd.Series(timestamps.to_numpy()).shift(1)
        timestamps[dst_filled] = (
            prev_ts[dst_filled].to_numpy() + pd.Timedelta(minutes=30)
        )
    out[TIMESTAMP_COL] = pd.to_datetime(timestamps.to_numpy(), utc=True)
    for col in bool_cols:
        filled = out[col].astype("boolean").fillna(False).astype(bool)
        if col == IS_IMPUTED_COL:
            filled = filled | dst_filled
        out[col] = filled
    out[DST_FILLED_COL] = dst_filled
    if fill_gaps.any():
        logger.warning(
            "slot_frame: %d missing slots outside DST days left as NaN",
            int(fill_gaps.sum()),
        )
    out = out.reset_index()
    ordered = [TIMESTAMP_COL, DELIVERY_DATE_COL, SLOT_COL, *num_cols, *bool_cols]
    return out[[*ordered, DST_FILLED_COL]]
