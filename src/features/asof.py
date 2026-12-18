"""features/asof.py — Features of an observed series as known at the forecast origin.

Every superset row is one target period (an hour ``(D, slot)``, a delivery
day, or a delivery week). Its features are computed from what is known at the
period's origin, 12:00 local on the day before its first delivery day
(``common.clock``). Two kinds of features exist for every observed series:

- **Origin-relative** values, read on the hourly UTC series at an *anchor*:
  the last hour known at the origin. For the price that is 23:00 local of the
  day before (every price of that day is published at the origin); for an
  actual measurement it is the publication cutoff (``clock.cutoff_utc``).
  Recent values (``k`` hours before the anchor), rolling statistics and
  smoothed derivatives ending at the anchor.
- **Target-relative** same-slot values of earlier periods (*seasonal*): the
  freshest one known at the origin, the same slot one week earlier and fixed
  extra lags. They are looked up on the period frame by ``(delivery_date - k *
  step, slot)``, ``delivery_date`` being the first delivery date of a period.

No value later than the anchor or the cutoff can enter a feature: lookups are
by timestamp, never by position, and every rolling window ends at the anchor.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from src.common.clock import DAYS_PER_PERIOD, ONE_HOUR, fresh_lag
from src.common.columns import DELIVERY_DATE_COL, SLOT_COL, TIMESTAMP_COL
from src.config.models import SeasonalConfig
from src.features.derivatives import make_derivative_name, smoothed_derivative
from src.features.naming import (
    make_normalised_name,
    make_recent_name,
    make_relative_name,
    make_rolling_name,
    make_seasonal_fresh_name,
    make_seasonal_lag_name,
    make_seasonal_week_name,
)

#: Column holding the first delivery date of a row's period (the period key).
PERIOD_DATE_COL = DELIVERY_DATE_COL

#: ``{column: (values, alignment)}`` produced by the builders below.
FeatureColumns = dict[str, tuple[np.ndarray, str]]


def hourly_series(frame: pd.DataFrame, column: str) -> pd.Series:
    """Return ``frame[column]`` on a complete hourly UTC grid.

    Args:
        frame: Frame with a tz-aware UTC ``timestamp`` column.
        column: Value column.

    Returns:
        The series indexed by a gap-free hourly UTC ``DatetimeIndex`` (hours
        missing from ``frame`` are NaN).
    """
    series = pd.Series(
        frame[column].to_numpy(dtype=float),
        index=pd.DatetimeIndex(frame[TIMESTAMP_COL]),
    ).sort_index()
    series = series[~series.index.duplicated()]
    if series.empty:
        return series
    grid = pd.date_range(series.index[0], series.index[-1], freq="h")
    return series.reindex(grid)


def sample_at(series: pd.Series, times: pd.DatetimeIndex) -> np.ndarray:
    """Return the values of ``series`` at ``times`` (NaN where absent)."""
    return series.reindex(times).to_numpy(dtype=float)


def recent_features(
    source: str,
    series: pd.Series,
    anchors: pd.DatetimeIndex,
    hours: Sequence[int],
) -> FeatureColumns:
    """``{source}_recent_{k}h``: the value ``k`` hours before each anchor.

    Args:
        source: Series name.
        series: Hourly UTC series (:func:`hourly_series`).
        anchors: The last known hour of every row.
        hours: Offsets ``k`` (>= 0).

    Returns:
        Origin-aligned feature columns.
    """
    return {
        make_recent_name(source, k): (
            sample_at(series, anchors - k * ONE_HOUR),
            "origin",
        )
        for k in hours
    }


def rolling_features(
    source: str,
    series: pd.Series,
    anchors: pd.DatetimeIndex,
    windows: Sequence[int],
    stats: Sequence[str] = ("mean",),
) -> FeatureColumns:
    """``{source}_rolling_{stat}_{w}h``: statistics of ``w`` hours up to the anchor.

    A window with a missing hour is NaN (``min_periods = w``).

    Args:
        source: Series name.
        series: Hourly UTC series (:func:`hourly_series`).
        anchors: The last known hour of every row (included in the window).
        windows: Window lengths in hours.
        stats: ``"mean"`` and/or ``"std"``.

    Returns:
        Origin-aligned feature columns.
    """
    out: FeatureColumns = {}
    for window in windows:
        rolling = series.rolling(window=window, min_periods=window)
        for stat in stats:
            values = rolling.mean() if stat == "mean" else rolling.std()
            out[make_rolling_name(source, stat, window)] = (
                sample_at(values, anchors),
                "origin",
            )
    return out


#: Factor that makes the median absolute deviation consistent with the
#: standard deviation of a normal distribution.
MAD_TO_SIGMA = 1.4826


def robust_scale_features(
    source: str,
    series: pd.Series,
    anchors: pd.DatetimeIndex,
    window_hours: int,
) -> FeatureColumns:
    """Rolling median and MAD of ``window_hours`` hours ending at each anchor.

    ``{source}_rolling_median_{w}h`` and ``{source}_rolling_mad_{w}h`` (the
    median absolute deviation around the window median, times
    :data:`MAD_TO_SIGMA`). Computed once per distinct anchor. A window with
    a missing hour, or one that starts before the series, is NaN.

    Args:
        source: Series name.
        series: Hourly UTC series on a complete grid (:func:`hourly_series`).
        anchors: The last known hour of every row (included in the window).
        window_hours: Window length in hours.

    Returns:
        Origin-aligned feature columns.
    """
    unique = pd.DatetimeIndex(anchors.unique())
    median = np.full(len(unique), np.nan)
    mad = np.full(len(unique), np.nan)
    values = series.to_numpy(dtype=float)
    if len(values) >= window_hours:
        positions = series.index.get_indexer(unique)
        valid = positions >= window_hours - 1
        windows = np.lib.stride_tricks.sliding_window_view(values, window_hours)
        block = windows[positions[valid] - (window_hours - 1)]
        complete = ~np.isnan(block).any(axis=1)
        centre = np.median(block, axis=1)
        spread = MAD_TO_SIGMA * np.median(np.abs(block - centre[:, None]), axis=1)
        median[valid] = np.where(complete, centre, np.nan)
        mad[valid] = np.where(complete, spread, np.nan)
    by_anchor_median = pd.Series(median, index=unique)
    by_anchor_mad = pd.Series(mad, index=unique)
    return {
        make_rolling_name(source, "median", window_hours): (
            by_anchor_median.reindex(anchors).to_numpy(dtype=float),
            "origin",
        ),
        make_rolling_name(source, "mad", window_hours): (
            by_anchor_mad.reindex(anchors).to_numpy(dtype=float),
            "origin",
        ),
    }



def normalise_columns(
    columns: FeatureColumns,
    level: np.ndarray,
    scale: np.ndarray,
    window_hours: int,
) -> FeatureColumns:
    """Express feature columns in units of a per-row level and scale.

    Each column ``f`` becomes ``{f}_rel{w}h`` = ``(f − level) / scale`` with its
    alignment kept (the level and scale are origin-relative statistics, e.g.
    :func:`robust_scale_features` at the series' cutoff). The caller floors
    ``scale``.

    Args:
        columns: Feature columns of one series (``{name: (values, alignment)}``).
        level: Per-row level (e.g. rolling median).
        scale: Per-row positive scale (e.g. floored rolling MAD).
        window_hours: Window of the statistics, used in the column names.

    Returns:
        The normalised columns.
    """
    return {
        make_normalised_name(name, window_hours): (
            (np.asarray(values, dtype=float) - level) / scale,
            alignment,
        )
        for name, (values, alignment) in columns.items()
    }

def relative_features(
    source: str,
    series: pd.Series,
    anchors: pd.DatetimeIndex,
    windows: Sequence[int],
) -> FeatureColumns:
    """The value at each anchor relative to its own rolling window.

    ``{source}_dev_{w}h`` = value − rolling mean, and ``{source}_z_{w}h`` =
    that deviation over the rolling std. A constant window (std 0, e.g. an
    interconnector out of service) has no deviation, so its z-score is 0.
    Both windows end at the anchor and need ``w`` complete hours (NaN
    otherwise).

    Args:
        source: Series name.
        series: Hourly UTC series (:func:`hourly_series`).
        anchors: The last known hour of every row.
        windows: Window lengths in hours.

    Returns:
        Origin-aligned feature columns.
    """
    value = sample_at(series, anchors)
    out: FeatureColumns = {}
    for window in windows:
        rolling = series.rolling(window=window, min_periods=window)
        mean = sample_at(rolling.mean(), anchors)
        std = sample_at(rolling.std(), anchors)
        deviation = value - mean
        with np.errstate(divide="ignore", invalid="ignore"):
            z_score = np.where(
                std > 0, deviation / std, np.where(std == 0, 0.0, np.nan)
            )
        out[make_relative_name(source, "dev", window)] = (deviation, "origin")
        out[make_relative_name(source, "z", window)] = (z_score, "origin")
    return out


def derivative_features(
    source: str,
    series: pd.Series,
    anchors: pd.DatetimeIndex,
    order: Sequence[int],
    smooth_windows: Sequence[int],
) -> FeatureColumns:
    """``{source}_diff_{n}_w{w}``: smoothed derivatives at the anchor.

    Args:
        source: Series name.
        series: Hourly UTC series (:func:`hourly_series`).
        anchors: The last known hour of every row.
        order: Difference orders.
        smooth_windows: Rolling-mean windows applied before differencing.

    Returns:
        Origin-aligned feature columns.
    """
    out: FeatureColumns = {}
    for window in smooth_windows:
        for n in order:
            out[make_derivative_name(source, n, window)] = (
                sample_at(smoothed_derivative(series, n, window), anchors),
                "origin",
            )
    return out


def period_lookup(
    rows: pd.DataFrame,
    column: str,
    lag_periods: np.ndarray | int,
    resolution: str,
) -> np.ndarray:
    """Return ``column`` of the same slot ``lag_periods`` periods before each row.

    Args:
        rows: Period frame with ``delivery_date`` (the first delivery date of
            the period), ``slot`` and ``column``; one row per
            ``(delivery_date, slot)``.
        column: Value column.
        lag_periods: Lag(s) in periods, scalar or one per row.
        resolution: ``"hourly"``, ``"daily"`` or ``"weekly"`` (the period step).

    Returns:
        The looked-up values (NaN where that period is absent).
    """
    step = pd.Timedelta(days=DAYS_PER_PERIOD[resolution])
    lags = np.broadcast_to(np.asarray(lag_periods, dtype=np.int64), (len(rows),))
    values = pd.Series(
        rows[column].to_numpy(dtype=float),
        index=pd.MultiIndex.from_arrays(
            [pd.DatetimeIndex(rows[PERIOD_DATE_COL]), rows[SLOT_COL].to_numpy()]
        ),
    )
    keys = pd.MultiIndex.from_arrays(
        [
            pd.DatetimeIndex(rows[PERIOD_DATE_COL]) - lags * step,
            rows[SLOT_COL].to_numpy(),
        ]
    )
    return values.reindex(keys).to_numpy(dtype=float)


def seasonal_features(
    source: str,
    rows: pd.DataFrame,
    column: str,
    settings: SeasonalConfig,
    resolution: str,
    publication_lag_hours: int | None,
) -> FeatureColumns:
    """Same-slot values of earlier periods known at the origin.

    - ``{source}_seasonal_fresh`` (origin-aligned): the freshest known period
      (``clock.fresh_lag``).
    - ``{source}_seasonal_week`` (weekly-aligned): the same slot 7 days
      earlier; not produced at weekly resolution, where it would be lag 1.
    - ``{source}_seasonal_lag_{k}{d|w}`` (origin-aligned), ``k`` in
      ``settings.extra_periods``.

    Args:
        source: Series name.
        rows: Period frame (``delivery_date``, ``slot``, ``column``).
        column: Value column in ``rows``.
        settings: The seasonal settings.
        resolution: Temporal resolution.
        publication_lag_hours: Publication delay of the series, or ``None``
            for the price.

    Returns:
        Feature columns with their alignments.
    """
    out: FeatureColumns = {}
    if settings.fresh:
        lags = fresh_lag(resolution, rows[SLOT_COL].to_numpy(), publication_lag_hours)
        out[make_seasonal_fresh_name(source)] = (
            period_lookup(rows, column, lags, resolution),
            "origin",
        )
    if settings.weekly and resolution != "weekly":
        out[make_seasonal_week_name(source)] = (
            period_lookup(rows, column, 7 // DAYS_PER_PERIOD[resolution], resolution),
            "weekly",
        )
    for k in settings.extra_periods:
        out[make_seasonal_lag_name(source, k, resolution)] = (
            period_lookup(rows, column, k, resolution),
            "origin",
        )
    return out
