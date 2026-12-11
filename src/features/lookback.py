"""features/lookback.py — How much raw history the features of one delivery day read.

``build_features`` computes every feature of delivery day ``D`` from values at
or before an anchor: 23:00 local of ``D - 1`` for the price, and each observed
series' publication cutoff (``common.clock.cutoff_utc``) otherwise. From there
it reaches back over recent offsets, rolling windows, smoothed derivatives
and same-slot values of earlier periods. :func:`required_history_hours`
returns the longest such reach over the **enabled** leaves, measured back from
00:00 local of ``D``, so a caller that loads this much history before ``D``
gets the same feature values as the full superset (the day-ahead serving path
and the information-store fetch window).

A sequence model also reads the feature rows of the days before ``D`` (its
encoder), and each of those rows has the same reach before its own day.
``context_hours`` (:func:`encoder_context_hours`) adds that span.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

from src.common.clock import DAYS_PER_PERIOD, ORIGIN_LOCAL_HOUR
from src.config.models import FeaturesConfig, SeasonalConfig, TemporalConfig
from src.features.forecast import observed_history_hours

#: Hours of history added to every reach: one day, for DST days and the
#: hour boundaries of the cutoffs.
MARGIN_HOURS = 24

#: Oldest same-slot lag of a ``fresh`` seasonal feature (``clock.fresh_lag``).
_MAX_FRESH_LAG = 2

#: Same-slot lag of a ``weekly`` seasonal feature, in days.
_WEEK_DAYS = 7

#: Hours from the origin (12:00 local of ``D - 1``) to 00:00 local of ``D``.
_ORIGIN_TO_DAY_START = 24 - ORIGIN_LOCAL_HOUR


@dataclass(frozen=True)
class _ObservedSeries:
    """An observed series group: its cutoff delay and the hours it reads back."""

    publication_lag_hours: int
    stale_hours: int
    spans: list[int]
    seasonal: SeasonalConfig


def _max(values: Iterable[int]) -> int:
    """The largest value, or 0 for none."""
    return max(values, default=0)


def _seasonal_hours(seasonal: SeasonalConfig, resolution: str) -> int:
    """Hours back from 00:00 of ``D`` to the start of the oldest same-slot period.

    A lag of ``k`` periods reads the period starting ``k`` periods before the
    period of ``D`` (DST days are covered by :data:`MARGIN_HOURS`).
    """
    period_hours = 24 * DAYS_PER_PERIOD[resolution]
    lags = list(seasonal.extra_periods)
    if seasonal.fresh:
        lags.append(_MAX_FRESH_LAG)
    if seasonal.weekly and resolution != "weekly":
        lags.append(_WEEK_DAYS // DAYS_PER_PERIOD[resolution])
    if not lags:
        return 0
    return max(lags) * period_hours


def _cutoff_hours(publication_lag_hours: int, stale_hours: int) -> int:
    """Hours from the start of a series' last read hour to 00:00 of ``D``.

    The cutoff period starts ``1 + publication_lag_hours`` before the origin;
    a series ``stale_hours`` late is read that much earlier.
    """
    return _ORIGIN_TO_DAY_START + 1 + publication_lag_hours + stale_hours


def _observed_series(
    features: FeaturesConfig, stale_hours: int
) -> list[_ObservedSeries]:
    """The enabled observed series groups (externals, residual, weather)."""
    external = features.external
    relative = list(external.relative.windows) if external.relative.enabled else []
    groups = [
        _ObservedSeries(
            publication_lag_hours=leaf.availability_lag_hours,
            stale_hours=stale_hours,
            spans=[
                _max(leaf.recent_hours) + 1,
                _max(leaf.rolling_windows),
                _max(relative),
            ],
            seasonal=leaf.seasonal,
        )
        for leaf in external.leaves().values()
        if leaf.enabled
    ]
    if external.residual.enabled:
        residual = external.residual
        spans = [
            _max(residual.recent_hours) + 1,
            _max(residual.rolling_windows),
            _max(relative),
        ]
        if external.residual_relative.enabled:
            spans.append(external.residual_relative.window_hours)
        groups.append(
            _ObservedSeries(
                external.residual_lag_hours, stale_hours, spans, residual.seasonal
            )
        )
    weather = features.weather
    if weather.level.enabled:
        spans = [
            _max(weather.level.recent_hours) + 1,
            _max(weather.level.rolling_windows),
        ]
        if weather.derivative.enabled:
            derivative = weather.derivative
            spans.append(_max(derivative.smooth_windows) + _max(derivative.order))
        groups.append(
            _ObservedSeries(
                weather.availability_lag_hours,
                stale_hours,
                spans,
                weather.level.seasonal,
            )
        )
    return groups


def encoder_context_hours(encoder_length: int) -> int:
    """Hours before ``D`` whose feature rows an hourly sequence model reads.

    Args:
        encoder_length: Encoder length in hourly rows (0 = a tabular model).

    Returns:
        ``encoder_length`` rounded up to whole days.

    Raises:
        ValueError: If ``encoder_length`` is negative.
    """
    if encoder_length < 0:
        raise ValueError(f"encoder_length must be >= 0, got {encoder_length}")
    return math.ceil(encoder_length / 24) * 24


def _check_context(context_hours: int) -> None:
    """Refuse a negative encoder context."""
    if context_hours < 0:
        raise ValueError(f"context_hours must be >= 0, got {context_hours}")


def required_history_hours(
    features: FeaturesConfig,
    temporal: TemporalConfig | None = None,
    stale_hours: int = 0,
    context_hours: int = 0,
) -> int:
    """Hours of raw history before 00:00 local of ``D`` the features of ``D`` read.

    Args:
        features: The feature tree (only enabled leaves count).
        temporal: Resolution (period length of the seasonal lags); hourly when
            ``None``.
        stale_hours: Extra delay of the observed series (the bounded stale
            shift of the serving path).
        context_hours: Hours before ``D`` whose features are read as well
            (:func:`encoder_context_hours`); 0 for a tabular model.

    Returns:
        The longest reach over the enabled leaves plus :data:`MARGIN_HOURS`
        and ``context_hours``.

    Raises:
        ValueError: If ``stale_hours`` or ``context_hours`` is negative.
    """
    _check_context(context_hours)
    if stale_hours < 0:
        raise ValueError(f"stale_hours must be >= 0, got {stale_hours}")
    resolution = temporal.resolution if temporal is not None else "hourly"
    target = features.target
    price_spans = []
    if target.recent.enabled:
        price_spans.append(_max(target.recent.hours) + 1)
    if target.rolling.enabled:
        price_spans.append(_max(target.rolling.windows))
    if target.derivative.enabled:
        price_spans.append(
            _max(target.derivative.smooth_windows) + _max(target.derivative.order)
        )
    if target.scale.enabled:
        price_spans.append(target.scale.window_hours)
    # The price anchor is 23:00 of D - 1, one hour before 00:00 of D.
    reaches = [1 + _max(price_spans)]
    if target.seasonal.enabled:
        reaches.append(_seasonal_hours(target.seasonal, resolution))
    for group in _observed_series(features, stale_hours):
        cutoff = _cutoff_hours(group.publication_lag_hours, group.stale_hours)
        reaches.append(cutoff + _max(group.spans))
        reaches.append(_seasonal_hours(group.seasonal, resolution))
    # Forecast windows end a fixed gap before each hour of D (not at a cutoff).
    reaches.append(observed_history_hours(features))
    return _max(reaches) + MARGIN_HOURS + context_hours


def weather_history_hours(
    features: FeaturesConfig,
    temporal: TemporalConfig | None = None,
    context_hours: int = 0,
) -> int:
    """Hours of weather history before 00:00 local of ``D`` the features of ``D`` read.

    Args:
        features: The feature tree.
        temporal: Resolution; hourly when ``None``.
        context_hours: Hours before ``D`` whose features are read as well
            (:func:`encoder_context_hours`); 0 for a tabular model.

    Returns:
        The weather leaves' reach plus :data:`MARGIN_HOURS` and
        ``context_hours``, or 0 when ``weather.level`` is disabled.

    Raises:
        ValueError: If ``context_hours`` is negative.
    """
    _check_context(context_hours)
    weather = features.weather
    if not weather.level.enabled:
        return 0
    resolution = temporal.resolution if temporal is not None else "hourly"
    group = _observed_series(features, 0)[-1]
    reach = max(
        _cutoff_hours(group.publication_lag_hours, 0) + _max(group.spans),
        _seasonal_hours(group.seasonal, resolution),
    )
    return reach + MARGIN_HOURS + context_hours
