"""serving/coverage.py — Cutoffs, window and completeness of a snapshot.

Every raw series has a **nominal cutoff** (``common.clock``: 23:00 of
``D - 1`` for the price, the publication cutoff of each actual): the last
hour a forecast for ``D`` may read, so a forecast cannot use more than the
model was trained with. :func:`snapshot_start` sets the first hour, the
feature lookback before ``D``.

:func:`check_coverage` compares every series a model needs
(:func:`required_series`) with its cutoff. A late observed series (ENTSO-E
actual or weather) within ``serving.forecast.max_stale_hours`` is reported
as stale (the forecast path featurises its leaf with a longer lag, so
nothing is invented); a later one or incomplete prices raise
:class:`MissingInputsError`, which the API answers with 503. A forecast
series has no cutoff and cannot be stale-shifted: every hour of ``D`` must
be there.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import pandas as pd

from src.common.clock import ONE_HOUR, cutoff_utc, day_start_utc, market_tz
from src.common.columns import TIMESTAMP_COL
from src.common.errors import DataUnavailableError
from src.common.schema import FeatureSchema
from src.common.weather_names import weather_feature_name
from src.config.models import LOAD_COLUMN, PipelineConfig
from src.features.build import DERIVED_SERIES_SOURCES
from src.features.forecast import (
    FORECAST_SERIES_PREFIX,
    forecast_history_hours,
    forecast_series,
)
from src.features.lookback import required_history_hours
from src.serving.snapshots import InputSnapshot

MODULE_LOGGER_NAME = "src.serving.coverage"
logger = logging.getLogger(MODULE_LOGGER_NAME)

#: ``leaf`` of the price series in :class:`SeriesCutoff`.
TARGET_LEAF = "target"
#: ``leaf`` of every weather series.
WEATHER_LEAF = "weather"


class MissingInputsError(DataUnavailableError, RuntimeError):
    """The information set lacks inputs the model needs (a later run can succeed).

    Attributes:
        missing: ``{series: what is missing}``.
    """

    def __init__(self, missing: Mapping[str, str]) -> None:
        self.missing = dict(missing)
        detail = "; ".join(
            f"{name}: {why}" for name, why in sorted(self.missing.items())
        )
        super().__init__(f"missing forecast inputs — {detail}")


# ---------------------------------------------------------------------------
# Cutoffs and window
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SeriesCutoff:
    """The last hour of a raw series a forecast for ``D`` may read.

    Attributes:
        series: Raw series name (``load_mw``, ``warsaw__temperature_2m``, …).
        leaf: Feature leaf that reads it (``load``, ``generation``,
            ``cross_border``, :data:`TARGET_LEAF` or :data:`WEATHER_LEAF`).
        cutoff: UTC start of that hour.
    """

    series: str
    leaf: str
    cutoff: pd.Timestamp


def series_cutoffs(
    run_cfg: PipelineConfig, delivery_date: pd.Timestamp
) -> dict[str, SeriesCutoff]:
    """The nominal cutoff of every raw series the run's enabled leaves read.

    Args:
        run_cfg: The model's run config (features, zone, target).
        delivery_date: Delivery day ``D``.

    Returns:
        ``{series: SeriesCutoff}``: the price (23:00 of ``D - 1``), each
        enabled external leaf's raw columns (its publication cutoff) and,
        with ``weather.level``, every location × variable.
    """
    tz = market_tz(run_cfg.data.entsoe.bidding_zone)
    dates = pd.DatetimeIndex([pd.Timestamp(delivery_date)])
    out = {
        run_cfg.data.target_col: SeriesCutoff(
            run_cfg.data.target_col,
            TARGET_LEAF,
            day_start_utc(dates, tz)[0] - ONE_HOUR,
        )
    }
    for name, leaf in run_cfg.features.external.leaves().items():
        if not leaf.enabled:
            continue
        cutoff = cutoff_utc(dates, tz, leaf.availability_lag_hours)[0]
        for column in leaf.raw_columns():
            out[column] = SeriesCutoff(column, name, cutoff)
    weather = run_cfg.features.weather
    if weather.level.enabled:
        cutoff = cutoff_utc(dates, tz, weather.availability_lag_hours)[0]
        for location in weather.locations:
            for variable in weather.variables:
                column = weather_feature_name(variable, location)
                out[column] = SeriesCutoff(column, WEATHER_LEAF, cutoff)
    return out


def snapshot_start(
    run_cfg: PipelineConfig,
    delivery_date: pd.Timestamp,
    max_stale_hours: int,
    context_hours: int = 0,
) -> pd.Timestamp:
    """First UTC hour of ``D``'s snapshot: the feature lookback before ``D``.

    Args:
        run_cfg: The model's run config.
        delivery_date: Delivery day ``D``.
        max_stale_hours: The stale-shift bound (widens the lookback).
        context_hours: Hours before ``D`` whose features the model reads too
            (``features.lookback.encoder_context_hours``).

    Returns:
        ``00:00 local of D`` minus :func:`required_history_hours`.
    """
    tz = market_tz(run_cfg.data.entsoe.bidding_zone)
    day_start = day_start_utc(pd.DatetimeIndex([pd.Timestamp(delivery_date)]), tz)[0]
    hours = required_history_hours(
        run_cfg.features, run_cfg.temporal, max_stale_hours, context_hours
    )
    return day_start - hours * ONE_HOUR

def delivery_day_hours(
    run_cfg: PipelineConfig, delivery_date: pd.Timestamp
) -> pd.DatetimeIndex:
    """The UTC hours of delivery day ``D`` (23, 24 or 25)."""
    tz = market_tz(run_cfg.data.entsoe.bidding_zone)
    day = pd.Timestamp(delivery_date).normalize()
    bounds = day_start_utc(pd.DatetimeIndex([day, day + pd.Timedelta(days=1)]), tz)
    return hour_grid(bounds[0], bounds[1] - ONE_HOUR)


def hour_grid(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    """Every UTC hour from ``start`` to ``end`` (both inclusive)."""
    return pd.date_range(start, end, freq="h", tz="UTC", unit="ns", name=TIMESTAMP_COL)


# ---------------------------------------------------------------------------
# Coverage
# ---------------------------------------------------------------------------


def required_series(schema: FeatureSchema, feature_cols: Iterable[str]) -> list[str]:
    """The raw series the given feature columns are derived from.

    Args:
        schema: The run's feature schema (``derived_from`` per column).
        feature_cols: The model's feature columns (``horizon_step`` and other
            columns without sources are ignored).

    Returns:
        Sorted raw series names; derived series (residual load, RES share)
        are replaced by the raw series they are computed from.
    """
    names: set[str] = set()
    for column in feature_cols:
        spec = schema.columns.get(column)
        if spec is None:
            continue
        for source in spec.derived_from:
            names.update(DERIVED_SERIES_SOURCES.get(source, (source,)))
    return sorted(names)


@dataclass(frozen=True)
class Coverage:
    """How complete a snapshot is for a model.

    Attributes:
        stale_hours: ``{leaf: hours}`` for external leaves behind their
            cutoff but within the bound (the stale shift to apply).
        behind_hours: ``{series: hours behind its cutoff}`` for every needed
            series (0 = complete).
    """

    stale_hours: dict[str, int]
    behind_hours: dict[str, int]


def check_coverage(
    snapshot: InputSnapshot,
    run_cfg: PipelineConfig,
    series: Sequence[str],
    max_stale_hours: int,
) -> Coverage:
    """Compare every needed series with its cutoff.

    A series is ``k`` hours behind when its newest value is ``k`` hours before
    its cutoff (or the cutoff hour itself is missing and the hours before
    exist). The price must be complete up to 23:00 of ``D - 1``. An observed
    series (ENTSO-E actual or weather) may be up to ``max_stale_hours``
    behind: its leaf is then stale by its worst series. Before the 12:00
    origin the weather always is, since a forecast-API hour counts as observed
    only once it has ended plus the weather lag.

    Args:
        snapshot: The input snapshot.
        run_cfg: The model's run config.
        series: Raw series the model's features need (:func:`required_series`).
        max_stale_hours: The stale-shift bound.

    Returns:
        The :class:`Coverage`.

    Raises:
        MissingInputsError: Naming every series that is incomplete beyond the
            rules above.
    """
    cutoffs = series_cutoffs(run_cfg, snapshot.delivery_date)
    missing: dict[str, str] = {}
    behind: dict[str, int] = {}
    stale: dict[str, int] = {}
    for name in sorted(set(series)):
        if name.startswith(FORECAST_SERIES_PREFIX):
            problem = _forecast_gap(snapshot, run_cfg, name)
            if problem:
                missing[name] = problem
            continue
        if name not in cutoffs:
            missing[name] = "not an input of the run's enabled leaves"
            continue
        cutoff = cutoffs[name]
        values = snapshot.series(name)
        known = values.loc[: cutoff.cutoff].dropna()
        if known.empty:
            missing[name] = f"no values up to {cutoff.cutoff}"
            continue
        hours = int((cutoff.cutoff - known.index.max()) / ONE_HOUR)
        behind[name] = hours
        if hours == 0:
            continue
        last = known.index.max()
        if cutoff.leaf == TARGET_LEAF or hours > max_stale_hours:
            missing[name] = (
                f"last value {last}, needed {cutoff.cutoff} ({hours} h behind)"
            )
        else:
            stale[cutoff.leaf] = max(stale.get(cutoff.leaf, 0), hours)
    if missing:
        logger.error(
            "Inputs for the forecast of %s incomplete: %s",
            snapshot.delivery_date.date(),
            missing,
        )
        raise MissingInputsError(missing)
    if stale:
        logger.warning(
            "Forecast inputs for %s are stale (hours behind per leaf): %s",
            snapshot.delivery_date.date(),
            stale,
        )
    return Coverage(stale_hours=stale, behind_hours=behind)


def _forecast_gap(
    snapshot: InputSnapshot, run_cfg: PipelineConfig, name: str
) -> str | None:
    """Why a forecast series cannot be used, or ``None``.

    Every hour of ``D`` must be present (a forecast cannot be stale-shifted).
    The weather proxies the capacity factors divide by also need at least
    half of their window before ``D``.
    """
    values = snapshot.series(name)
    hours = delivery_day_hours(run_cfg, snapshot.delivery_date)
    absent = int(values.reindex(hours).isna().sum())
    if absent:
        day = snapshot.delivery_date.date()
        return f"{absent} of the {len(hours)} hours of {day} missing"
    history = forecast_history_hours(run_cfg.features)
    if history and name != forecast_series(LOAD_COLUMN):
        window = hour_grid(hours[0] - history * ONE_HOUR, hours[0] - ONE_HOUR)
        present = int(values.reindex(window).notna().sum())
        if present < history // 2:
            return f"only {present} of the {history} hours of history before D"
    return None
