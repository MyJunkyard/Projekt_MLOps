"""serving/inputs.py — The information set of one day-ahead forecast.

An :class:`InputSnapshot` holds every raw value the features of delivery day
``D`` may read: the hourly price, load, generation and flow series and the
weather per location, from ``D``'s feature lookback up to each series'
**nominal cutoff** (``common.clock``: 23:00 of ``D - 1`` for the price, the
publication cutoff of each actual). Nothing after a cutoff is ever in a
snapshot, so a forecast cannot use more than the model was trained with.

Two builders produce the same snapshot:

- :func:`build_live_snapshot` — from the information store (``src.store``),
  as known at the decision time: the newest ENTSO-E actuals and, per hour,
  the newest Open-Meteo forecast-API vintage fetched after that hour ended
  (plus the weather lag). Those past hours stand in for observations; a
  vintage's forecast hours never do. Short gaps inside a series are filled
  the way the training ingest fills them; nothing is filled past a series'
  last value.
- :func:`build_archive_snapshot` — cut from the training raw store
  (``data/raw/entsoe_prices.csv`` and the weather archive cache), for
  backfills and the parity test against evaluate.

With ``features.forecast`` leaves, a snapshot also holds the forecasts *for*
``D`` (:class:`~src.ingestion.forecasts.ForecastInputs`): the Previous Runs
weather of the pinned model and lead and the day-ahead load forecast, from
the lookback start to the end of ``D`` — from the training caches (archive)
or the store's newest vintage at the decision time (live). A forecast has
no cutoff and cannot be stale-shifted: every hour of ``D`` must be there.

:func:`check_coverage` then compares every series a model needs with its
cutoff. A late observed series (ENTSO-E actual or weather) within
``serving.forecast.max_stale_hours`` is reported as stale (the forecast path
featurises its leaf with a longer lag, so nothing is invented); a later one
or incomplete prices raise :class:`MissingInputsError`, which the API
answers with 503.

Snapshots are written to
``serving.forecast.inputs_dir/{builder}/{model_type}/{D}.parquet`` (series as
columns, weather as ``{location}__{variable}``): one per model type, because
the window and the cutoffs follow the model's own run config. The forecasts go to
``{D}.forecasts.parquet`` (``forecast:{location}__{variable}``,
``forecast:load_mw``), plus ``{D}.json`` (the metadata): the record of what
each forecast was made from.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from src.common.atomic import write_parquet_atomic, write_text_atomic
from src.common.clock import ONE_HOUR, cutoff_utc, day_start_utc, market_tz, origin_utc
from src.common.columns import TIMESTAMP_COL
from src.common.errors import DataUnavailableError
from src.common.paths import raw_prices_csv
from src.common.schema import FeatureSchema
from src.config.models import LOAD_COLUMN, PipelineConfig
from src.features.build import DERIVED_SERIES_SOURCES
from src.features.forecast import (
    FORECAST_SERIES_PREFIX,
    forecast_history_hours,
    forecast_series,
)
from src.features.lookback import required_history_hours
from src.features.raw import load_raw_data
from src.ingestion.forecasts import ForecastInputs
from src.ingestion.forecasts.cache import load_forecast_inputs
from src.ingestion.forecasts.previous_runs import previous_runs_source
from src.ingestion.manifest import SOURCE_ENTSOE
from src.ingestion.weather import load_weather_cache
from src.ingestion.weather.forecast import SOURCE_OPEN_METEO_FORECAST
from src.ingestion.weather.naming import (
    parse_weather_feature_name,
    weather_feature_name,
)
from src.store import KIND_ACTUAL, KIND_FORECAST, InformationStore
from src.store.model import as_utc

MODULE_LOGGER_NAME = "src.serving.inputs"
logger = logging.getLogger(MODULE_LOGGER_NAME)

Builder = Literal["live", "archive"]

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


# ---------------------------------------------------------------------------
# The snapshot
# ---------------------------------------------------------------------------


@dataclass
class InputSnapshot:
    """The raw inputs of one forecast.

    Attributes:
        delivery_date: Delivery day ``D`` (tz-naive midnight).
        builder: ``live`` or ``archive``.
        raw: Hourly frame on a complete UTC grid from the window start to
            23:00 local of ``D - 1``: ``timestamp``, the price and the raw
            external columns (NaN after each cutoff and where unknown).
        weather: Per location, ``timestamp`` + the weather variables.
        meta: Decision time, sources, window and cutoffs (JSON-serialisable).
        forecasts: The forecasts for ``D`` of the ``forecast.*`` leaves (from
            the window start to the end of ``D``).
    """

    delivery_date: pd.Timestamp
    builder: Builder
    raw: pd.DataFrame
    weather: dict[str, pd.DataFrame] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)
    forecasts: ForecastInputs = field(default_factory=ForecastInputs)

    def series(self, name: str) -> pd.Series:
        """One raw, weather or forecast (``forecast:…``) series by UTC hour."""
        if name.startswith(FORECAST_SERIES_PREFIX):
            return _forecast_series(self.forecasts, name)
        if name in self.raw.columns:
            return self.raw.set_index(TIMESTAMP_COL)[name]
        location, variable = parse_weather_feature_name(name)
        frame = self.weather.get(location)
        if frame is None or variable not in frame.columns:
            return pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))
        return frame.set_index(TIMESTAMP_COL)[variable]


_EMPTY = pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))


def _forecast_series(forecasts: ForecastInputs, name: str) -> pd.Series:
    """A ``forecast:…`` series of the snapshot's forecasts by UTC hour."""
    bare = name.removeprefix(FORECAST_SERIES_PREFIX)
    if bare == LOAD_COLUMN:
        load = forecasts.load
        return _EMPTY if load is None else load.set_index(TIMESTAMP_COL)[LOAD_COLUMN]
    location, variable = parse_weather_feature_name(bare)
    frame = forecasts.weather.get(location)
    if frame is None or variable not in frame.columns:
        return _EMPTY
    return frame.set_index(TIMESTAMP_COL)[variable]


def delivery_day_hours(
    run_cfg: PipelineConfig, delivery_date: pd.Timestamp
) -> pd.DatetimeIndex:
    """The UTC hours of delivery day ``D`` (23, 24 or 25)."""
    tz = market_tz(run_cfg.data.entsoe.bidding_zone)
    day = pd.Timestamp(delivery_date).normalize()
    bounds = day_start_utc(pd.DatetimeIndex([day, day + pd.Timedelta(days=1)]), tz)
    return _hour_grid(bounds[0], bounds[1] - ONE_HOUR)


def _hour_grid(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    """Every UTC hour from ``start`` to ``end`` (both inclusive)."""
    return pd.date_range(start, end, freq="h", tz="UTC", unit="ns", name=TIMESTAMP_COL)


def _clip(frame: pd.DataFrame, cutoffs: Mapping[str, SeriesCutoff]) -> pd.DataFrame:
    """Blank every value after its series' cutoff (``timestamp`` indexed)."""
    out = frame.copy()
    for column in out.columns:
        if column in cutoffs:
            out.loc[out.index > cutoffs[column].cutoff, column] = np.nan
    return out


def fill_short_gaps(series: pd.Series, max_gap: int, method: str) -> pd.Series:
    """Fill runs of at most ``max_gap`` missing hours *between* known values.

    Live inputs only (``serving.forecast.max_fill_hours``): a publication
    can be late or missing at decision time. Never past the series' last
    value: the ragged edge stays missing, so a late series is seen as late.

    Args:
        series: Hourly values on a complete grid.
        max_gap: Longest run of missing hours to fill.
        method: ``ffill`` or ``interpolate``
            (``serving.forecast.fill_method``).

    Returns:
        The series with its short inner gaps filled.

    Raises:
        ValueError: If ``method`` is unknown.
    """
    if method not in {"ffill", "interpolate"}:
        raise ValueError(f"unsupported fill method {method!r}")
    missing = series.isna()
    if not missing.any():
        return series
    run = (missing != missing.shift()).cumsum()
    run_length = missing.groupby(run).transform("sum")
    known = series.notna()
    inside = known.cummax() & known[::-1].cummax()[::-1]
    fillable = missing & inside & (run_length <= max_gap)
    filled = series.ffill() if method == "ffill" else series.interpolate("linear")
    return series.where(~fillable, filled)


def _finish(
    raw: pd.DataFrame,
    weather: dict[str, pd.DataFrame],
    delivery_date: pd.Timestamp,
    builder: Builder,
    run_cfg: PipelineConfig,
    start: pd.Timestamp,
    meta: dict[str, Any],
    forecasts: ForecastInputs | None = None,
) -> InputSnapshot:
    """Clip to the cutoffs, record the last hour per series, build the snapshot."""
    cutoffs = series_cutoffs(run_cfg, delivery_date)
    raw = _clip(raw, cutoffs)
    weather = {
        location: _clip(
            frame.rename(
                columns={c: weather_feature_name(c, location) for c in frame.columns}
            ),
            cutoffs,
        ).rename(columns=lambda c: parse_weather_feature_name(c)[1])
        for location, frame in weather.items()
    }
    snapshot = InputSnapshot(
        delivery_date=pd.Timestamp(delivery_date).normalize(),
        builder=builder,
        raw=raw.reset_index(),
        weather={loc: frame.reset_index() for loc, frame in weather.items()},
        forecasts=forecasts or ForecastInputs(),
    )
    last = {}
    for name in cutoffs:
        values = snapshot.series(name).dropna()
        last[name] = None if values.empty else values.index.max().isoformat()
    snapshot.meta = {
        "delivery_date": snapshot.delivery_date.date().isoformat(),
        "builder": builder,
        "origin_utc": origin_utc(
            pd.DatetimeIndex([snapshot.delivery_date]),
            market_tz(run_cfg.data.entsoe.bidding_zone),
        )[0].isoformat(),
        "window_start": start.isoformat(),
        "cutoffs": {name: c.cutoff.isoformat() for name, c in cutoffs.items()},
        "last_hour": last,
        **meta,
    }
    return snapshot


def _window_end(run_cfg: PipelineConfig, delivery_date: pd.Timestamp) -> pd.Timestamp:
    """23:00 local of ``D - 1`` in UTC: the last hour any series may reach."""
    return series_cutoffs(run_cfg, delivery_date)[run_cfg.data.target_col].cutoff


def build_archive_snapshot(
    cfg: PipelineConfig,
    run_cfg: PipelineConfig,
    delivery_date: pd.Timestamp,
    context_hours: int = 0,
) -> InputSnapshot:
    """``D``'s snapshot cut from the training raw store and the weather archive.

    Args:
        cfg: Server config (``data.raw_path``, ``serving.forecast``).
        run_cfg: The model's run config (features, target, zone).
        delivery_date: Delivery day ``D``.
        context_hours: Encoder history before ``D`` (:func:`snapshot_start`).

    Returns:
        The ``archive`` snapshot (weather source: the Open-Meteo archive).

    Raises:
        FileNotFoundError: If the raw CSV is missing.
        ValueError: If the weather cache does not cover the window.
    """
    start = snapshot_start(
        run_cfg, delivery_date, cfg.serving.forecast.max_stale_hours, context_hours
    )
    end = _window_end(run_cfg, delivery_date)
    cutoffs = series_cutoffs(run_cfg, delivery_date)
    columns = [c for c in cutoffs if cutoffs[c].leaf != WEATHER_LEAF]
    raw_path = raw_prices_csv(cfg.data.raw_path)
    stored = load_raw_data(str(raw_path))
    missing = [c for c in columns if c not in stored.columns]
    for column in missing:
        stored[column] = np.nan
    stored = stored.set_index(TIMESTAMP_COL).sort_index()
    raw = stored.loc[start:end, columns].reindex(_hour_grid(start, end))
    weather = {}
    area = run_cfg.features.weather
    if area.level.enabled:
        for location in area.locations:
            frame = load_weather_cache(
                cfg.data.raw_path,
                location,
                start,
                cutoffs[weather_feature_name(area.variables[0], location)].cutoff,
                area.variables,
                allow_synthetic=area.allow_synthetic,
            )
            weather[location] = frame.set_index(TIMESTAMP_COL)[area.variables].reindex(
                _hour_grid(start, end)
            )
    forecasts = None
    if run_cfg.features.forecast.enabled:
        day_end = delivery_day_hours(run_cfg, delivery_date)[-1]
        forecasts = load_forecast_inputs(run_cfg, cfg.data.raw_path, start, day_end)
    logger.info(
        "Archive snapshot for %s: %s .. %s from %s",
        pd.Timestamp(delivery_date).date(),
        start,
        end,
        raw_path,
    )
    return _finish(
        raw,
        weather,
        delivery_date,
        "archive",
        run_cfg,
        start,
        {
            "weather_source": "openmeteo_archive",
            "raw_path": str(raw_path),
            "context_hours": context_hours,
        },
        forecasts,
    )


def _store_frame(records: pd.DataFrame, grid: pd.DatetimeIndex) -> pd.DataFrame:
    """As-of records → wide frame (one column per series) on ``grid``."""
    if records.empty:
        return pd.DataFrame(index=grid)
    wide = records.pivot(index="valid_time", columns="series", values="value")
    wide.columns.name = None
    return wide.reindex(grid)


def build_live_snapshot(
    cfg: PipelineConfig,
    run_cfg: PipelineConfig,
    delivery_date: pd.Timestamp,
    decision_time: pd.Timestamp | None = None,
    store: InformationStore | None = None,
    context_hours: int = 0,
) -> InputSnapshot:
    """``D``'s snapshot from the information store, as known at the decision time.

    Args:
        cfg: Server config (``serving.forecast``).
        run_cfg: The model's run config (features, target, zone, gap filling).
        delivery_date: Delivery day ``D``.
        decision_time: When the forecast is made; ``None`` = now, but never
            later than ``D``'s origin (12:00 local of ``D - 1``).
        store: The store (default: ``serving.forecast.store_dir``).
        context_hours: Encoder history before ``D`` (:func:`snapshot_start`).

    Returns:
        The ``live`` snapshot (weather source: forecast-API vintages).
    """
    forecast = cfg.serving.forecast
    store = store or InformationStore(forecast.store_dir)
    tz = market_tz(run_cfg.data.entsoe.bidding_zone)
    origin = origin_utc(pd.DatetimeIndex([pd.Timestamp(delivery_date)]), tz)[0]
    now = pd.Timestamp.now(tz="UTC")
    when = min(as_utc(decision_time) if decision_time is not None else now, origin)
    start = snapshot_start(
        run_cfg, delivery_date, forecast.max_stale_hours, context_hours
    )
    end = _window_end(run_cfg, delivery_date)
    grid = _hour_grid(start, end)
    cutoffs = series_cutoffs(run_cfg, delivery_date)
    actual_names = [c for c in cutoffs if cutoffs[c].leaf != WEATHER_LEAF]
    actuals = store.as_of(
        when,
        kind=KIND_ACTUAL,
        source=SOURCE_ENTSOE,
        series=actual_names,
        valid_start=start,
        valid_end=end,
    )
    raw = _store_frame(actuals, grid).reindex(columns=actual_names)
    for column in raw.columns:
        raw[column] = fill_short_gaps(
            raw[column], forecast.max_fill_hours, forecast.fill_method
        )
    weather = {}
    area = run_cfg.features.weather
    if area.level.enabled:
        names = [
            weather_feature_name(v, loc)
            for loc in area.locations
            for v in area.variables
        ]
        vintages = store.as_of(
            when,
            kind=KIND_FORECAST,
            source=SOURCE_OPEN_METEO_FORECAST,
            series=names,
            valid_start=start,
            valid_end=end,
            # Only hours the vintage had seen end (plus the weather lag): its
            # forecast hours are never taken for observations.
            min_age=ONE_HOUR * (1 + area.availability_lag_hours),
        )
        wide = _store_frame(vintages, grid).reindex(columns=names)
        for location in area.locations:
            weather[location] = wide[
                [weather_feature_name(v, location) for v in area.variables]
            ].rename(columns=lambda c: parse_weather_feature_name(c)[1])
        knowledge = vintages["knowledge_time"].max() if len(vintages) else None
    else:
        knowledge = None
    forecasts = None
    if run_cfg.features.forecast.enabled:
        forecasts = _live_forecasts(store, run_cfg, delivery_date, when, start)
    logger.info(
        "Live snapshot for %s as of %s: %s .. %s",
        pd.Timestamp(delivery_date).date(),
        when,
        start,
        end,
    )
    return _finish(
        raw,
        weather,
        delivery_date,
        "live",
        run_cfg,
        start,
        {
            "weather_source": SOURCE_OPEN_METEO_FORECAST,
            "context_hours": context_hours,
            "decision_time": when.isoformat(),
            "actuals_known_until": (
                actuals["knowledge_time"].max().isoformat() if len(actuals) else None
            ),
            "weather_vintage": None if knowledge is None else knowledge.isoformat(),
        },
        forecasts,
    )


def _live_forecasts(
    store: InformationStore,
    run_cfg: PipelineConfig,
    delivery_date: pd.Timestamp,
    when: pd.Timestamp,
    start: pd.Timestamp,
) -> ForecastInputs:
    """The forecast leaves' inputs: the newest store vintage known at ``when``."""
    leaves = run_cfg.features.forecast
    grid = _hour_grid(start, delivery_day_hours(run_cfg, delivery_date)[-1])
    weather: dict[str, pd.DataFrame] = {}
    if leaves.weather.enabled:
        leaf = leaves.weather
        locations = run_cfg.features.weather.locations
        names = [
            weather_feature_name(v, loc) for loc in locations for v in leaf.variables
        ]
        records = store.as_of(
            when,
            kind=KIND_FORECAST,
            source=previous_runs_source(leaf.model, leaf.lead_days),
            series=names,
            valid_start=grid[0],
            valid_end=grid[-1],
        )
        wide = _store_frame(records, grid).reindex(columns=names)
        for location in locations:
            columns = [weather_feature_name(v, location) for v in leaf.variables]
            frame = wide[columns].rename(
                columns=lambda c: parse_weather_feature_name(c)[1]
            )
            weather[location] = frame.reset_index()
    load = None
    if leaves.load.enabled:
        records = store.as_of(
            when,
            kind=KIND_FORECAST,
            source=SOURCE_ENTSOE,
            series=[LOAD_COLUMN],
            valid_start=grid[0],
            valid_end=grid[-1],
        )
        load = _store_frame(records, grid).reindex(columns=[LOAD_COLUMN]).reset_index()
    return ForecastInputs(weather=weather, load=load)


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
        window = _hour_grid(hours[0] - history * ONE_HOUR, hours[0] - ONE_HOUR)
        present = int(values.reindex(window).notna().sum())
        if present < history // 2:
            return f"only {present} of the {history} hours of history before D"
    return None


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def snapshot_paths(
    inputs_dir: str | Path,
    builder: str,
    model_type: str,
    delivery_date: pd.Timestamp,
) -> tuple[Path, Path]:
    """``(parquet, json)`` paths of a model type's snapshot."""
    stem = pd.Timestamp(delivery_date).date().isoformat()
    directory = Path(inputs_dir) / builder / model_type
    return directory / f"{stem}.parquet", directory / f"{stem}.json"


def _forecasts_path(parquet: Path) -> Path:
    """The forecasts' parquet next to a snapshot's parquet."""
    return parquet.with_suffix(".forecasts.parquet")


def _forecasts_frame(forecasts: ForecastInputs) -> pd.DataFrame | None:
    """The forecasts as one wide frame (``forecast:…`` columns), or ``None``."""
    parts = []
    for location, frame in forecasts.weather.items():
        parts.append(
            frame.set_index(TIMESTAMP_COL).rename(
                columns=lambda c, loc=location: forecast_series(
                    weather_feature_name(c, loc)
                )
            )
        )
    if forecasts.load is not None:
        parts.append(
            forecasts.load.set_index(TIMESTAMP_COL).rename(
                columns={LOAD_COLUMN: forecast_series(LOAD_COLUMN)}
            )
        )
    if not parts:
        return None
    return pd.concat(parts, axis=1).sort_index().reset_index()


def _read_forecasts(path: Path) -> ForecastInputs:
    """Inverse of :func:`_forecasts_frame`."""
    if not path.exists():
        return ForecastInputs()
    frame = pd.read_parquet(path)
    stamps = pd.to_datetime(frame[TIMESTAMP_COL], utc=True)
    frame[TIMESTAMP_COL] = stamps.dt.as_unit("ns")
    weather: dict[str, list[str]] = {}
    load = None
    for column in frame.columns.drop(TIMESTAMP_COL):
        bare = column.removeprefix(FORECAST_SERIES_PREFIX)
        if bare == LOAD_COLUMN:
            load = frame[[TIMESTAMP_COL, column]].rename(columns={column: LOAD_COLUMN})
        else:
            weather.setdefault(parse_weather_feature_name(bare)[0], []).append(column)
    return ForecastInputs(
        weather={
            location: frame[[TIMESTAMP_COL, *columns]].rename(
                columns=lambda c: (
                    c
                    if c == TIMESTAMP_COL
                    else parse_weather_feature_name(
                        c.removeprefix(FORECAST_SERIES_PREFIX)
                    )[1]
                )
            )
            for location, columns in weather.items()
        },
        load=load,
    )


def save_snapshot(
    snapshot: InputSnapshot, inputs_dir: str | Path, model_type: str
) -> Path:
    """Write the snapshot (parquet + JSON metadata), replacing an older one.

    Args:
        snapshot: The snapshot.
        inputs_dir: ``serving.forecast.inputs_dir``.
        model_type: The registered model it was built for.

    Returns:
        The parquet path.
    """
    parquet, meta = snapshot_paths(
        inputs_dir, snapshot.builder, model_type, snapshot.delivery_date
    )
    parquet.parent.mkdir(parents=True, exist_ok=True)
    frame = snapshot.raw.set_index(TIMESTAMP_COL)
    for location, weather in snapshot.weather.items():
        renamed = weather.set_index(TIMESTAMP_COL).rename(
            columns=lambda c, loc=location: weather_feature_name(c, loc)
        )
        frame = frame.join(renamed, how="outer")
    write_parquet_atomic(frame.reset_index(), parquet, index=False)
    forecasts = _forecasts_frame(snapshot.forecasts)
    forecasts_path = _forecasts_path(parquet)
    if forecasts is not None:
        write_parquet_atomic(forecasts, forecasts_path, index=False)
    elif forecasts_path.exists():
        forecasts_path.unlink()
    write_text_atomic(json.dumps(snapshot.meta, indent=2), meta)
    logger.info("Saved %s input snapshot: %s", snapshot.builder, parquet)
    return parquet


def load_snapshot(
    inputs_dir: str | Path,
    builder: str,
    model_type: str,
    delivery_date: pd.Timestamp,
) -> InputSnapshot:
    """Read a snapshot written by :func:`save_snapshot`.

    Args:
        inputs_dir: ``serving.forecast.inputs_dir``.
        builder: ``live`` or ``archive``.
        model_type: The registered model it was built for.
        delivery_date: Delivery day ``D``.

    Returns:
        The snapshot.

    Raises:
        FileNotFoundError: If the snapshot does not exist.
    """
    parquet, meta = snapshot_paths(inputs_dir, builder, model_type, delivery_date)
    if not parquet.exists():
        day = pd.Timestamp(delivery_date).date()
        raise FileNotFoundError(
            f"no {builder} input snapshot of {model_type} for {day} ({parquet}) — "
            f"build it with `python -m src forecast --date {day} "
            f"--model-type {model_type}`"
        )
    frame = pd.read_parquet(parquet)
    stamps = pd.to_datetime(frame[TIMESTAMP_COL], utc=True)
    frame[TIMESTAMP_COL] = stamps.dt.as_unit("ns")
    weather_cols: dict[str, list[str]] = {}
    raw_cols = [TIMESTAMP_COL]
    for column in frame.columns.drop(TIMESTAMP_COL):
        try:
            location, _ = parse_weather_feature_name(column)
        except ValueError:
            raw_cols.append(column)
        else:
            weather_cols.setdefault(location, []).append(column)
    weather = {
        location: frame[[TIMESTAMP_COL, *columns]].rename(
            columns=lambda c: (
                c if c == TIMESTAMP_COL else parse_weather_feature_name(c)[1]
            )
        )
        for location, columns in weather_cols.items()
    }
    return InputSnapshot(
        delivery_date=pd.Timestamp(delivery_date).normalize(),
        builder=builder,  # type: ignore[arg-type]
        raw=frame[raw_cols],
        weather=weather,
        meta=json.loads(meta.read_text(encoding="utf-8")),
        forecasts=_read_forecasts(_forecasts_path(parquet)),
    )
