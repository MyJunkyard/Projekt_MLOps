"""serving/inputs.py — The information set of one day-ahead forecast.

Two builders produce the same :class:`~src.serving.snapshots.InputSnapshot`,
clipped to each series' cutoff (``serving.coverage``):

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
``D`` (:class:`~src.common.forecast_inputs.ForecastInputs`): the Previous
Runs weather of the pinned model and lead and the day-ahead load forecast,
from the lookback start to the end of ``D`` — from the training caches
(archive) or the store's newest vintage at the decision time (live).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from src.common.clock import ONE_HOUR, market_tz, origin_utc
from src.common.columns import TIMESTAMP_COL
from src.common.forecast_inputs import ForecastInputs
from src.common.paths import raw_prices_csv
from src.common.weather_names import parse_weather_feature_name, weather_feature_name
from src.config.models import LOAD_COLUMN, PipelineConfig
from src.features.raw import load_raw_data
from src.ingestion.forecasts.cache import load_forecast_inputs
from src.ingestion.forecasts.previous_runs import previous_runs_source
from src.ingestion.manifest import SOURCE_ENTSOE
from src.ingestion.weather import load_weather_cache
from src.ingestion.weather.forecast import SOURCE_OPEN_METEO_FORECAST
from src.serving.coverage import (
    WEATHER_LEAF,
    SeriesCutoff,
    delivery_day_hours,
    hour_grid,
    series_cutoffs,
    snapshot_start,
)
from src.serving.snapshots import Builder, InputSnapshot
from src.store import KIND_ACTUAL, KIND_FORECAST, InformationStore
from src.store.model import as_utc

MODULE_LOGGER_NAME = "src.serving.inputs"
logger = logging.getLogger(MODULE_LOGGER_NAME)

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
    raw = stored.loc[start:end, columns].reindex(hour_grid(start, end))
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
                hour_grid(start, end)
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
    grid = hour_grid(start, end)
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
    grid = hour_grid(start, delivery_day_hours(run_cfg, delivery_date)[-1])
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
