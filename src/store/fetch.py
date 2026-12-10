"""store/fetch.py — Fill the information store from ENTSO-E and Open-Meteo.

One fetch run (``python -m src store fetch``) downloads, for the delivery day
after today:

- **ENTSO-E actuals** of the feature lookback: prices (to the end of that
  delivery day, as they are published a day ahead), load, generation per
  source and the net flow per neighbour (up to now). Stored as ``actual``
  values of source ``entsoe``.
- **Open-Meteo forecast-API vintages** per weather location: the recent past
  the weather features read plus ``serving.forecast.weather_forecast_days``
  ahead. Stored whole as ``forecast`` values of source
  ``openmeteo_forecast``, never as actuals.
- **ENTSO-E day-ahead forecasts** (with
  ``serving.forecast.collect_entsoe_forecasts``): the total load forecast
  (6.1.B) and the wind/solar forecast (14.1.D) from today to the end of the
  delivery day. Stored whole as ``forecast`` values of source ``entsoe``
  under the actuals' series names (``load_mw``, ``wind_mw``, ``solar_mw``);
  the ``kind`` keeps them apart. The platform keeps only the latest version,
  so each fetch is a vintage. Collected for future features, not model
  inputs yet.

- **Forecast-feature inputs** of the config's ``features.forecast`` leaves:
  per location the Open-Meteo Previous Runs values of the pinned model and
  lead (source ``openmeteo_previous_runs_{model}_day{lead}``), from the
  lookback start to the end of the delivery day, and the ENTSO-E load
  forecast. Hours the API would fill from a fresher run (the
  ``previous_day{N}`` run does not exist yet) are not stored.

An hour of an ENTSO-E series is stored only once it is **complete**: all of
its quarter-hours for quarter-hourly data (:func:`complete_hours`), and every
production type of a generation source. A partly published hour therefore
never counts as known, which keeps the first-seen times (the publication
statistic of the availability study) honest. Nothing is filled, synthesised
or dropped as a row: missing values are simply not stored.

Every request group (prices and load, generation, each neighbour's flow,
each weather location, each ENTSO-E forecast) is fetched and stored on its
own, and its outcome is written to the fetch log; one failing group does not
stop the others.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

from src.common.clock import day_start_utc, delivery_dates, market_tz
from src.config.models import LOAD_COLUMN, PipelineConfig, flow_column
from src.features.lookback import required_history_hours, weather_history_hours
from src.ingestion.cross_border import download_flow_direction
from src.ingestion.entsoe import (
    PRICE_COLUMN,
    download_entsoe_data,
    download_generation_psr,
    download_load_forecast,
    download_wind_solar_forecast,
    map_generation_sources,
    redact_api_key,
)
from src.ingestion.forecasts.previous_runs import (
    download_previous_runs,
    model_last_run,
    previous_runs_source,
    proper_lead_hours,
)
from src.ingestion.manifest import SOURCE_ENTSOE
from src.ingestion.weather.forecast import (
    SOURCE_OPEN_METEO_FORECAST,
    download_weather_forecast,
)
from src.ingestion.weather.naming import weather_feature_name
from src.store.io import FETCH_LOG_COLUMNS, InformationStore
from src.store.model import KIND_ACTUAL, KIND_FORECAST, as_utc, to_records

MODULE_LOGGER_NAME = "src.store.fetch"
logger = logging.getLogger(MODULE_LOGGER_NAME)

_ONE_HOUR = pd.Timedelta(hours=1)
_ONE_DAY = pd.Timedelta(days=1)

#: A clock returning the current UTC time (injectable for tests).
Clock = Callable[[], pd.Timestamp]


def utc_now() -> pd.Timestamp:
    """The current time, tz-aware UTC."""
    return pd.Timestamp.now(tz="UTC")


# ---------------------------------------------------------------------------
# Hour completeness
# ---------------------------------------------------------------------------


def native_step(index: pd.DatetimeIndex) -> pd.Timedelta:
    """The publication step of a series: the median spacing, at most one hour.

    Args:
        index: Sorted timestamps of the non-missing values.

    Returns:
        The step (one hour for a single value or sparse data).
    """
    # Timedeltas, not ``asi8``: the integer unit follows the index (ns, us, …).
    spacing = pd.Series(index).diff().dropna()
    spacing = spacing[spacing > pd.Timedelta(0)]
    if spacing.empty:
        return _ONE_HOUR
    return min(pd.Timedelta(spacing.median()), _ONE_HOUR)


def complete_hours(frame: pd.DataFrame) -> pd.DataFrame:
    """Hourly means of the hours each column has completely.

    A column's step is its median spacing **per UTC day**
    (:func:`native_step`), so a series that changes resolution (ENTSO-E moved
    series from hourly to 15 min) keeps both parts; an hour is complete when
    it holds ``1h / step`` values (4 for quarter-hourly data, 1 for hourly).
    Incomplete hours are left out, never averaged.

    Args:
        frame: Values indexed by tz-aware UTC timestamps (any columns).

    Returns:
        A frame indexed by UTC hour starts (``timestamp``) with the same
        columns; NaN where a column's hour is incomplete or absent.
    """
    columns: dict[object, pd.Series] = {}
    for column in frame.columns:
        values = frame[column].dropna().astype(float)
        values = values[~values.index.duplicated(keep="last")].sort_index()
        if values.empty:
            continue
        days = values.index.floor("D")
        per_day = {
            day: max(1, round(_ONE_HOUR / native_step(part.index)))
            for day, part in values.groupby(days)
        }
        grouped = values.groupby(values.index.floor("h"))
        means, counts = grouped.mean(), grouped.count()
        expected = pd.Series(
            [per_day[hour.floor("D")] for hour in counts.index], index=counts.index
        )
        columns[column] = means[counts == expected]
    if not columns:
        empty = pd.DataFrame(columns=frame.columns, dtype=float)
        empty.index = pd.DatetimeIndex([], tz="UTC", name="timestamp")
        return empty
    out = pd.DataFrame(columns).sort_index()
    out.index.name = "timestamp"
    return out


# ---------------------------------------------------------------------------
# The fetch window
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FetchWindow:
    """What one fetch run asks for.

    Attributes:
        delivery_date: The delivery day the inputs are for (tomorrow, local).
        start: First UTC hour of the ENTSO-E queries.
        end: Last UTC hour (the end of ``delivery_date``: prices are known a
            day ahead; actuals simply stop at the present).
        forecast_start: First UTC hour of the ENTSO-E forecast queries (the
            start of today, local).
        weather_past_days: ``past_days`` of the forecast-API request.
        weather_forecast_days: Days after today of the forecast-API request.
    """

    delivery_date: pd.Timestamp
    start: pd.Timestamp
    end: pd.Timestamp
    weather_past_days: int
    weather_forecast_days: int
    forecast_start: pd.Timestamp


def fetch_window(
    cfg: PipelineConfig, now: pd.Timestamp, days: int | None = None
) -> FetchWindow:
    """The window of a fetch run at ``now``.

    Args:
        cfg: Pipeline config (features, zone, ``serving.forecast``).
        now: The current time.
        days: Override: fetch only the last ``days`` days (the availability
            probe); ``None`` = the feature lookback of tomorrow's delivery
            day, widened by ``serving.forecast.max_stale_hours``.

    Returns:
        The :class:`FetchWindow`.

    Raises:
        ValueError: If ``days`` is not positive.
    """
    forecast = cfg.serving.forecast
    tz = market_tz(cfg.data.entsoe.bidding_zone)
    now = as_utc(now)
    delivery = delivery_dates(pd.DatetimeIndex([now]), tz)[0] + _ONE_DAY
    day_start = day_start_utc([delivery], tz)[0]
    end = day_start_utc([delivery + _ONE_DAY], tz)[0] - _ONE_HOUR
    if days is not None:
        if days < 1:
            raise ValueError(f"days must be >= 1, got {days}")
        start = (now - days * _ONE_DAY).floor("h")
        past_days = days
    else:
        history = required_history_hours(
            cfg.features, cfg.temporal, forecast.max_stale_hours
        )
        start = day_start - history * _ONE_HOUR
        weather_hours = weather_history_hours(cfg.features, cfg.temporal)
        # Hours before today's start; today itself is always in the response.
        before_today = max(weather_hours - 24, 0)
        past_days = forecast.weather_past_days or max(1, math.ceil(before_today / 24))
    return FetchWindow(
        delivery_date=delivery,
        start=start,
        end=end,
        weather_past_days=min(past_days, 70),
        weather_forecast_days=forecast.weather_forecast_days,
        forecast_start=day_start_utc([delivery - _ONE_DAY], tz)[0],
    )


# ---------------------------------------------------------------------------
# Request groups
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FetchGroup:
    """One request group: its name, kind, source and download function.

    ``download(window)`` returns a wide hourly frame (``timestamp`` + one
    column per series, NaN where unknown).
    """

    name: str
    kind: str
    source: str
    download: Callable[[FetchWindow], pd.DataFrame]


def _wide(hourly: pd.DataFrame) -> pd.DataFrame:
    """An hour-indexed frame as ``timestamp`` + columns."""
    out = hourly.copy()
    out.index.name = "timestamp"
    return out.reset_index()


def _prices_group(cfg: PipelineConfig) -> FetchGroup:
    """Prices (and load when enabled)."""
    include_load = cfg.features.external.load.enabled

    def download(window: FetchWindow) -> pd.DataFrame:
        raw = download_entsoe_data(
            cfg.data.entsoe,
            include_load=include_load,
            start=window.start,
            end=window.end,
        )
        indexed = raw.set_index(pd.DatetimeIndex(raw["timestamp"]))
        columns = [PRICE_COLUMN, *([LOAD_COLUMN] if include_load else [])]
        return _wide(complete_hours(indexed[columns]))

    name = "prices_load" if include_load else "prices"
    return FetchGroup(name, KIND_ACTUAL, SOURCE_ENTSOE, download)


def _generation_group(cfg: PipelineConfig) -> FetchGroup:
    """Generation per configured source (every production type complete)."""
    sources = cfg.features.external.generation.sources

    def download(window: FetchWindow) -> pd.DataFrame:
        psr = download_generation_psr(cfg.data.entsoe, window.start, window.end)
        if psr.empty:
            return pd.DataFrame(columns=["timestamp"])
        mapped = map_generation_sources(complete_hours(psr), sources, require_all=True)
        return _wide(mapped)

    return FetchGroup("generation", KIND_ACTUAL, SOURCE_ENTSOE, download)


def _flow_group(cfg: PipelineConfig, zone: str) -> FetchGroup:
    """Net import from one neighbour (both directions complete)."""
    home = cfg.data.entsoe.bidding_zone

    def download(window: FetchWindow) -> pd.DataFrame:
        directions = []
        for origin, target in ((zone, home), (home, zone)):
            raw = download_flow_direction(
                cfg.data.entsoe, origin, target, window.start, window.end
            )
            hourly = complete_hours(raw)
            directions.append(
                hourly.iloc[:, 0] if hourly.shape[1] else pd.Series(dtype=float)
            )
        imports, exports = directions
        net = imports.sub(exports)  # an hour missing in either direction -> NaN
        frame = pd.DataFrame({flow_column(zone): net})
        frame.index = pd.DatetimeIndex(frame.index, name="timestamp")
        return _wide(frame)

    return FetchGroup(f"cross_border:{zone}", KIND_ACTUAL, SOURCE_ENTSOE, download)


def _weather_group(cfg: PipelineConfig, location: str) -> FetchGroup:
    """One weather location's forecast-API vintage."""
    variables = cfg.features.weather.variables

    def download(window: FetchWindow) -> pd.DataFrame:
        frame = download_weather_forecast(
            location,
            variables,
            window.weather_past_days,
            window.weather_forecast_days,
        )
        return frame.rename(
            columns={v: weather_feature_name(v, location) for v in variables}
        )

    return FetchGroup(
        f"weather:{location}", KIND_FORECAST, SOURCE_OPEN_METEO_FORECAST, download
    )


#: Generation sources of the ENTSO-E wind/solar forecast.
FORECAST_SOURCES = ("wind", "solar")

#: Name prefix of the ENTSO-E forecast groups (in the fetch log).
FORECAST_GROUP_PREFIX = "forecast:"


def _load_forecast_group(cfg: PipelineConfig) -> FetchGroup:
    """The day-ahead total load forecast."""

    def download(window: FetchWindow) -> pd.DataFrame:
        raw = download_load_forecast(cfg.data.entsoe, window.forecast_start, window.end)
        return _wide(complete_hours(raw))

    return FetchGroup(
        f"{FORECAST_GROUP_PREFIX}load", KIND_FORECAST, SOURCE_ENTSOE, download
    )


def _wind_solar_forecast_group(cfg: PipelineConfig) -> FetchGroup:
    """The day-ahead wind and solar forecast (every production type complete)."""

    def download(window: FetchWindow) -> pd.DataFrame:
        psr = download_wind_solar_forecast(
            cfg.data.entsoe, window.forecast_start, window.end
        )
        mapped = map_generation_sources(
            complete_hours(psr), FORECAST_SOURCES, require_all=True
        )
        return _wide(mapped)

    return FetchGroup(
        f"{FORECAST_GROUP_PREFIX}wind_solar", KIND_FORECAST, SOURCE_ENTSOE, download
    )


def _previous_runs_group(cfg: PipelineConfig, location: str) -> FetchGroup:
    """One location's Previous Runs forecasts (``forecast.weather``).

    Only hours whose ``previous_day{N}`` run exists are kept: for later hours
    the API serves the newest run, which training never saw.
    """
    leaf = cfg.features.forecast.weather

    def download(window: FetchWindow) -> pd.DataFrame:
        frame = download_previous_runs(
            location,
            leaf.variables,
            leaf.model,
            leaf.lead_days,
            window.start,
            window.end,
        )
        last_run, interval = model_last_run(leaf.model)
        keep = proper_lead_hours(frame["timestamp"], leaf.lead_days, last_run, interval)
        return frame.loc[keep].rename(
            columns={v: weather_feature_name(v, location) for v in leaf.variables}
        )

    return FetchGroup(
        f"{FORECAST_GROUP_PREFIX}previous_runs:{location}",
        KIND_FORECAST,
        previous_runs_source(leaf.model, leaf.lead_days),
        download,
    )


def fetch_groups(
    cfg: PipelineConfig,
    *,
    actuals: bool = True,
    weather: bool = True,
    forecasts: bool = True,
    collect: bool = True,
) -> list[FetchGroup]:
    """The request groups the config's enabled leaves need.

    Args:
        cfg: Pipeline config (a model's features for a forecast run).
        actuals: Include the ENTSO-E actuals groups.
        weather: Include the weather groups (only when ``weather.level`` is
            enabled).
        forecasts: Include the forecast groups: the inputs of the enabled
            ``features.forecast`` leaves and, with ``collect``, the ENTSO-E
            forecast collection.
        collect: Include the ENTSO-E forecast collection (load, wind/solar;
            only with ``serving.forecast.collect_entsoe_forecasts``).

    Returns:
        The groups, prices first.
    """
    groups: list[FetchGroup] = []
    external = cfg.features.external
    if actuals:
        groups.append(_prices_group(cfg))
        if external.generation.enabled:
            groups.append(_generation_group(cfg))
        if external.cross_border.enabled:
            groups.extend(_flow_group(cfg, z) for z in external.cross_border.neighbours)
    if weather and cfg.features.weather.level.enabled:
        groups.extend(
            _weather_group(cfg, loc) for loc in cfg.features.weather.locations
        )
    if forecasts:
        leaves = cfg.features.forecast
        if leaves.weather.enabled:
            groups.extend(
                _previous_runs_group(cfg, loc) for loc in cfg.features.weather.locations
            )
        collecting = collect and cfg.serving.forecast.collect_entsoe_forecasts
        if collecting or leaves.load.enabled:
            groups.append(_load_forecast_group(cfg))
        if collecting:
            groups.append(_wind_solar_forecast_group(cfg))
    return groups


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FetchSummary:
    """The outcome of a fetch run.

    Attributes:
        window: What was requested.
        log: The fetch-log entries written (one per group).
    """

    window: FetchWindow
    log: pd.DataFrame

    @property
    def failed(self) -> bool:
        """Whether any group failed."""
        return bool((self.log["status"] != "ok").any())


def _log_entry(
    fetch_time: pd.Timestamp, group: FetchGroup, **values: object
) -> dict[str, object]:
    """A fetch-log row with defaults for the unset fields."""
    entry: dict[str, object] = {
        "fetch_time": fetch_time,
        "knowledge_time": pd.NaT,
        "source": group.source,
        "group": group.name,
        "status": "ok",
        "rows_received": 0,
        "rows_written": 0,
        "valid_end": pd.NaT,
        "error": "",
    }
    entry.update(values)
    return entry


def _fetch_group(
    group: FetchGroup,
    window: FetchWindow,
    store: InformationStore,
    clock: Clock,
    attempts: int,
    pause_seconds: float,
) -> tuple[pd.DataFrame, int, pd.Timestamp]:
    """Download and store one group, retrying a failed download.

    Returns:
        ``(records, rows written, knowledge time)``.

    Raises:
        Exception: The last download error after ``attempts`` tries.
    """
    for attempt in range(1, max(attempts, 1) + 1):
        try:
            frame = group.download(window)
            break
        except Exception as exc:  # noqa: BLE001 - retried, then re-raised
            if attempt >= attempts:
                raise
            logger.warning(
                "store fetch %s attempt %d/%d failed (%s); retrying in %.0f s",
                group.name,
                attempt,
                attempts,
                redact_api_key(f"{type(exc).__name__}: {exc}"),
                pause_seconds,
            )
            time.sleep(pause_seconds)
    knowledge_time = as_utc(clock())
    records = to_records(frame, group.kind, group.source, knowledge_time)
    return records, store.append(records), knowledge_time


def run_fetch(
    cfg: PipelineConfig,
    store: InformationStore,
    groups: list[FetchGroup],
    *,
    days: int | None = None,
    clock: Clock = utc_now,
    attempts: int = 2,
    retry_pause_seconds: float = 10.0,
) -> FetchSummary:
    """Download every group, store what is new, and log the outcome.

    The ``knowledge_time`` of a group's records is the clock reading right
    after its download returned. A failing group is retried (ENTSO-E answers
    transient 5xx, e.g. 599, every few runs); its last error is logged.

    Args:
        cfg: Pipeline config.
        store: The information store.
        groups: Request groups (:func:`fetch_groups`).
        days: Window override (:func:`fetch_window`).
        clock: Current-time source.
        attempts: Tries per group (>= 1).
        retry_pause_seconds: Pause before a retry.

    Returns:
        The :class:`FetchSummary`.
    """
    fetch_time = as_utc(clock())
    window = fetch_window(cfg, fetch_time, days)
    logger.info(
        "Store fetch for delivery day %s: ENTSO-E %s .. %s, weather past_days=%d "
        "forecast_days=%d",
        window.delivery_date.date(),
        window.start,
        window.end,
        window.weather_past_days,
        window.weather_forecast_days,
    )
    entries = []
    for group in groups:
        try:
            records, written, knowledge_time = _fetch_group(
                group, window, store, clock, attempts, retry_pause_seconds
            )
        except Exception as exc:  # noqa: BLE001 - one group must not stop the rest
            message = redact_api_key(f"{type(exc).__name__}: {exc}")
            logger.error("store fetch %s failed: %s", group.name, message)
            entries.append(_log_entry(fetch_time, group, status="error", error=message))
            continue
        valid_end = records["valid_time"].max() if len(records) else pd.NaT
        logger.info(
            "store fetch %s: %d values received, %d new (last hour %s)",
            group.name,
            len(records),
            written,
            valid_end,
        )
        entries.append(
            _log_entry(
                fetch_time,
                group,
                knowledge_time=knowledge_time,
                rows_received=len(records),
                rows_written=written,
                valid_end=valid_end,
            )
        )
    log = pd.DataFrame(entries, columns=FETCH_LOG_COLUMNS)
    store.log_fetch(log)
    return FetchSummary(window=window, log=log)
