"""ingestion/forecasts/cache.py — caches of the forecast-feature history.

Layout under ``<raw_dir>/forecasts/``:

- ``previous_runs_{model}_day{lead}/{location}.csv`` (one ``CsvCache`` per
  model and lead; manifest items = variables);
- ``entsoe_load/load_forecast.csv`` (manifest items = ``load_mw``, required
  bidding zone).

``ingest_forecast_inputs`` (ingest) downloads on a miss; there is no
synthetic fallback. ``load_forecast_inputs`` (featurise, archive snapshots)
reads strictly offline and refuses a cache that does not cover the request.
"""

from __future__ import annotations

import logging
from functools import partial
from pathlib import Path

import pandas as pd

from src.common.columns import TIMESTAMP_COL
from src.common.forecast_inputs import ForecastInputs
from src.config.models import LOAD_COLUMN, PipelineConfig
from src.ingestion.cache import DEFAULT_REFRESH, CsvCache, RefreshPolicy, log_plan
from src.ingestion.forecasts.load_forecast import download_load_forecast_history
from src.ingestion.forecasts.previous_runs import (
    SOURCE_PREVIOUS_RUNS,
    download_previous_runs,
)
from src.ingestion.manifest import SOURCE_ENTSOE

MODULE_LOGGER_NAME = "src.ingestion.forecasts.cache"
logger = logging.getLogger(MODULE_LOGGER_NAME)

_LOAD_KEY = "load_forecast"


#: Format of the Previous Runs caches: v2 = values as published (v1
#: interpolated gaps up to 6 hours). Older entries are downloaded again.
PREVIOUS_RUNS_CACHE_FORMAT = 2


def previous_runs_cache(raw_dir: str | Path, model: str, lead_days: int) -> CsvCache:
    """The Previous Runs cache of one model and lead."""
    return CsvCache(
        Path(raw_dir) / "forecasts" / f"previous_runs_{model}_day{lead_days}",
        "variables",
        format_version=PREVIOUS_RUNS_CACHE_FORMAT,
    )


def load_forecast_cache(raw_dir: str | Path) -> CsvCache:
    """The ENTSO-E day-ahead load forecast cache."""
    return CsvCache(Path(raw_dir) / "forecasts" / "entsoe_load", "columns")


def ingest_forecast_inputs(
    cfg: PipelineConfig,
    raw_dir: str | Path,
    start: pd.Timestamp,
    end: pd.Timestamp,
    refresh: RefreshPolicy = DEFAULT_REFRESH,
) -> dict[str, str]:
    """Download or cache-hit the inputs of the enabled forecast leaves.

    A cache that does not cover the window is completed incrementally
    (``CsvCache.refresh_plan``).

    Args:
        cfg: Pipeline config (``features.forecast``, weather locations,
            bidding zone).
        raw_dir: Project raw-data directory.
        start: Range start (inclusive).
        end: Range end (inclusive).
        refresh: Refresh overlap and the full-refresh switch.

    Returns:
        ``{dataset: manifest source}`` for the source-consistency gate.

    Raises:
        RuntimeError / ValueError: If a download fails (never synthetic).
    """
    forecast = cfg.features.forecast
    sources: dict[str, str] = {}
    if forecast.weather.enabled:
        leaf = forecast.weather
        cache = previous_runs_cache(raw_dir, leaf.model, leaf.lead_days)
        require = {"model": leaf.model, "lead_days": leaf.lead_days}
        for location in cfg.features.weather.locations:
            entry = cache.entry(location)
            plan = cache.refresh_plan(
                entry,
                start,
                end,
                leaf.variables,
                source=SOURCE_PREVIOUS_RUNS,
                require=require,
                refresh=refresh,
            )
            if plan.is_hit:
                logger.info("Previous Runs cache hit for %s", location)
            else:
                log_plan(f"previous runs {location}", plan, entry)
                frame = cache.assemble(
                    location,
                    plan,
                    partial(
                        download_previous_runs,
                        location,
                        leaf.variables,
                        leaf.model,
                        leaf.lead_days,
                    ),
                )
                cache.write(
                    location,
                    frame[[TIMESTAMP_COL, *leaf.variables]],
                    SOURCE_PREVIOUS_RUNS,
                    list(leaf.variables),
                    extra=require,
                    window=plan.window,
                )
            sources[f"forecast/previous_runs/{location}"] = SOURCE_PREVIOUS_RUNS
    if forecast.load.enabled:
        cache = load_forecast_cache(raw_dir)
        zone = cfg.data.entsoe.bidding_zone
        entry = cache.entry(_LOAD_KEY)
        plan = cache.refresh_plan(
            entry,
            start,
            end,
            [LOAD_COLUMN],
            source=SOURCE_ENTSOE,
            require={"bidding_zone": zone},
            refresh=refresh,
        )
        if plan.is_hit:
            logger.info("Load forecast cache hit")
        else:
            log_plan("load forecast", plan, entry)
            frame = cache.assemble(
                _LOAD_KEY,
                plan,
                lambda a, b: download_load_forecast_history(cfg.data.entsoe, a, b),
            )
            cache.write(
                _LOAD_KEY,
                frame[[TIMESTAMP_COL, LOAD_COLUMN]],
                SOURCE_ENTSOE,
                [LOAD_COLUMN],
                extra={"bidding_zone": zone},
                window=plan.window,
            )
        sources["forecast/entsoe_load"] = SOURCE_ENTSOE
    return sources


def load_forecast_inputs(
    cfg: PipelineConfig,
    raw_dir: str | Path,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> ForecastInputs:
    """Read the enabled forecast leaves' inputs from the caches (no network).

    Args:
        cfg: Pipeline config.
        raw_dir: Project raw-data directory.
        start: Required range start (inclusive).
        end: Required range end (inclusive).

    Returns:
        The :class:`ForecastInputs`, clipped to ``[start, end]``.

    Raises:
        FileNotFoundError: If a needed cache entry is missing or does not
            cover the range, model, lead or variables (run ingest).
    """
    forecast = cfg.features.forecast
    weather: dict[str, pd.DataFrame] = {}
    if forecast.weather.enabled:
        leaf = forecast.weather
        cache = previous_runs_cache(raw_dir, leaf.model, leaf.lead_days)
        require = {"model": leaf.model, "lead_days": leaf.lead_days}
        for location in cfg.features.weather.locations:
            entry = cache.entry(location)
            if entry is None or not cache.covers(
                entry, start, end, leaf.variables, require=require
            ):
                raise FileNotFoundError(
                    f"no Previous Runs cache ({leaf.model}, day {leaf.lead_days}) "
                    f"covering {location} {start} .. {end} with "
                    f"{list(leaf.variables)} — run `make ingest`"
                )
            frame = cache.read(location, start, end)
            weather[location] = frame[[TIMESTAMP_COL, *leaf.variables]]
    load = None
    if forecast.load.enabled:
        cache = load_forecast_cache(raw_dir)
        entry = cache.entry(_LOAD_KEY)
        zone = cfg.data.entsoe.bidding_zone
        if entry is None or not cache.covers(
            entry, start, end, [LOAD_COLUMN], require={"bidding_zone": zone}
        ):
            raise FileNotFoundError(
                f"no load forecast cache covering {start} .. {end} for {zone} — "
                "run `make ingest`"
            )
        load = cache.read(_LOAD_KEY, start, end)[[TIMESTAMP_COL, LOAD_COLUMN]]
    return ForecastInputs(weather=weather, load=load)
