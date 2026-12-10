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
from pathlib import Path

import pandas as pd

from src.config.models import LOAD_COLUMN, PipelineConfig
from src.ingestion.cache import CsvCache, clip_to_window
from src.ingestion.forecasts import ForecastInputs
from src.ingestion.forecasts.load_forecast import download_load_forecast_history
from src.ingestion.forecasts.previous_runs import (
    SOURCE_PREVIOUS_RUNS,
    download_previous_runs,
)
from src.ingestion.manifest import SOURCE_ENTSOE

MODULE_LOGGER_NAME = "src.ingestion.forecasts.cache"
logger = logging.getLogger(MODULE_LOGGER_NAME)

_LOAD_KEY = "load_forecast"


def previous_runs_cache(raw_dir: str | Path, model: str, lead_days: int) -> CsvCache:
    """The Previous Runs cache of one model and lead."""
    return CsvCache(
        Path(raw_dir) / "forecasts" / f"previous_runs_{model}_day{lead_days}",
        "variables",
    )


def load_forecast_cache(raw_dir: str | Path) -> CsvCache:
    """The ENTSO-E day-ahead load forecast cache."""
    return CsvCache(Path(raw_dir) / "forecasts" / "entsoe_load", "columns")


def ingest_forecast_inputs(
    cfg: PipelineConfig,
    raw_dir: str | Path,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> dict[str, str]:
    """Download or cache-hit the inputs of the enabled forecast leaves.

    Args:
        cfg: Pipeline config (``features.forecast``, weather locations,
            bidding zone).
        raw_dir: Project raw-data directory.
        start: Range start (inclusive).
        end: Range end (inclusive).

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
            if entry is None or not cache.covers(
                entry, start, end, leaf.variables, require=require
            ):
                frame = download_previous_runs(
                    location, leaf.variables, leaf.model, leaf.lead_days, start, end
                )
                cache.write(
                    location,
                    clip_to_window(frame, start, end),
                    SOURCE_PREVIOUS_RUNS,
                    list(leaf.variables),
                    extra=require,
                    window=(start, end),
                )
            else:
                logger.info("Previous Runs cache hit for %s", location)
            sources[f"forecast/previous_runs/{location}"] = SOURCE_PREVIOUS_RUNS
    if forecast.load.enabled:
        cache = load_forecast_cache(raw_dir)
        zone = cfg.data.entsoe.bidding_zone
        entry = cache.entry(_LOAD_KEY)
        if entry is None or not cache.covers(
            entry, start, end, [LOAD_COLUMN], require={"bidding_zone": zone}
        ):
            frame = download_load_forecast_history(cfg.data.entsoe, start, end)
            cache.write(
                _LOAD_KEY,
                clip_to_window(frame, start, end),
                SOURCE_ENTSOE,
                [LOAD_COLUMN],
                extra={"bidding_zone": zone},
                window=(start, end),
            )
        else:
            logger.info("Load forecast cache hit")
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
            weather[location] = frame[["timestamp", *leaf.variables]]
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
        load = cache.read(_LOAD_KEY, start, end)[["timestamp", LOAD_COLUMN]]
    return ForecastInputs(weather=weather, load=load)
