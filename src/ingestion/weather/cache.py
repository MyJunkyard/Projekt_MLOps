"""ingestion/weather/cache.py — Weather cache and ingestion orchestration.

Persistence for acquired weather data (per-location CSV + manifest with
full provenance) and the two pipeline entry points:

- :func:`ingest_weather` — called by ``ingestion/main.py``. Download-or-
  cache-hit per location; on download failure raises unless
  ``features.weather.allow_synthetic`` is explicitly true, in which case
  a WARNING-logged synthetic substitute (``source="synthetic"``) is
  cached instead.
- :func:`load_weather_cache` — called by ``features/main.py``. A pure
  cache reader: validates presence, source policy, and coverage before
  reading. The featurise stage never touches the network.
"""

import logging
from collections.abc import Sequence
from functools import partial
from pathlib import Path

import pandas as pd

from src.common.columns import TIMESTAMP_COL
from src.common.errors import ExternalServiceError, SyntheticDataRefusedError
from src.config.models import WeatherConfig
from src.ingestion.cache import (
    DEFAULT_REFRESH,
    CsvCache,
    RefreshPolicy,
    clip_to_window,
    log_plan,
)
from src.ingestion.manifest import SOURCE_SYNTHETIC
from src.ingestion.weather.locations import validate_location
from src.ingestion.weather.openmeteo import (
    SOURCE_OPEN_METEO,
    OpenMeteoError,
    download_weather,
)
from src.ingestion.weather.synthetic import generate_synthetic_weather

# Stable module name (not `__name__` — under `python -m` it is `"__main__"`
# and would bypass the configured src logger).
MODULE_LOGGER_NAME = "src.ingestion.weather.cache"
logger = logging.getLogger(MODULE_LOGGER_NAME)

_WEATHER_DIR_NAME = "weather"


def _weather_cache(raw_dir: str | Path) -> CsvCache:
    """The weather cache (one key per location) under ``raw_dir``."""
    return CsvCache(Path(raw_dir) / _WEATHER_DIR_NAME, "variables")


def ingest_weather(
    cfg: WeatherConfig,
    raw_dir: str | Path,
    start: pd.Timestamp,
    end: pd.Timestamp,
    refresh: RefreshPolicy = DEFAULT_REFRESH,
) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    """Download or cache-hit weather for every configured location.

    Called by ``ingestion/main.py``. For each location in
    ``cfg.locations``: reuse the cache when its manifest entry covers the
    requested range, variables, and source policy (the hit is clipped to
    ``[start, end]``); otherwise download what the cache lacks
    (``CsvCache.refresh_plan``) from Open-Meteo and persist CSV + manifest
    entry. A failed download
    raises unless ``cfg.allow_synthetic`` is true, in which case a
    WARNING-logged synthetic frame (manifest ``source="synthetic"``) is
    generated instead.

    Args:
        cfg: ``WeatherConfig`` with locations, variables, and the
            ``allow_synthetic`` flag.
        raw_dir: Project raw-data directory (cache lives under
            ``<raw_dir>/weather/``).
        start: Range start (inclusive).
        end: Range end (inclusive).
        refresh: Refresh overlap and the full-refresh switch.

    Returns:
        A ``(frames, sources)`` tuple: ``frames`` maps each location to
        its weather DataFrame (tz-aware UTC ``timestamp`` + float
        variable columns); ``sources`` maps each location to the
        manifest ``source`` value actually used (``"open-meteo"`` or
        ``"synthetic"``) so the caller can run the source-consistency
        gate.

    Raises:
        OpenMeteoError: If a download fails and ``allow_synthetic`` is
            false, or the download fails in a non-transient way (bad
            response payload).
    """
    cache = _weather_cache(raw_dir)
    frames: dict[str, pd.DataFrame] = {}
    sources: dict[str, str] = {}
    for location in cfg.locations:
        entry = cache.entry(location)
        entry_is_synthetic = bool(
            entry is not None and entry.get("source") == SOURCE_SYNTHETIC
        )
        plan = cache.refresh_plan(
            entry,
            start,
            end,
            cfg.variables,
            source=SOURCE_OPEN_METEO,
            refresh=refresh,
        )
        if plan.is_hit and entry_is_synthetic and not cfg.allow_synthetic:
            plan = cache.refresh_plan(
                None, start, end, cfg.variables, source=SOURCE_OPEN_METEO
            )
        if entry is not None and plan.is_hit:
            logger.info(
                "Weather cache hit for %s (source=%s)",
                location,
                entry["source"],
            )
            frames[location] = cache.read(location, start, end)
            # Report the cached source too, so the real/synthetic
            # consistency gate (ensure_consistent_sources) sees it.
            sources[location] = entry["source"]
            continue

        log_plan(f"weather {location}", plan, entry)
        cached_window = plan.window
        try:
            df = cache.assemble(
                location,
                plan,
                partial(download_weather, location, cfg.variables),
            )[[TIMESTAMP_COL, *cfg.variables]]
            source = SOURCE_OPEN_METEO
        except RuntimeError as exc:
            if not cfg.allow_synthetic:
                raise OpenMeteoError(
                    f"Weather download failed for {location!r} and "
                    "features.weather.allow_synthetic is false — fix the "
                    "connection/API or set the flag explicitly to generate "
                    "SYNTHETIC data (not valid for real training runs). "
                    f"Underlying error: {exc}",
                    transient=isinstance(exc, ExternalServiceError)
                    and exc.transient,
                ) from exc
            logger.warning(
                "Open-Meteo download failed for %s: %s", location, exc
            )
            logger.warning(
                "SYNTHETIC weather will be generated for %s — NOT valid "
                "for real training/evaluation runs.",
                location,
            )
            df = generate_synthetic_weather(
                start, end, [location], cfg.variables
            )[location]
            # Generated for whole days; keep only the requested window.
            df = clip_to_window(df, start, end)
            source = SOURCE_SYNTHETIC
            cached_window = (start, end)

        cache.write(
            location,
            df,
            source,
            [c for c in df.columns if c != TIMESTAMP_COL],
            window=cached_window,
        )
        frames[location] = clip_to_window(df, start, end)
        sources[location] = source
    return frames, sources


def load_weather_cache(
    raw_dir: str | Path,
    location: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    variables: Sequence[str],
    allow_synthetic: bool = False,
) -> pd.DataFrame:
    """Read one location's weather cache (pure reader — no network).

    Called by ``features/main.py``. Validates the manifest
    entry before reading: cache present, source policy, coverage of the
    requested range and variables. The frame is clipped to ``[start, end]``.

    Args:
        raw_dir: Project raw-data directory.
        location: Location key from ``weather.locations.LOCATION_COORDS``.
        start: Required range start (inclusive).
        end: Required range end (inclusive).
        variables: Required variable columns.
        allow_synthetic: Whether a ``source="synthetic"`` cache may be
            read (refused otherwise so synthetic data can never silently
            reach training features).

    Returns:
        The cached weather DataFrame (tz-aware UTC ``timestamp`` + float
        variable columns).

    Raises:
        ValueError: If the location is unknown, the cache is missing, or
            it does not cover the requested range/variables.
        SyntheticDataRefusedError: If the cached data is synthetic and
            ``allow_synthetic`` is false.
    """
    validate_location(location)
    cache = _weather_cache(raw_dir)
    entry = cache.entry(location)
    if entry is None:
        raise ValueError(
            f"No weather cache for {location!r} under {cache.directory} — run "
            "`python -m src ingest` with features.weather.level.enabled: true."
        )
    if entry.get("source") == SOURCE_SYNTHETIC and not allow_synthetic:
        raise SyntheticDataRefusedError(
            f"Weather cache for {location!r} is SYNTHETIC — refusing to "
            "build training/evaluation features from it. Re-run "
            "`python -m src ingest` with network access, or set "
            "features.weather.allow_synthetic: true explicitly."
        )
    if not cache.covers(entry, start, end, variables):
        raise ValueError(
            f"Weather cache for {location!r} does not cover "
            f"{pd.Timestamp(start)} .. {pd.Timestamp(end)} with variables "
            f"{variables} (cached range: {entry.get('date_range')}, "
            f"cached variables: {entry.get('variables')}) — re-run "
            "`python -m src ingest`."
        )
    df = cache.read(location, start, end)
    missing_columns = [c for c in variables if c not in df.columns]
    if missing_columns:
        raise ValueError(
            f"Weather cache for {location!r} is missing columns "
            f"{missing_columns} — re-run `python -m src ingest`."
        )
    logger.info("Loaded weather cache for %s (%d rows)", location, len(df))
    return df
