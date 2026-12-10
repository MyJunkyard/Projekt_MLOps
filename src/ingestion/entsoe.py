"""ingestion/entsoe.py — ENTSO-E data acquisition.

Downloads day-ahead prices, actual load, and actual generation per type
for the Polish (PL) bidding zone from the ENTSO-E Transparency Platform
via the entsoe-py client, for the ingest window
(``src/ingestion/window.py``). Prices/load and generation each have a
cache under ``<raw_dir>/entsoe/``; an entry is reused only for the same
bidding zone. Falls back to synthetic data generation when no API key is
available and ``data.entsoe.allow_synthetic`` is true.

Generation mix — deployment-leakage note: the actual
generation per type is only published with a real-time lag (~1h). The
raw ``{source}_mw`` columns stored here are therefore **aligned to
their availability** by the featurise stage (the ``availability_lag_hours``
of ``features.external.generation`` → ``{source}_mw_lag{L}h``) before they
can become model features; the
raw current-hour values never reach the feature superset.

The day-ahead load forecast (article 6.1.B) and wind/solar forecast
(14.1.D) are downloaded by :func:`download_load_forecast` and
:func:`download_wind_solar_forecast` for the information store
(``src.store``), which collects them as vintages.

TODO: Stage 5 - day-ahead forecast features (load, wind/solar) trained on the
collected vintages, as an alternative to the lagged actuals (EXP-005).
"""

import logging
import os
import re
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from entsoe import EntsoePandasClient as EntsoeClient
from entsoe.exceptions import NoMatchingDataError
from requests import ConnectionError as RequestsConnectionError
from requests import HTTPError, RequestException, Timeout

from src.common.clock import market_tz
from src.config.models import LOAD_COLUMN, EntsoeConfig, ExternalGenerationConfig
from src.ingestion.cache import (
    DEFAULT_REFRESH,
    CsvCache,
    RefreshPolicy,
    clip_to_window,
    log_plan,
)
from src.ingestion.manifest import SOURCE_ENTSOE, SOURCE_SYNTHETIC
from src.ingestion.window import IngestWindow, ingest_window

# Stable module name (not `__name__` — under `python -m` it is `"__main__"`
# and would bypass the configured src logger).
MODULE_LOGGER_NAME = "src.ingestion.entsoe"
logger = logging.getLogger(MODULE_LOGGER_NAME)

#: Lowercase substrings used to map entsoe-py per-PSR-type column names
#: (e.g. ``"Wind Offshore"``, ``"Fossil Hard coal"``) to the configured
#: generation sources. A source matches a column when any pattern is a
#: substring of the lowercased column name; multiple matches are summed.
PSR_TYPE_PATTERNS: dict[str, tuple[str, ...]] = {
    "wind": ("wind",),
    "solar": ("solar",),
    "coal": ("hard coal", "brown coal", "lignite", "coal"),
    "gas": ("fossil gas", "gas"),
    "nuclear": ("nuclear",),
    "hydro": ("hydro",),
}

_ONE_HOUR = pd.Timedelta(hours=1)

#: Tries per chunk query; the platform answers transient 5xx (e.g. 599).
CHUNK_ATTEMPTS = 4
#: Pause before a chunk retry.
CHUNK_RETRY_PAUSE_SECONDS = 20.0
#: Seconds a single HTTP request may take (connect and each read). Without
#: it a connection that died (e.g. across a machine sleep) waits forever; a
#: timeout is transient, so the chunk is retried.
REQUEST_TIMEOUT_SECONDS = 120


def entsoe_client(api_key: str) -> EntsoeClient:
    """An entsoe-py client with the request timeout set."""
    return EntsoeClient(api_key=api_key, timeout=REQUEST_TIMEOUT_SECONDS)

#: entsoe-py puts the API key into request URLs (``securityToken=...``), and
#: ``requests`` errors quote the URL — it must never reach a log or traceback.
_TOKEN_IN_URL = re.compile(r"(securityToken=)[^&\s]+")

_GENERATION_CACHE_DIR_NAME = "entsoe/generation"
_GENERATION_KEY = "generation"

_PRICES_CACHE_DIR_NAME = "entsoe/prices"
_PRICES_KEY = "prices"
PRICE_COLUMN = "price_eur_mwh"


class InvalidBiddingZoneError(ValueError):
    """Configured ``data.entsoe.bidding_zone`` is not a valid ENTSO-E Area.

    Subclasses ``ValueError`` so generic ``except ValueError`` fallback
    paths match it, while letting callers distinguish a config error
    (must never fall back to synthetic data) from a missing API key via
    ``except InvalidBiddingZoneError`` before the generic handler.
    """


class MissingApiKeyError(ValueError):
    """No usable ENTSO-E API key found for the current runtime.

    Subclasses ``ValueError`` so generic ``except ValueError`` handlers
    match it, while letting callers trigger the synthetic-data
    fallback *only* for this cause. Query/network failures raise plain
    ``ValueError`` and must never fall back to synthetic data — silently
    fabricating training data on a transient outage would poison runs.

    Single key source per runtime (no dual lookup): Docker Compose sets
    ``ENTSOE_API_TOKEN_FILE`` and the key is read from that secret file;
    local runs set ``ENTSOE_API_KEY`` and the key is read from the env
    var. Setting both at once is a configuration error and raises.
    """


def _read_api_key() -> str:
    """Read the ENTSO-E API key from the single configured source.

    Single key source per runtime (no dual lookup): Docker Compose sets
    ``ENTSOE_API_TOKEN_FILE`` and the key is read from that secret file;
    local runs set ``ENTSOE_API_KEY`` and the key is read from the env
    var. Setting both at once is a configuration error.

    The key itself is never logged — only its source is reported at DEBUG.

    Returns:
        The stripped API key, or an empty string when neither
        ``ENTSOE_API_KEY`` nor ``ENTSOE_API_TOKEN_FILE`` yields one.

    Raises:
        ValueError: If both sources are set at once, or if
            ``ENTSOE_API_TOKEN_FILE`` points to an unreadable file.
    """
    env_key = os.environ.get("ENTSOE_API_KEY", "").strip()
    secret_path = os.environ.get("ENTSOE_API_TOKEN_FILE", "").strip()
    if env_key and secret_path:
        logger.error(
            "Both ENTSOE_API_KEY and ENTSOE_API_TOKEN_FILE are set; "
            "configure exactly one key source"
        )
        raise ValueError(
            "Both ENTSOE_API_KEY and ENTSOE_API_TOKEN_FILE are set — "
            "configure exactly one ENTSO-E API key source."
        )
    if secret_path:
        try:
            api_key = Path(secret_path).read_text(encoding="utf-8").strip()
        except OSError as exc:
            logger.error("Unable to read ENTSOE secret file: %s", secret_path)
            raise ValueError(
                f"Unable to read ENTSOE secret file: {secret_path}"
            ) from exc
        if api_key:
            logger.debug("Using ENTSO-E API key from secret file %s", secret_path)
            return api_key
        logger.debug("ENTSOE secret file %s is empty", secret_path)
        return ""
    if env_key:
        logger.debug("Using ENTSO-E API key from ENTSOE_API_KEY env var")
        return env_key
    logger.debug("No ENTSO-E API key in env and no secret file configured")
    return ""


def _resolve_bidding_zone(zone: str) -> str:
    """Validate the configured zone against the bundled Area enum.

    This is the authoritative gate: ``entsoe.mappings.Area`` ships with
    ``entsoe-py`` so the check is offline and cannot drift from the
    installed client version (unlike a hardcoded string comparison).

    Args:
        zone: ``data.entsoe.bidding_zone`` value (whitespace/case are
            normalized here, so direct callers need not pre-normalize;
            the ``EntsoeConfig`` validator applies the same rule).

    Returns:
        The normalized (stripped, uppercased) zone code, unchanged otherwise.

    Raises:
        InvalidBiddingZoneError: If the zone is not a known ENTSO-E Area
            code (e.g. ``PSE``, the TSO name — the code for Poland is ``PL``).
    """
    from entsoe.mappings import Area

    normalized = zone.strip().upper()
    if Area.has_code(normalized):
        area = Area[normalized]
        logger.debug("Resolved bidding zone %s to EIC code %s", normalized, area.value)
        return normalized
    logger.error(
        "Invalid bidding zone %r (not a known ENTSO-E Area code)", normalized
    )
    pl_area = Area.__members__.get("PL")
    eic_hint = f", EIC {pl_area.value}" if pl_area is not None else ""
    raise InvalidBiddingZoneError(
        f"invalid data.entsoe.bidding_zone {normalized!r}: not a known ENTSO-E "
        "Area code (e.g. 'PSE' is the TSO name — use 'PL' for Poland"
        f"{eic_hint}). Check data.entsoe.bidding_zone in "
        "params.yaml."
    )

def _resolve_area_tz(zone: str) -> str:
    """Return the IANA timezone of an ENTSO-E bidding zone (PL → Europe/Warsaw)."""
    return market_tz(zone)


def _entsoe_query_bounds(
    start: pd.Timestamp, end: pd.Timestamp, area_tz: str
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Express query bounds in the bidding zone's local tz for entsoe-py.

    entsoe-py's ``EntsoePandasClient.query_*`` does
    ``df.tz_convert(area.tz).truncate(before=start, after=end)`` internally.
    pandas' ``truncate``/``slice_locs`` compares the ``tzinfo`` objects of
    the two bounds (``tz_compare``) and raises
    ``ValueError("Both dates must have the same UTC offset")`` when they
    differ — e.g. ``start=2026-01-01+00:00`` (UTC) vs
    ``end=2026-10-02+02:00`` (CEST). Passing both bounds already in
    ``area_tz`` keeps the comparison in one zone so it succeeds across DST
    boundaries. The wire format is unaffected (``_datetime_to_str`` converts
    to UTC either way — the same instant is requested), and every returned
    frame is still normalized to UTC at our boundary, so stored data stays
    UTC end-to-end. Naive inputs are assumed to already be UTC.
    """

    def _in_area_tz(stamp: pd.Timestamp) -> pd.Timestamp:
        stamp = pd.Timestamp(stamp)
        if stamp.tzinfo is None:
            stamp = stamp.tz_localize("UTC")
        return stamp.tz_convert(area_tz)

    return _in_area_tz(start), _in_area_tz(end)


def query_bounds_for(
    entsoe: EntsoeConfig,
    start: pd.Timestamp | None,
    end: pd.Timestamp | None,
    area_tz: str,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Query bounds in ``area_tz``; a missing bound comes from the ingest window.

    Args:
        entsoe: ``EntsoeConfig`` (``start_date`` / ``end_date``).
        start: Range start, or ``None`` for the window start.
        end: Range end (inclusive), or ``None`` for the window end.
        area_tz: IANA tz of the queried area.

    Returns:
        ``(start, end)`` expressed in ``area_tz``.
    """
    if start is None or end is None:
        window = ingest_window(entsoe)
        start = window.start if start is None else start
        end = window.end if end is None else end
    return _entsoe_query_bounds(start, end, area_tz)


def _as_utc_index(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize a returned entsoe-py frame's index to UTC (no-op when naive)."""
    if isinstance(frame.index, pd.DatetimeIndex) and frame.index.tz is not None:
        return frame.tz_convert("UTC")
    return frame


def redact_api_key(text: str) -> str:
    """Replace the API key in any ENTSO-E request URL quoted in ``text``."""
    return _TOKEN_IN_URL.sub(r"\g<1>***", text)


def _request_failed(label: str, area: str, exc: RequestException) -> ValueError:
    """A token-free query error for an HTTP/network failure.

    Raise it ``from None``: chaining the original exception would put the
    request URL — and with it the API key — back into the traceback.
    """
    message = (
        f"ENTSO-E {label} request failed for {area!r} "
        f"({type(exc).__name__}): {redact_api_key(str(exc))}"
    )
    logger.error(message)
    return ValueError(message)


def _is_transient(exc: RequestException) -> bool:
    """A network error or a 5xx answer (worth retrying); 4xx are not."""
    if isinstance(exc, (RequestsConnectionError, Timeout)):
        return True
    response = exc.response if isinstance(exc, HTTPError) else None
    return response is not None and response.status_code >= 500


def _sleep(seconds: float) -> None:
    """``time.sleep`` (a seam for tests)."""
    time.sleep(seconds)


def _query_with_retries(
    query: Callable[[pd.Timestamp, pd.Timestamp], pd.Series | pd.DataFrame],
    start: pd.Timestamp,
    end: pd.Timestamp,
    label: str,
    area: str,
) -> pd.Series | pd.DataFrame:
    """Run one chunk query, retrying transient HTTP/network errors.

    Raises:
        RequestException: The last error, after :data:`CHUNK_ATTEMPTS` tries
            or at once for a non-transient one.
    """
    for attempt in range(1, CHUNK_ATTEMPTS + 1):
        try:
            return query(start, end)
        except RequestException as exc:
            if attempt == CHUNK_ATTEMPTS or not _is_transient(exc):
                raise
            logger.warning(
                "ENTSO-E %s %s attempt %d/%d failed (%s); retrying in %.0f s",
                label,
                area,
                attempt,
                CHUNK_ATTEMPTS,
                redact_api_key(str(exc)),
                CHUNK_RETRY_PAUSE_SECONDS,
            )
            _sleep(CHUNK_RETRY_PAUSE_SECONDS)
    raise AssertionError("unreachable")  # pragma: no cover


def _require_api_key() -> str:
    """The ENTSO-E API key, or :class:`MissingApiKeyError` when none is set.

    Raises:
        MissingApiKeyError: If no key is configured (callers may fall back
            to synthetic data only for this cause, gated by
            ``data.entsoe.allow_synthetic``).
    """
    api_key = _read_api_key()
    if not api_key:
        logger.error("ENTSOE API key missing (no usable key found)")
        raise MissingApiKeyError(
            "No ENTSO-E API key configured (set ENTSOE_API_KEY locally or "
            "ENTSOE_API_TOKEN_FILE in Docker). "
            "Falling back to synthetic data."
        )
    return api_key


def query_in_year_chunks(
    query: Callable[[pd.Timestamp, pd.Timestamp], pd.Series | pd.DataFrame],
    start: pd.Timestamp,
    end: pd.Timestamp,
    area_tz: str,
    label: str,
    area: str,
    *,
    skip_empty_chunks: bool = False,
) -> pd.DataFrame:
    """Run an entsoe-py query in calendar-year chunks; UTC, clipped, deduped.

    Multi-year hourly queries time out in one call, so the window is split
    at calendar-year boundaries (in ``area_tz``). The window is a range of
    whole hours, both ends inclusive: ENTSO-E treats a query end as
    exclusive, so each chunk is queried up to one hour past its end and every
    row before that point is kept — the last hour arrives complete, also when
    the data is quarter-hourly. Each chunk's index is normalized to UTC and
    clipped with a boolean mask (no ``truncate``/``tz_compare``, so
    over-wide responses cannot leak outside the requested range); chunks are
    concatenated, sorted, and de-duplicated on the timestamp (last wins).

    Args:
        query: ``query(chunk_start, chunk_end)`` returning a Series or
            DataFrame indexed by timestamp (entsoe-py's return shapes).
        start: Window start, expressed in ``area_tz``
            (see :func:`_entsoe_query_bounds`).
        end: Window end, expressed in ``area_tz``.
        area_tz: IANA tz of the queried area (chunk boundaries).
        label: Query name for logs and errors (``"generation"``, ...).
        area: Queried area for logs and errors (``"PL"``, ``"CZ->PL"``).
        skip_empty_chunks: Treat ``NoMatchingDataError`` on a chunk as "no
            data for this year" (WARNING) instead of failing.

    Returns:
        The concatenated frame (a Series becomes a single-column frame),
        indexed by tz-aware UTC timestamps; empty when every chunk was
        skipped.

    Raises:
        ValueError: If a chunk query fails (``NoMatchingDataError`` too,
            unless ``skip_empty_chunks``), including HTTP/network errors,
            which are re-raised with the API key redacted after
            :data:`CHUNK_ATTEMPTS` tries when transient (5xx, network). Query failures
            must propagate — they never justify synthetic data.
    """
    chunks: list[pd.DataFrame] = []
    for year in range(start.year, end.year + 1):
        chunk_start = max(start, pd.Timestamp(f"{year}-01-01", tz=area_tz))
        chunk_end = min(end, pd.Timestamp(f"{year + 1}-01-01", tz=area_tz))
        logger.debug(
            "%s %s chunk %d: %s .. %s", label, area, year, chunk_start, chunk_end
        )
        query_end = chunk_end + _ONE_HOUR
        try:
            result = _query_with_retries(query, chunk_start, query_end, label, area)
        except NoMatchingDataError as exc:
            if not skip_empty_chunks:
                raise ValueError(
                    f"ENTSO-E {label} query returned no data for {area!r} "
                    f"({chunk_start} .. {chunk_end})"
                ) from exc
            logger.warning(
                "ENTSO-E %s %s: no data for %s .. %s — left as a gap",
                label,
                area,
                chunk_start,
                chunk_end,
            )
            continue
        except RequestException as exc:
            raise _request_failed(label, area, exc) from None
        except ValueError as exc:
            logger.exception(
                "ENTSO-E %s query failed for %s (%s .. %s)",
                label,
                area,
                chunk_start,
                chunk_end,
            )
            raise ValueError(
                f"ENTSO-E {label} query failed for {area!r} "
                f"({chunk_start} .. {chunk_end}): {exc}"
            ) from exc
        chunk = result.to_frame() if isinstance(result, pd.Series) else result
        chunk = _as_utc_index(chunk)
        utc_start = pd.Timestamp(chunk_start).tz_convert("UTC")
        utc_stop = pd.Timestamp(query_end).tz_convert("UTC")  # exclusive
        mask = (chunk.index >= utc_start) & (chunk.index < utc_stop)
        chunks.append(chunk.loc[mask])
    if not chunks:
        return pd.DataFrame(index=pd.DatetimeIndex([], tz="UTC"))
    frame = pd.concat(chunks).sort_index()
    return frame[~frame.index.duplicated(keep="last")]



def _normalize_load_series(
    load: pd.Series | pd.DataFrame,
) -> pd.Series:
    """Normalize the entsoe-py ``query_load`` return value to a Series.

    Explicit boundary adapter: entsoe-py returns either a Series (older
    versions) or a single-column DataFrame with an ``"Actual Load"``
    header (newer versions). This function converts either shape to a
    Series so downstream code has one documented input contract.

    Args:
        load: Raw ``query_load`` result — a Series of load values or a
            DataFrame whose first column holds them.

    Returns:
        The load values as a ``pd.Series`` (unnamed; the caller renames
        it to ``load_mw``).
    """
    if isinstance(load, pd.DataFrame):
        return load.iloc[:, 0]
    return load


def generate_synthetic_generation(
    timestamps: pd.Series | pd.DatetimeIndex,
    sources: Sequence[str],
    seed: int = 42,
) -> pd.DataFrame:
    """Generate synthetic per-source generation columns for timestamps.

    Plausible shapes per source (schema-compatible fallback for offline
    runs and tests): solar follows a daylight half-sine (zero at night),
    wind is a slow multi-day sinusoid clipped at zero, coal/gas carry a
    smooth base with daily modulation, nuclear/hydro are near-constant.

    Args:
        timestamps: Hourly tz-aware UTC timestamps to generate values for.
        sources: Generation source names (keys of ``PSR_TYPE_PATTERNS``).
        seed: Random seed for reproducibility.

    Returns:
        A DataFrame indexed like ``timestamps`` (positional 0..n-1) with
        one float ``{source}_mw`` column per requested source.

    Raises:
        ValueError: If a source is not a known generation source.
    """
    unknown = sorted(set(sources) - set(PSR_TYPE_PATTERNS))
    if unknown:
        raise ValueError(
            f"Unknown generation source(s) {unknown} — known sources: "
            f"{sorted(PSR_TYPE_PATTERNS)}"
        )
    rng = np.random.default_rng(seed)
    n = len(timestamps)
    hours = np.asarray(pd.DatetimeIndex(timestamps).hour, dtype=float)
    time_steps = np.arange(n, dtype=float)
    daylight = np.clip(np.sin(np.pi * (hours - 6.0) / 12.0), 0.0, None)

    shapes: dict[str, np.ndarray] = {
        "solar": 1200.0 * daylight,
        "wind": np.clip(
            1500.0 + 1000.0 * np.sin(2 * np.pi * time_steps / 72.0)
            + rng.normal(0, 200.0, size=n),
            0.0,
            None,
        ),
        "coal": 8000.0 + 800.0 * np.sin(2 * np.pi * time_steps / 24.0)
        + rng.normal(0, 150.0, size=n),
        "gas": 3000.0 + 600.0 * np.sin(2 * np.pi * time_steps / 24.0 + 1.0)
        + rng.normal(0, 150.0, size=n),
        "nuclear": 7000.0 + rng.normal(0, 50.0, size=n),
        "hydro": 1000.0 + 200.0 * np.sin(2 * np.pi * time_steps / (24 * 7.0))
        + rng.normal(0, 50.0, size=n),
    }
    return pd.DataFrame(
        {f"{source}_mw": np.clip(shapes[source], 0.0, None) for source in sources},
        index=pd.DatetimeIndex(timestamps),
    )


def generate_synthetic_data(
    n_hours: int = 50000,
    seed: int = 42,
    include_load: bool = True,
    include_generation: bool = False,
    generation_sources: Sequence[str] | None = None,
    start: pd.Timestamp | str = "2020-01-01",
) -> pd.DataFrame:
    """Generate synthetic hourly electricity price data.

    Price = base (50) + daily seasonality (sine, amplitude 10)
            + weekly seasonality (sine, amplitude 5) + noise (std 5)
    With occasional price spikes (×3 for 0.5% of rows)
    and occasional negative prices (0.1% of rows, realistic for electricity).

    Args:
        n_hours: Number of hourly timestamps to generate.
        seed: Random seed for reproducibility.
        include_load: Whether to also generate a synthetic ``load_mw`` column.
        include_generation: Whether to also generate synthetic
            ``{source}_mw`` generation columns so the
            fallback stays schema-compatible with generation-mix runs.
        generation_sources: Sources to generate when
            ``include_generation`` is true; defaults to all known sources.
        start: First timestamp (naive values are taken as UTC).

    Returns:
        A DataFrame with columns ``timestamp`` (tz-aware UTC) and
        ``price_eur_mwh`` (float), plus ``load_mw`` (float) when
        ``include_load`` is true and ``{source}_mw`` columns when
        ``include_generation`` is true.
    """
    rng = np.random.default_rng(seed)

    first = pd.Timestamp(start)
    first = first.tz_localize("UTC") if first.tzinfo is None else first
    timestamps = pd.date_range(
        start=first.tz_convert("UTC"), periods=n_hours, freq="h"
    )

    # Base price components
    time_steps = np.arange(n_hours, dtype=float)
    base = 50.0
    daily_seasonality = 10.0 * np.sin(2 * np.pi * time_steps / 24)
    weekly_seasonality = 5.0 * np.sin(2 * np.pi * time_steps / (24 * 7))
    noise = rng.normal(0, 5.0, size=n_hours)

    price = base + daily_seasonality + weekly_seasonality + noise

    # Price spikes (multiply by 3 for 0.5% of rows)
    spike_mask = rng.random(n_hours) < 0.005
    price[spike_mask] *= 3.0

    # Negative prices (flip sign for 0.1% of rows)
    negative_mask = rng.random(n_hours) < 0.001
    price[negative_mask] = -np.abs(price[negative_mask])

    df = pd.DataFrame({"timestamp": timestamps, "price_eur_mwh": price})

    if include_load:
        # Synthetic actual load (MW): strong daily/weekly seasonality plus
        # noise, loosely correlated with the price seasonality. Keeps the
        # synthetic fallback schema-compatible with real ENTSO-E downloads
        # made with features.external.load.enabled: true.
        load = (
            10000.0
            + 3000.0 * np.sin(2 * np.pi * time_steps / 24)
            + 1500.0 * np.sin(2 * np.pi * time_steps / (24 * 7))
            + rng.normal(0, 500.0, size=n_hours)
        )
        df["load_mw"] = load

    if include_generation:
        sources = (
            generation_sources
            if generation_sources is not None
            else sorted(PSR_TYPE_PATTERNS)
        )
        generation = generate_synthetic_generation(timestamps, sources, seed=seed)
        df = pd.concat(
            [df.reset_index(drop=True), generation.reset_index(drop=True)], axis=1
        )

    return df


def download_entsoe_data(
    entsoe: EntsoeConfig,
    *,
    include_load: bool = True,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Download day-ahead prices and actual load from ENTSO-E (year-chunked).

    Uses the entsoe-py client to fetch data for the configured bidding zone
    (default: PL / Poland). Reads the API key from the single configured
    source: ``ENTSOE_API_KEY`` for local runs, ``ENTSOE_API_TOKEN_FILE``
    (Docker secret file) inside containers.

    Args:
        entsoe: ``EntsoeConfig`` with ``bidding_zone`` and the window dates.
        include_load: Also download actual load as ``load_mw`` (ingest
            passes ``features.external.load.enabled``).
        start: Range start (defaults to the ingest window start).
        end: Range end, inclusive (defaults to the ingest window end).

    Returns:
        A DataFrame with ``timestamp`` (tz-aware UTC) and ``price_eur_mwh``
        (float) columns, plus ``load_mw`` (float) when ``include_load``
        is true. Since the SDAC move to a 15-minute MTU the rows can be
        quarter-hourly; ingest averages them to hourly.

    Raises:
        InvalidBiddingZoneError: If ``bidding_zone`` is not a known
            ENTSO-E Area code. Raised before any client creation or
            network I/O so a config typo fails fast even when no API
            key is set; callers must not fall back to synthetic data.
        MissingApiKeyError: If no key is configured (callers may fall back
            to synthetic data only for this cause, gated by
            ``data.entsoe.allow_synthetic``). Query failures raise plain
            ``ValueError`` and must propagate.
    """
    bidding_zone = _resolve_bidding_zone(entsoe.bidding_zone)
    client = entsoe_client(_require_api_key())
    area_tz = _resolve_area_tz(bidding_zone)
    start, end = query_bounds_for(entsoe, start, end, area_tz)

    logger.info(
        "Downloading ENTSO-E data for bidding zone '%s' from %s to %s",
        bidding_zone,
        start,
        end,
    )
    prices = query_in_year_chunks(
        lambda a, b: client.query_day_ahead_prices(bidding_zone, start=a, end=b),
        start,
        end,
        area_tz,
        "day-ahead price",
        bidding_zone,
    )
    df = pd.DataFrame(
        {"timestamp": prices.index, PRICE_COLUMN: prices.iloc[:, 0].to_numpy()}
    )

    if include_load:
        logger.debug("Downloading ENTSO-E actual load for zone %s", bidding_zone)
        load = query_in_year_chunks(
            lambda a, b: client.query_load(bidding_zone, start=a, end=b),
            start,
            end,
            area_tz,
            "load",
            bidding_zone,
        )
        load_df = pd.DataFrame(
            {
                "timestamp": load.index,
                LOAD_COLUMN: _normalize_load_series(load).to_numpy(),
            }
        )
        # Outer join so wider load coverage doesn't silently drop hours;
        # any resulting NaN rows are handled by the gap-filling stage.
        df = df.merge(load_df, on="timestamp", how="outer")
        logger.info("Downloaded %d load records", len(load_df))
    else:
        logger.debug("Skipping ENTSO-E load download (load disabled)")

    df = df.sort_values("timestamp").reset_index(drop=True)
    logger.info("Downloaded %d price records", len(prices))
    return df


def _prices_cache(raw_dir: str | Path) -> CsvCache:
    """The price/load cache (one ``prices`` key) under ``raw_dir``."""
    return CsvCache(Path(raw_dir) / _PRICES_CACHE_DIR_NAME, "columns")


def ingest_prices(
    entsoe: EntsoeConfig,
    raw_dir: str | Path,
    window: IngestWindow,
    *,
    include_load: bool,
    refresh: RefreshPolicy = DEFAULT_REFRESH,
) -> tuple[pd.DataFrame, str]:
    """Download-or-cache-hit prices and load (called by ingest main()).

    Reuses the cache when its entry is for the same bidding zone and covers
    the window and every requested column (returning only those columns,
    clipped to the window). A cache hit needs no API key. Otherwise
    downloads what the cache lacks from ENTSO-E (``CsvCache.refresh_plan``)
    and persists CSV + manifest.

    Args:
        entsoe: ``EntsoeConfig`` with bidding zone and ``allow_synthetic``.
        raw_dir: Project raw-data directory (cache lives under
            ``<raw_dir>/entsoe/prices/``).
        window: The ingest window.
        include_load: Also acquire ``load_mw``
            (``features.external.load.enabled``).
        refresh: Refresh overlap and the full-refresh switch.

    Returns:
        ``(df, source)``: ``timestamp`` + ``price_eur_mwh`` (+ ``load_mw``)
        and the source actually used (``"entsoe"`` or ``"synthetic"``).

    Raises:
        InvalidBiddingZoneError: If ``bidding_zone`` is not a known ENTSO-E
            Area code (config error; never falls back).
        RuntimeError: If no API key is configured and synthetic data is not
            allowed, or a synthetic cache exists while it is not allowed.
        ValueError: If a query fails (never falls back to synthetic data).
    """
    zone = _resolve_bidding_zone(entsoe.bidding_zone)
    columns = [PRICE_COLUMN, *([LOAD_COLUMN] if include_load else [])]
    cache = _prices_cache(raw_dir)
    entry = cache.entry(_PRICES_KEY)
    plan = cache.refresh_plan(
        entry,
        window.start,
        window.end,
        columns,
        source=SOURCE_ENTSOE,
        require={"bidding_zone": zone},
        refresh=refresh,
    )
    if entry is not None and plan.is_hit:
        if entry.get("source") == SOURCE_SYNTHETIC and not entsoe.allow_synthetic:
            raise RuntimeError(
                "Price cache is SYNTHETIC — refusing to build training data "
                "from it. Re-run `python -m src ingest` with an API key, or "
                "set data.entsoe.allow_synthetic: true explicitly."
            )
        logger.info(
            "Price cache hit (source=%s, range=%s)",
            entry["source"],
            entry["date_range"],
        )
        df = cache.read(_PRICES_KEY, window.start, window.end)
        return df[["timestamp", *columns]], entry["source"]

    log_plan("prices", plan, entry)
    cached_window = plan.window
    try:
        df = cache.assemble(
            _PRICES_KEY,
            plan,
            lambda a, b: download_entsoe_data(
                entsoe, include_load=include_load, start=a, end=b
            ),
        )
        source = SOURCE_ENTSOE
    except InvalidBiddingZoneError:
        raise
    except MissingApiKeyError as exc:
        # No key configured: an all-synthetic run may substitute synthetic
        # data when explicitly opted in. Query/network failures (plain
        # ValueError) propagate — they must never fabricate training data.
        if not entsoe.allow_synthetic:
            raise RuntimeError(
                "ENTSO-E download unavailable (missing ENTSOE_API_KEY locally "
                "or ENTSOE_API_TOKEN_FILE in Docker). "
                "Provide the key for real data, or set "
                "data.entsoe.allow_synthetic: true explicitly for offline "
                "dev/CI runs — never for production training: fabricated "
                "data must not reach a model silently."
            ) from exc
        logger.warning("ENTSO-E download unavailable: %s", exc)
        logger.warning(
            "SYNTHETIC price/load data — not valid for real training runs"
        )
        df = generate_synthetic_data(
            n_hours=window.hours, include_load=include_load, start=window.start
        )
        source = SOURCE_SYNTHETIC
        cached_window = (window.start, window.end)

    if df.empty:
        # Nothing to cache; ingest main() fails with an actionable message.
        return df, source
    cache.write(
        _PRICES_KEY,
        df,
        source,
        columns,
        extra={
            "bidding_zone": zone,
            "non_null_rows": {col: int(df[col].notna().sum()) for col in columns},
        },
        window=cached_window,
    )
    df = clip_to_window(df, window.start, window.end)
    return df[["timestamp", *columns]], source


# ---------------------------------------------------------------------------
# Generation mix
# ---------------------------------------------------------------------------


def map_generation_sources(
    gen_df: pd.DataFrame, sources: Sequence[str], *, require_all: bool = False
) -> pd.DataFrame:
    """Map entsoe-py per-PSR-type columns to ``{source}_mw`` columns.

    A source matches a column when any of its ``PSR_TYPE_PATTERNS``
    substrings occurs in the lowercased column name; multiple matching
    columns are summed per timestamp. A source with no matching column
    becomes an all-NaN column with a WARNING (documented policy: keep
    the column so the schema stays stable; the gap-filling stage and
    the manifest's per-source non-null counts make the coverage
    visible).

    Args:
        gen_df: entsoe-py ``query_generation`` result — a DataFrame
            indexed by tz-aware UTC timestamp with one column per PSR
            type (MultiIndex columns are flattened to their first level
            first).
        sources: Generation source names (keys of ``PSR_TYPE_PATTERNS``).
        require_all: Sum a timestamp only when every matching column has a
            value (NaN otherwise). The default sums whatever is present,
            which suits complete history; the information store needs the
            strict form, so a partly published hour is not taken as known.

    Returns:
        A DataFrame indexed like ``gen_df`` with one float
        ``{source}_mw`` column per requested source.

    Raises:
        ValueError: If a source is not a known generation source.
    """
    unknown = sorted(set(sources) - set(PSR_TYPE_PATTERNS))
    if unknown:
        raise ValueError(
            f"Unknown generation source(s) {unknown} — known sources: "
            f"{sorted(PSR_TYPE_PATTERNS)}"
        )
    if isinstance(gen_df.columns, pd.MultiIndex):
        gen_df = gen_df.copy()
        gen_df.columns = gen_df.columns.get_level_values(0)

    out = pd.DataFrame(index=gen_df.index)
    for source in sources:
        patterns = PSR_TYPE_PATTERNS[source]
        matching = [
            col
            for col in gen_df.columns
            if any(pattern in str(col).lower() for pattern in patterns)
        ]
        if matching:
            min_count = len(matching) if require_all else 0
            out[f"{source}_mw"] = gen_df[matching].sum(axis=1, min_count=min_count)
        else:
            logger.warning(
                "No ENTSO-E generation column matches source %r "
                "(patterns: %s) — writing an all-NaN column",
                source,
                patterns,
            )
            out[f"{source}_mw"] = np.nan
    return out


def download_generation_psr(
    entsoe: EntsoeConfig,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Download actual generation per production type at its native resolution.

    Queries ``query_generation`` for the bidding zone in calendar-year chunks
    (seven years in one call time out). The columns are entsoe-py's per
    PSR-type columns, unmapped (:func:`map_generation_sources` maps them).

    Args:
        entsoe: ``EntsoeConfig`` with ``bidding_zone`` and the window dates.
        start: Range start (defaults to the ingest window start).
        end: Range end, inclusive (defaults to the ingest window end).

    Returns:
        The per-PSR-type frame indexed by tz-aware UTC timestamps (hourly or
        quarter-hourly, as published).

    Raises:
        InvalidBiddingZoneError: If ``bidding_zone`` is not a known ENTSO-E
            Area code (raised before any network I/O).
        MissingApiKeyError: If no key is configured.
        ValueError: If a query fails.
    """
    bidding_zone = _resolve_bidding_zone(entsoe.bidding_zone)
    api_key = _require_api_key()
    # Query bounds in the area tz (see download_entsoe_data): entsoe-py
    # truncates in area tz internally; chunks come back normalized to UTC.
    area_tz = _resolve_area_tz(bidding_zone)
    start, end = query_bounds_for(entsoe, start, end, area_tz)
    client = entsoe_client(api_key)
    logger.info(
        "Downloading ENTSO-E generation mix for '%s' from %s to %s "
        "(year-chunked)",
        bidding_zone,
        start,
        end,
    )
    return query_in_year_chunks(
        lambda a, b: client.query_generation(bidding_zone, start=a, end=b),
        start,
        end,
        area_tz,
        "generation",
        bidding_zone,
    )


def download_load_forecast(
    entsoe: EntsoeConfig, start: pd.Timestamp, end: pd.Timestamp
) -> pd.DataFrame:
    """Download the day-ahead total load forecast (6.1.B) at its native resolution.

    The platform returns only the latest version of a forecast; the caller's
    fetch time is its vintage.

    Args:
        entsoe: ``EntsoeConfig`` with ``bidding_zone``.
        start: Range start (tz-aware).
        end: Range end, inclusive (tz-aware).

    Returns:
        A frame indexed by tz-aware UTC timestamps with one ``load_mw``
        column (hourly or quarter-hourly, as published).

    Raises:
        InvalidBiddingZoneError: If ``bidding_zone`` is not a known ENTSO-E
            Area code (raised before any network I/O).
        MissingApiKeyError: If no key is configured.
        ValueError: If the query fails or returns no data.
    """
    bidding_zone = _resolve_bidding_zone(entsoe.bidding_zone)
    api_key = _require_api_key()
    area_tz = _resolve_area_tz(bidding_zone)
    start, end = _entsoe_query_bounds(start, end, area_tz)
    client = entsoe_client(api_key)
    logger.info(
        "Downloading ENTSO-E day-ahead load forecast for '%s' from %s to %s",
        bidding_zone,
        start,
        end,
    )
    forecast = query_in_year_chunks(
        lambda a, b: client.query_load_forecast(bidding_zone, start=a, end=b),
        start,
        end,
        area_tz,
        "load forecast",
        bidding_zone,
    )
    return pd.DataFrame(
        {LOAD_COLUMN: _normalize_load_series(forecast).to_numpy(dtype=float)},
        index=forecast.index,
    )


def download_wind_solar_forecast(
    entsoe: EntsoeConfig, start: pd.Timestamp, end: pd.Timestamp
) -> pd.DataFrame:
    """Download the day-ahead wind and solar forecast (14.1.D) per production type.

    The platform returns only the latest version of a forecast; the caller's
    fetch time is its vintage.

    Args:
        entsoe: ``EntsoeConfig`` with ``bidding_zone``.
        start: Range start (tz-aware).
        end: Range end, inclusive (tz-aware).

    Returns:
        entsoe-py's per-PSR-type frame (``Solar``, ``Wind Onshore``, …)
        indexed by tz-aware UTC timestamps, unmapped
        (:func:`map_generation_sources` maps it).

    Raises:
        InvalidBiddingZoneError: If ``bidding_zone`` is not a known ENTSO-E
            Area code (raised before any network I/O).
        MissingApiKeyError: If no key is configured.
        ValueError: If the query fails or returns no data.
    """
    bidding_zone = _resolve_bidding_zone(entsoe.bidding_zone)
    api_key = _require_api_key()
    area_tz = _resolve_area_tz(bidding_zone)
    start, end = _entsoe_query_bounds(start, end, area_tz)
    client = entsoe_client(api_key)
    logger.info(
        "Downloading ENTSO-E day-ahead wind/solar forecast for '%s' from %s to %s",
        bidding_zone,
        start,
        end,
    )
    return query_in_year_chunks(
        lambda a, b: client.query_wind_and_solar_forecast(bidding_zone, start=a, end=b),
        start,
        end,
        area_tz,
        "wind/solar forecast",
        bidding_zone,
    )


def download_generation_mix(
    entsoe: EntsoeConfig,
    sources: Sequence[str],
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Download actual generation per type from ENTSO-E (year-chunked).

    Queries ``query_generation`` for the configured bidding zone in
    **calendar-year chunks** (7 years of hourly per-type data in one
    call times out — plan risk #5), concatenates the chunks, and maps
    the per-PSR-type columns to ``{source}_mw`` columns via
    :func:`map_generation_sources`.

    Args:
        entsoe: ``EntsoeConfig`` with ``bidding_zone`` and the window dates.
        sources: Generation source names (keys of ``PSR_TYPE_PATTERNS``).
        start: Range start (defaults to the ingest window start).
        end: Range end, inclusive (defaults to the ingest window end).

    Returns:
        A DataFrame with ``timestamp`` (tz-aware UTC) and one float
        ``{source}_mw`` column per requested source.

    Raises:
        InvalidBiddingZoneError: If ``bidding_zone`` is not a known
            ENTSO-E Area code. Raised before any client creation or
            network I/O; callers must not fall back to synthetic data.
        MissingApiKeyError: If no key is configured (callers may fall back
            to synthetic data only for this cause, gated by
            ``data.entsoe.allow_synthetic``). Query failures raise plain
            ``ValueError`` and must propagate.
    """
    gen_df = download_generation_psr(entsoe, start, end)

    mapped = map_generation_sources(gen_df, sources)
    mapped = mapped.reset_index().rename(columns={"index": "timestamp"})
    logger.info("Downloaded %d generation records", len(mapped))
    return mapped


def _generation_cache(raw_dir: str | Path) -> CsvCache:
    """The generation cache (one ``generation`` key) under ``raw_dir``."""
    return CsvCache(Path(raw_dir) / _GENERATION_CACHE_DIR_NAME, "generation_sources")


def ingest_generation_mix(
    generation: ExternalGenerationConfig,
    entsoe: EntsoeConfig,
    raw_dir: str | Path,
    start: pd.Timestamp,
    end: pd.Timestamp,
    refresh: RefreshPolicy = DEFAULT_REFRESH,
) -> tuple[pd.DataFrame, str]:
    """Download-or-cache-hit the generation mix (called by ingest main()).

    Reuses the cache (``ingestion.cache.CsvCache``) when its manifest entry
    is for the same bidding zone and covers the requested range and
    sources — returning only the configured
    source columns, clipped to ``[start, end]``; otherwise downloads what
    the cache lacks (``CsvCache.refresh_plan``),
    year-chunked from ENTSO-E, and persists CSV + manifest. A failed
    download raises (no silent
    synthetic fallback — the caller decides the fallback policy based
    on the run's overall source consistency).

    Args:
        generation: ``ExternalGenerationConfig`` with the configured sources.
        entsoe: ``EntsoeConfig`` with bidding zone and start date.
        raw_dir: Project raw-data directory (cache lives under
            ``<raw_dir>/entsoe/generation/``).
        start: Range start (inclusive).
        end: Range end (inclusive).
        refresh: Refresh overlap and the full-refresh switch.

    Returns:
        A ``(df, source)`` tuple: the generation DataFrame (tz-aware
        UTC ``timestamp`` + ``{source}_mw`` columns) and the manifest
        ``source`` value actually used (``"entsoe"`` or ``"synthetic"``).

    Raises:
        InvalidBiddingZoneError: If ``bidding_zone`` is not a known
            ENTSO-E Area code. Never falls back to synthetic data —
            a bad zone is a config error, not a missing credential.
        MissingApiKeyError: If no key is configured (caller falls back to
            synthetic generation for all-synthetic runs, gated by
            ``data.entsoe.allow_synthetic``). Query failures raise plain
            ``ValueError`` and must propagate.
        RuntimeError: If the download fails for any other reason, or a
            synthetic cache entry exists while
            ``data.entsoe.allow_synthetic`` is false.
    """
    zone = _resolve_bidding_zone(entsoe.bidding_zone)

    cache = _generation_cache(raw_dir)
    entry = cache.entry(_GENERATION_KEY)
    plan = cache.refresh_plan(
        entry,
        start,
        end,
        generation.sources,
        source=SOURCE_ENTSOE,
        require={"bidding_zone": zone},
        refresh=refresh,
    )
    wanted = [f"{source}_mw" for source in generation.sources]
    if entry is not None and plan.is_hit:
        if entry.get("source") == SOURCE_SYNTHETIC and not entsoe.allow_synthetic:
            logger.error(
                "Generation cache is SYNTHETIC but "
                "data.entsoe.allow_synthetic is false"
            )
            raise RuntimeError(
                "Generation cache is SYNTHETIC — refusing to build "
                "training/evaluation features from it. Re-run "
                "`python -m src ingest` with network access, or set "
                "data.entsoe.allow_synthetic: true explicitly."
            )
        logger.info(
            "Generation cache hit (source=%s, range=%s)",
            entry["source"],
            entry["date_range"],
        )
        df = cache.read(_GENERATION_KEY, start, end)
        # The cache may be wider than the current config (e.g. it was
        # written before a source like 'nuclear' was dropped): return only
        # the configured source columns, or an all-NaN stale column would
        # re-enter the frame and drop_long_gaps would delete every row.
        missing = [col for col in wanted if col not in df.columns]
        if missing:
            logger.warning(
                "Generation cache is missing column(s) %s — ignoring cache "
                "and re-downloading",
                missing,
            )
            plan = cache.refresh_plan(
                None, start, end, generation.sources, source=SOURCE_ENTSOE
            )
        else:
            return df[["timestamp", *wanted]], entry["source"]

    log_plan("generation", plan, entry)
    cached_window = plan.window
    try:
        df = cache.assemble(
            _GENERATION_KEY,
            plan,
            lambda a, b: download_generation_mix(
                entsoe, generation.sources, start=a, end=b
            ),
        )
        source = SOURCE_ENTSOE
    except InvalidBiddingZoneError:
        raise
    except MissingApiKeyError as exc:
        # No key configured: an all-synthetic run may substitute synthetic
        # generation (the source-consistency gate in main() verifies the
        # run stays uniformly synthetic). Query/network failures (plain
        # ValueError) propagate — they must never fabricate training data.
        if not entsoe.allow_synthetic:
            logger.error("ENTSO-E generation download unavailable: %s", exc)
            raise RuntimeError(
                "ENTSO-E generation download unavailable and "
                "data.entsoe.allow_synthetic is false — provide "
                "ENTSOE_API_KEY (local) or ENTSOE_API_TOKEN_FILE (Docker) "
                "for real data, or set "
                "data.entsoe.allow_synthetic: true explicitly for offline "
                "dev/CI runs (never for production training)."
            ) from exc
        logger.warning(
            "ENTSO-E generation download unavailable (no API key) — "
            "generating SYNTHETIC generation columns (NOT valid for real "
            "training runs)"
        )
        df = generate_synthetic_generation(
            pd.date_range(start=start, end=end, freq="h", tz="UTC"),
            generation.sources,
        ).reset_index(names="timestamp")
        source = SOURCE_SYNTHETIC
        cached_window = (start, end)

    cache.write(
        _GENERATION_KEY,
        df,
        source,
        generation.sources,
        # Per-source non-null row counts make per-source coverage visible
        # (ENTSO-E per-type data has gaps and missing PSR types).
        extra={
            "bidding_zone": zone,
            "non_null_rows": {
                col: int(df[col].notna().sum())
                for col in df.columns
                if col != "timestamp"
            },
        },
        window=cached_window,
    )
    return clip_to_window(df, start, end)[["timestamp", *wanted]], source
