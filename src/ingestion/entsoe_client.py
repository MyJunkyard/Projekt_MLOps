"""ingestion/entsoe_client.py — ENTSO-E client access shared by the ingests.

API-key sourcing (one source per runtime), bidding-zone validation against
the bundled ``entsoe.mappings.Area`` enum, query bounds in the area's
timezone, and the chunked query with retries of transient errors. Every
request error is re-raised without the API key, which entsoe-py puts into
the request URL.

The price, load and generation downloads live in ``src.ingestion.entsoe``,
the cross-border flows in ``src.ingestion.cross_border``.
"""

import logging
import os
import re
import time
from collections.abc import Callable
from pathlib import Path

import pandas as pd
from entsoe import EntsoePandasClient as EntsoeClient
from entsoe.exceptions import NoMatchingDataError
from requests import ConnectionError as RequestsConnectionError
from requests import HTTPError, RequestException, Timeout

from src.common.clock import ONE_HOUR
from src.common.errors import ConfigError, ExternalServiceError
from src.common.retry import retry_call
from src.config.models import EntsoeConfig
from src.ingestion.window import ingest_window

# Stable module name (not `__name__` — under `python -m` it is `"__main__"`
# and would bypass the configured src logger).
MODULE_LOGGER_NAME = "src.ingestion.entsoe_client"
logger = logging.getLogger(MODULE_LOGGER_NAME)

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


class InvalidBiddingZoneError(ConfigError, ValueError):
    """Configured ``data.entsoe.bidding_zone`` is not a valid ENTSO-E Area.

    A :class:`~src.common.errors.ConfigError`; also a ``ValueError`` so
    generic ``except ValueError`` paths match it, while callers can tell it
    (must never fall back to synthetic data) from a missing API key via
    ``except InvalidBiddingZoneError`` before the generic handler.
    """


class MissingApiKeyError(ConfigError, ValueError):
    """No usable ENTSO-E API key found for the current runtime.

    A :class:`~src.common.errors.ConfigError` (also a ``ValueError``) that
    lets callers trigger the synthetic-data fallback *only* for this cause.
    Query/network failures raise :class:`EntsoeRequestError` and must never
    fall back to synthetic data — silently fabricating training data on a
    transient outage would poison runs.

    Single key source per runtime (no dual lookup): Docker Compose sets
    ``ENTSOE_API_TOKEN_FILE`` and the key is read from that secret file;
    local runs set ``ENTSOE_API_KEY`` and the key is read from the env
    var. Setting both at once is a configuration error and raises
    :class:`ApiKeyConfigError`.
    """


class ApiKeyConfigError(ConfigError, ValueError):
    """The ENTSO-E key sources are misconfigured.

    Both ``ENTSOE_API_KEY`` and ``ENTSOE_API_TOKEN_FILE`` are set, or the
    secret file cannot be read. Unlike :class:`MissingApiKeyError` it never
    triggers the synthetic-data fallback: a broken secret mount must fail.
    """


class EntsoeRequestError(ExternalServiceError, ValueError):
    """An ENTSO-E request failed (network error or an HTTP error answer).

    ``transient`` is true for network errors and 5xx answers. The message
    never contains the API key.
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
        ApiKeyConfigError: If both sources are set at once, or if
            ``ENTSOE_API_TOKEN_FILE`` points to an unreadable file.
    """
    env_key = os.environ.get("ENTSOE_API_KEY", "").strip()
    secret_path = os.environ.get("ENTSOE_API_TOKEN_FILE", "").strip()
    if env_key and secret_path:
        logger.error(
            "Both ENTSOE_API_KEY and ENTSOE_API_TOKEN_FILE are set; "
            "configure exactly one key source"
        )
        raise ApiKeyConfigError(
            "Both ENTSOE_API_KEY and ENTSOE_API_TOKEN_FILE are set — "
            "configure exactly one ENTSO-E API key source."
        )
    if secret_path:
        try:
            api_key = Path(secret_path).read_text(encoding="utf-8").strip()
        except OSError as exc:
            logger.error("Unable to read ENTSOE secret file: %s", secret_path)
            raise ApiKeyConfigError(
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


def resolve_bidding_zone(zone: str) -> str:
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
    logger.error("Invalid bidding zone %r (not a known ENTSO-E Area code)", normalized)
    pl_area = Area.__members__.get("PL")
    eic_hint = f", EIC {pl_area.value}" if pl_area is not None else ""
    raise InvalidBiddingZoneError(
        f"invalid data.entsoe.bidding_zone {normalized!r}: not a known ENTSO-E "
        "Area code (e.g. 'PSE' is the TSO name — use 'PL' for Poland"
        f"{eic_hint}). Check data.entsoe.bidding_zone in "
        "params.yaml."
    )


def entsoe_query_bounds(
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
    return entsoe_query_bounds(start, end, area_tz)


def _as_utc_index(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize a returned entsoe-py frame's index to UTC (no-op when naive)."""
    if isinstance(frame.index, pd.DatetimeIndex) and frame.index.tz is not None:
        return frame.tz_convert("UTC")
    return frame


def redact_api_key(text: str) -> str:
    """Replace the API key in any ENTSO-E request URL quoted in ``text``."""
    return _TOKEN_IN_URL.sub(r"\g<1>***", text)


def _request_failed(
    label: str, area: str, exc: RequestException
) -> EntsoeRequestError:
    """A token-free query error for an HTTP/network failure.

    Raise it ``from None``: chaining the original exception would put the
    request URL — and with it the API key — back into the traceback.
    """
    message = (
        f"ENTSO-E {label} request failed for {area!r} "
        f"({type(exc).__name__}): {redact_api_key(str(exc))}"
    )
    logger.error(message)
    return EntsoeRequestError(message, transient=_is_transient(exc))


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
    return retry_call(
        lambda: query(start, end),
        attempts=CHUNK_ATTEMPTS,
        pause_seconds=CHUNK_RETRY_PAUSE_SECONDS,
        label=f"ENTSO-E {label} {area}",
        retry_on=lambda exc: isinstance(exc, RequestException) and _is_transient(exc),
        describe=lambda exc: redact_api_key(str(exc)),
        sleep=_sleep,
    )


def require_api_key() -> str:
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
    months_per_chunk: int = 12,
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
            (see :func:`entsoe_query_bounds`).
        end: Window end, expressed in ``area_tz``.
        area_tz: IANA tz of the queried area (chunk boundaries).
        label: Query name for logs and errors (``"generation"``, ...).
        area: Queried area for logs and errors (``"PL"``, ``"CZ->PL"``).
        skip_empty_chunks: Treat ``NoMatchingDataError`` on a chunk as "no
            data for this year" (WARNING) instead of failing.
        months_per_chunk: Chunk length in calendar months (12 = years,
            1 = months), aligned to the first of a month in ``area_tz``.
            entsoe-py's day-ahead price query loses the 31 December 00:00
            hour on year-long requests, so prices use 1; load uses 1 too, so
            a transient error repeats one month, not a year of sub-requests.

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
    if months_per_chunk < 1 or 12 % months_per_chunk:
        raise ValueError(f"months_per_chunk must divide 12, got {months_per_chunk}")
    step = pd.DateOffset(months=months_per_chunk)
    first_month = 1 if months_per_chunk == 12 else start.month
    boundary = pd.Timestamp(year=start.year, month=first_month, day=1, tz=area_tz)
    chunks: list[pd.DataFrame] = []
    while boundary <= end:
        chunk_start = max(start, boundary)
        chunk_end = min(end, boundary + step)
        boundary = boundary + step
        logger.debug("%s %s chunk: %s .. %s", label, area, chunk_start, chunk_end)
        query_end = chunk_end + ONE_HOUR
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

