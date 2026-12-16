"""common/retry.py — One retry loop for every call to an external service.

Each external call path retries in exactly one place: the client function
that talks to the service (the ENTSO-E chunk query, the Open-Meteo GET, the
MLflow artifact download). Callers above it do not retry again, so a failing
service costs ``attempts`` requests, not a product of nested loops.
"""

import logging
import time
from collections.abc import Callable
from typing import TypeVar

from src.common.errors import ConfigError, ExternalServiceError

MODULE_LOGGER_NAME = "src.common.retry"
logger = logging.getLogger(MODULE_LOGGER_NAME)

T = TypeVar("T")


def is_transient(exc: BaseException) -> bool:
    """Whether a retry can make ``exc`` go away.

    Args:
        exc: The error of a failed attempt.

    Returns:
        ``exc.transient`` for an :class:`~src.common.errors.ExternalServiceError`;
        False for everything else (a config error, a bug, bad data).
    """
    if isinstance(exc, ConfigError):
        return False
    return isinstance(exc, ExternalServiceError) and exc.transient


def retry_call(
    fn: Callable[[], T],
    *,
    attempts: int,
    pause_seconds: float,
    label: str,
    backoff: float = 1.0,
    retry_on: Callable[[BaseException], bool] = is_transient,
    describe: Callable[[BaseException], str] = str,
    sleep: Callable[[float], None] | None = None,
) -> T:
    """Call ``fn`` until it succeeds, a non-retryable error occurs, or tries run out.

    Args:
        fn: The call (no arguments; bind them with a lambda or ``partial``).
        attempts: Tries in total (>= 1).
        pause_seconds: Pause before the first retry.
        label: What is called, for the log.
        backoff: Factor on the pause after every retry (1 = constant).
        retry_on: Whether an error is worth another try.
        describe: Renders an error for the log (e.g. with secrets removed).
        sleep: Pause function; ``None`` uses :func:`time.sleep`, looked up at
            call time so tests can patch it.

    Returns:
        What ``fn`` returned.

    Raises:
        Exception: The error of the last try, or the first non-retryable one,
            unchanged.
    """
    pause = sleep or time.sleep
    for attempt in range(1, max(attempts, 1) + 1):
        try:
            return fn()
        except Exception as exc:
            if attempt >= attempts or not retry_on(exc):
                raise
            delay = pause_seconds * backoff ** (attempt - 1)
            logger.warning(
                "%s attempt %d/%d failed (%s); retrying in %.0f s",
                label,
                attempt,
                attempts,
                describe(exc),
                delay,
            )
            pause(delay)
    raise AssertionError("unreachable")  # pragma: no cover
