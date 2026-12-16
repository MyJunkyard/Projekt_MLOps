"""common/mlflow_errors.py — Tell "does not exist" from "could not ask" in MLflow.

MLflow raises :class:`~mlflow.exceptions.MlflowException` both when a
registered model, alias, run or artifact does not exist and when the request
itself failed (the client wraps exhausted HTTP retries in one with
``INTERNAL_ERROR``). Callers that treat "absent" as a normal state (no
champion yet, no predictions logged yet) must never read an outage that way.
"""

from typing import Any

from mlflow.exceptions import MlflowException

from src.common.errors import TrackingUnavailableError

#: Error codes of a missing registered model, version, run or artifact.
_NOT_FOUND_CODES = frozenset({"RESOURCE_DOES_NOT_EXIST", "NOT_FOUND"})


def is_not_found(exc: BaseException) -> bool:
    """Whether an MLflow lookup failed because the object does not exist.

    Args:
        exc: The error of an MLflow call.

    Returns:
        True for a missing file, a not-found error code or HTTP 404, and for
        the registry's ``INVALID_PARAMETER_VALUE`` "alias ... not found".
    """
    if isinstance(exc, FileNotFoundError):
        return True
    if not isinstance(exc, MlflowException):
        return False
    if exc.error_code in _NOT_FOUND_CODES or exc.get_http_status_code() == 404:
        return True
    return exc.error_code == "INVALID_PARAMETER_VALUE" and "not found" in str(
        exc
    ).lower()


def unavailable(exc: BaseException, what: str) -> TrackingUnavailableError:
    """A :class:`TrackingUnavailableError` for a failed MLflow call.

    Args:
        exc: The error of the call (not a not-found error).
        what: What was being looked up, for the message.

    Returns:
        The error to raise ``from exc``; transient for HTTP 5xx answers and
        failed requests, permanent otherwise (e.g. permission denied).
    """
    status = exc.get_http_status_code() if isinstance(exc, MlflowException) else 500
    return TrackingUnavailableError(
        f"MLflow could not answer {what}: {exc}", transient=status >= 500
    )


def alias_version(client: Any, name: str, alias: str) -> Any | None:
    """The model version holding ``alias`` of registered model ``name``.

    Args:
        client: An ``mlflow.MlflowClient``.
        name: Registered-model name.
        alias: Registry alias (e.g. ``champion``).

    Returns:
        The ``ModelVersion``, or ``None`` when the model or the alias does not
        exist.

    Raises:
        TrackingUnavailableError: When the registry could not be asked.
    """
    try:
        return client.get_model_version_by_alias(name, alias)
    except MlflowException as exc:
        if is_not_found(exc):
            return None
        raise unavailable(exc, f"which version is {name}@{alias}") from exc
