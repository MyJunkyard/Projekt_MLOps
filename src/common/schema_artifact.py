"""common/schema_artifact.py — the per-run feature-schema MLflow artifact.

``read_feature_schema`` is the *read half* of the model-instance link: the
writer is ``training.registry`` (it logs ``config/features_schema.json`` with
every run), and the reader is used by evaluation and serving to resolve a
model's input columns. Keeping the reader in ``common`` lets both
``evaluation`` and ``serving`` read a run's schema **without importing
``training.registry``**, so no ``training ⇄ evaluation`` import cycle forms.
``registry`` imports ``SCHEMA_ARTIFACT_NAME`` from here for its write path.
"""

import logging
import time
from pathlib import Path

import mlflow
import requests
from mlflow.exceptions import MlflowException

from src.common.schema import FeatureSchema

MODULE_LOGGER_NAME = "src.common.schema_artifact"
logger = logging.getLogger(MODULE_LOGGER_NAME)

__all__ = [
    "SCHEMA_ARTIFACT_NAME",
    "MLflowSchemaError",
    "SchemaConnectionError",
    "SchemaCorruptionError",
    "SchemaNotFoundError",
    "read_feature_schema",
]

#: Artifact name (inside MLflow's ``config/`` artifact directory) for the
#: per-run feature schema: the resolved *subset* schema, i.e. this run's
#: exact model input contract. Written by ``training.registry``;
#: read back here for evaluation and serving.
SCHEMA_ARTIFACT_NAME = "features_schema.json"


class MLflowSchemaError(Exception):
    """Base class for feature-schema read failures."""


class SchemaNotFoundError(MLflowSchemaError):
    """Run exists but config/features_schema.json is absent."""


class SchemaCorruptionError(MLflowSchemaError):
    """Artifact downloaded but JSON parsing / schema validation failed."""


class SchemaConnectionError(MLflowSchemaError):
    """MLflow tracking server not reachable (after retries)."""


#: MLflow error codes meaning "the artifact (or run) does not exist".
_NOT_FOUND_CODES = frozenset({"RESOURCE_DOES_NOT_EXIST", "NOT_FOUND"})
#: MLflow error codes worth retrying (server-side / transient).
_TRANSIENT_CODES = frozenset(
    {"TEMPORARILY_UNAVAILABLE", "INTERNAL_ERROR", "REQUEST_LIMIT_EXCEEDED"}
)

#: Download attempts before giving up, and the base backoff (seconds).
MAX_DOWNLOAD_ATTEMPTS = 3
BACKOFF_SECONDS = 1.0

#: Indirection so tests can skip real sleeping.
_sleep = time.sleep


def _classify_download_error(exc: Exception) -> MLflowSchemaError | None:
    """Map a raw download exception onto the typed schema errors.

    Args:
        exc: Exception raised by ``MlflowClient.download_artifacts``.

    Returns:
        ``SchemaNotFoundError`` (artifact/run missing),
        ``SchemaConnectionError`` (transient — worth retrying), or ``None``
        for anything else (a programming/config error the caller must see
        unchanged).
    """
    if isinstance(exc, FileNotFoundError):
        return SchemaNotFoundError(str(exc))
    if isinstance(exc, MlflowException):
        status = exc.get_http_status_code()
        if exc.error_code in _NOT_FOUND_CODES or status == 404:
            return SchemaNotFoundError(str(exc))
        if exc.error_code in _TRANSIENT_CODES or status >= 500:
            return SchemaConnectionError(str(exc))
        return None
    if isinstance(
        exc,
        (
            requests.exceptions.ConnectionError,
            requests.exceptions.Timeout,
            ConnectionError,
            TimeoutError,
        ),
    ):
        return SchemaConnectionError(str(exc))
    if isinstance(exc, OSError):
        return SchemaConnectionError(str(exc))
    return None


def _download_with_retry(run_id: str, artifact_path: str) -> str:
    """Download an artifact, retrying transient failures with backoff.

    Args:
        run_id: MLflow run ID.
        artifact_path: Artifact path inside the run.

    Returns:
        The local path of the downloaded artifact.

    Raises:
        SchemaNotFoundError: The run or artifact does not exist (no retry).
        SchemaConnectionError: Still failing after ``MAX_DOWNLOAD_ATTEMPTS``.
        Exception: Any unclassified error, unchanged (no retry).
    """
    for attempt in range(1, MAX_DOWNLOAD_ATTEMPTS + 1):
        logger.debug(
            "attempt %d/%d: downloading %s for run %s",
            attempt, MAX_DOWNLOAD_ATTEMPTS, artifact_path, run_id,
        )
        try:
            return mlflow.MlflowClient().download_artifacts(run_id, artifact_path)
        except Exception as exc:  # noqa: BLE001 - classified below
            typed = _classify_download_error(exc)
            if typed is None:
                raise
            if isinstance(typed, SchemaNotFoundError):
                raise typed from exc
            if attempt == MAX_DOWNLOAD_ATTEMPTS:
                logger.error(
                    "mlflow still failing for run %s after %d attempts: %s",
                    run_id, MAX_DOWNLOAD_ATTEMPTS, exc,
                )
                raise typed from exc
            delay = BACKOFF_SECONDS * attempt
            logger.warning(
                "mlflow download failed (attempt %d/%d): %s; retrying in %.0fs",
                attempt, MAX_DOWNLOAD_ATTEMPTS, exc, delay,
            )
            _sleep(delay)
    raise AssertionError("unreachable")  # pragma: no cover


def _parse_schema(path: str | Path, run_id: str | None) -> FeatureSchema:
    """Parse a schema file, mapping parse/validation errors to corruption."""
    try:
        return FeatureSchema.from_file(path)
    except ValueError as exc:  # JSONDecodeError and pydantic errors
        logger.error("feature schema for run %s is corrupt: %s", run_id, exc)
        raise SchemaCorruptionError(
            f"feature schema {path} (run {run_id}) is corrupt: {exc}"
        ) from exc


def read_feature_schema(
    run_id: str | None, artifact_root: str | Path | None = None
) -> FeatureSchema | None:
    """Read a run's feature schema artifact (the model-instance link).

    The single artifact *reader*: evaluation resolves a run's input columns
    with it, and serving delegates here (``serving.validation``) so "what
    does a model expect" has exactly one implementation.

    Resolution order:

    1. If ``artifact_root`` is given, look for ``config/features_schema.json``
       beneath it (a directory, or a downloaded artifact dir).
    2. Otherwise ask MLflow for run ``run_id`` (transient errors retried).

    Args:
        run_id: MLflow run ID, or ``None`` to only use ``artifact_root``.
        artifact_root: Optional local artifact directory (short-circuits MLflow).

    Returns:
        The parsed schema, or ``None`` when the artifact is **absent** (or
        ``run_id`` is empty) — the caller decides whether that is fatal
        (evaluation raises; serving degrades).

    Raises:
        SchemaCorruptionError: The artifact exists but cannot be parsed.
        SchemaConnectionError: MLflow unreachable after the retries.
    """
    if artifact_root is not None:
        root = Path(artifact_root)
        candidates = [
            root / "config" / SCHEMA_ARTIFACT_NAME,
            root / SCHEMA_ARTIFACT_NAME,
        ]
        local_path = next((c for c in candidates if c.exists()), None)
        if local_path is None:
            logger.warning(
                "feature schema not found under %s (looked in %s)",
                root, ", ".join(str(c) for c in candidates),
            )
            return None
        return _parse_schema(local_path, run_id)

    if not run_id:
        return None

    try:
        remote_path = _download_with_retry(run_id, f"config/{SCHEMA_ARTIFACT_NAME}")
    except SchemaNotFoundError:
        logger.info("run %s has no %s artifact", run_id, SCHEMA_ARTIFACT_NAME)
        return None
    return _parse_schema(remote_path, run_id)
