"""tracking/client.py — the one way into the MLflow tracking server.

:func:`connect` is the only place that points MLflow at
``mlflow.tracking_uri``. :class:`Tracker` is what logging and promotion code
needs from a tracking server (one active run, the model registry);
:class:`MlflowTracker` implements it on MLflow, and tests pass an in-memory
fake instead.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import Any, Protocol

import mlflow
from mlflow.sklearn import log_model

from src.config.models import MlflowConfig
from src.tracking.errors import alias_version

MODULE_LOGGER_NAME = "src.tracking.client"
logger = logging.getLogger(MODULE_LOGGER_NAME)


def connect(mlflow_cfg: MlflowConfig) -> mlflow.MlflowClient:
    """Point MLflow at the configured tracking server.

    The fluent API (``mlflow.start_run``, ``mlflow.sklearn.load_model`` …)
    reads the process-wide tracking URI, so it is set here, for every caller.

    Args:
        mlflow_cfg: The ``mlflow`` config section (``tracking_uri``).

    Returns:
        A client for the same server.
    """
    mlflow.set_tracking_uri(mlflow_cfg.tracking_uri)
    return mlflow.MlflowClient()


class ModelVersionInfo(Protocol):
    """The fields of a registered model version that callers read."""

    version: Any
    run_id: Any
    tags: Any


class Tracker(Protocol):
    """Run logging and registry access, as used by training and promotion.

    The ``log_*`` and ``set_tags`` calls write to the run opened by
    :meth:`start_run`; the registry calls work without an open run.
    """

    def start_run(self, run_name: str | None = None) -> AbstractContextManager[str]:
        """Open a run in the configured experiment; yields its run id."""
        ...

    def log_params(self, params: Mapping[str, object]) -> None:
        """Log params on the active run."""
        ...

    def log_metrics(self, metrics: Mapping[str, float]) -> None:
        """Log metrics on the active run."""
        ...

    def set_tags(self, tags: Mapping[str, str]) -> None:
        """Set tags on the active run."""
        ...

    def log_text(self, text: str, artifact_file: str) -> None:
        """Log ``text`` as the artifact ``artifact_file`` of the active run."""
        ...

    def log_dict(self, data: Any, artifact_file: str) -> None:
        """Log ``data`` as the JSON artifact ``artifact_file``."""
        ...

    def log_artifact(
        self, local_path: str | Path, artifact_path: str | None = None
    ) -> None:
        """Copy a local file into the active run (under ``artifact_path``)."""
        ...

    def log_model(self, model: Any, registered_model_name: str) -> str | None:
        """Log ``model`` as ``model`` and register it.

        Returns:
            The new registered version, or ``None`` when none was created.
        """
        ...

    def version_by_alias(self, name: str, alias: str) -> ModelVersionInfo | None:
        """The version holding ``alias``, or ``None`` when there is none.

        Raises:
            TrackingUnavailableError: When the registry could not be asked.
        """
        ...

    def set_alias(self, name: str, alias: str, version: str) -> None:
        """Point ``alias`` of registered model ``name`` at ``version``."""
        ...

    def set_version_tag(self, name: str, version: str, key: str, value: str) -> None:
        """Tag a registered model version."""
        ...

    def set_run_tag(self, run_id: str, key: str, value: str) -> None:
        """Tag a run other than the active one."""
        ...


class MlflowTracker:
    """:class:`Tracker` on an MLflow tracking server.

    Args:
        mlflow_cfg: The ``mlflow`` config section (tracking URI, experiment).
    """

    def __init__(self, mlflow_cfg: MlflowConfig) -> None:
        self.client = connect(mlflow_cfg)
        self.experiment_name = mlflow_cfg.experiment_name
        logger.debug(
            "MLflow tracking URI %s, experiment %s",
            mlflow_cfg.tracking_uri,
            self.experiment_name,
        )

    @contextmanager
    def start_run(self, run_name: str | None = None) -> Iterator[str]:
        """Open a run in the configured experiment; yields its run id."""
        mlflow.set_experiment(self.experiment_name)
        with mlflow.start_run(run_name=run_name) as run:
            yield str(run.info.run_id)

    def log_params(self, params: Mapping[str, object]) -> None:
        """Log params on the active run."""
        mlflow.log_params(dict(params))

    def log_metrics(self, metrics: Mapping[str, float]) -> None:
        """Log metrics on the active run."""
        mlflow.log_metrics(dict(metrics))

    def set_tags(self, tags: Mapping[str, str]) -> None:
        """Set tags on the active run."""
        mlflow.set_tags(dict(tags))

    def log_text(self, text: str, artifact_file: str) -> None:
        """Log ``text`` at the exact artifact path ``artifact_file``."""
        mlflow.log_text(text, artifact_file)

    def log_dict(self, data: Any, artifact_file: str) -> None:
        """Log ``data`` as JSON at the exact artifact path ``artifact_file``."""
        mlflow.log_dict(data, artifact_file)

    def log_artifact(
        self, local_path: str | Path, artifact_path: str | None = None
    ) -> None:
        """Copy a local file into the active run (under ``artifact_path``)."""
        mlflow.log_artifact(str(local_path), artifact_path=artifact_path)

    def log_model(self, model: Any, registered_model_name: str) -> str | None:
        """Log and register ``model`` with cloudpickle.

        MLflow 3.x defaults to skops, which refuses XGBoost models and the
        custom baseline / wrapper classes unless they are whitelisted.
        """
        info = log_model(
            sk_model=model,
            name="model",
            registered_model_name=registered_model_name,
            serialization_format="cloudpickle",
        )
        version = getattr(info, "registered_model_version", None)
        return str(version) if version else None

    def version_by_alias(self, name: str, alias: str) -> ModelVersionInfo | None:
        """The version holding ``alias`` (``tracking.errors.alias_version``)."""
        return alias_version(self.client, name, alias)

    def set_alias(self, name: str, alias: str, version: str) -> None:
        """Point ``alias`` of registered model ``name`` at ``version``."""
        self.client.set_registered_model_alias(name=name, alias=alias, version=version)

    def set_version_tag(self, name: str, version: str, key: str, value: str) -> None:
        """Tag a registered model version."""
        self.client.set_model_version_tag(name, version, key, value)

    def set_run_tag(self, run_id: str, key: str, value: str) -> None:
        """Tag a run other than the active one."""
        self.client.set_tag(run_id, key, value)
