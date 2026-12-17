"""In-memory :class:`src.tracking.client.Tracker` for unit tests.

Runs, registered versions and aliases live in dicts that tests read back
directly, so a test asserts on what was logged instead of on mock calls.
Like MLflow, it refuses to log outside a run, to change a logged param and
to alias a version that does not exist.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from src.common.errors import TrackingUnavailableError


@dataclass
class FakeRun:
    """One logged run.

    ``artifacts`` maps the artifact path to its content: the frame of a
    ``.parquet`` file, the text of a text file or of ``log_text``, the data of
    ``log_dict`` (after a JSON round trip), else the file's bytes.
    """

    run_id: str
    run_name: str | None
    params: dict[str, object] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    tags: dict[str, str] = field(default_factory=dict)
    artifacts: dict[str, Any] = field(default_factory=dict)
    model: Any = None


@dataclass
class FakeVersion:
    """One registered model version."""

    name: str
    version: str
    run_id: str
    model: Any = None
    tags: dict[str, str] = field(default_factory=dict)


class FakeTracker:
    """A tracking server and model registry in memory.

    Args:
        register_models: ``False`` makes :meth:`log_model` create no
            registered version (as MLflow without a registry).
        unreachable_aliases: Aliases whose lookup fails as a registry outage
            (:class:`TrackingUnavailableError`).
    """

    def __init__(
        self,
        *,
        register_models: bool = True,
        unreachable_aliases: frozenset[str] = frozenset(),
    ) -> None:
        self.runs: dict[str, FakeRun] = {}
        self.versions: dict[str, list[FakeVersion]] = {}
        self.aliases: dict[tuple[str, str], str] = {}
        self.register_models = register_models
        self.unreachable_aliases = unreachable_aliases
        self._active: FakeRun | None = None

    # -- runs -------------------------------------------------------------

    @contextmanager
    def start_run(self, run_name: str | None = None) -> Iterator[str]:
        """Open a run; only one may be active."""
        if self._active is not None:
            raise RuntimeError(f"run {self._active.run_id} is already active")
        run = FakeRun(run_id=f"run-{len(self.runs) + 1}", run_name=run_name)
        self.runs[run.run_id] = run
        self._active = run
        try:
            yield run.run_id
        finally:
            self._active = None

    def add_run(self, run_id: str, run_name: str | None = None) -> FakeRun:
        """Add a finished run (test setup, e.g. the run behind a version)."""
        run = FakeRun(run_id=run_id, run_name=run_name)
        self.runs[run_id] = run
        return run

    @property
    def run(self) -> FakeRun:
        """The only run logged so far (tests that log one run)."""
        if len(self.runs) != 1:
            raise AssertionError(f"expected one run, got {len(self.runs)}")
        return next(iter(self.runs.values()))

    def _current(self) -> FakeRun:
        if self._active is None:
            raise RuntimeError("no active run")
        return self._active

    def log_params(self, params: Mapping[str, object]) -> None:
        run = self._current()
        for key, value in params.items():
            if key in run.params and run.params[key] != value:
                raise ValueError(
                    f"param {key!r} changed: {run.params[key]!r} -> {value!r}"
                )
            run.params[key] = value

    def log_metrics(self, metrics: Mapping[str, float]) -> None:
        self._current().metrics.update(metrics)

    def set_tags(self, tags: Mapping[str, str]) -> None:
        self._current().tags.update(tags)

    def log_text(self, text: str, artifact_file: str) -> None:
        self._current().artifacts[artifact_file] = text

    def log_dict(self, data: Any, artifact_file: str) -> None:
        self._current().artifacts[artifact_file] = json.loads(json.dumps(data))

    def log_artifact(
        self, local_path: str | Path, artifact_path: str | None = None
    ) -> None:
        path = Path(local_path)
        name = path.name if artifact_path is None else f"{artifact_path}/{path.name}"
        if path.suffix == ".parquet":
            content: Any = pd.read_parquet(path)
        elif path.suffix in {".json", ".txt", ".md", ".yaml", ".csv"}:
            content = path.read_text(encoding="utf-8")
        else:
            content = path.read_bytes()
        self._current().artifacts[name] = content

    # -- registry ---------------------------------------------------------

    def log_model(self, model: Any, registered_model_name: str) -> str | None:
        run = self._current()
        run.model = model
        if not self.register_models:
            return None
        return self.add_version(registered_model_name, run.run_id, model=model).version

    def add_version(
        self,
        name: str,
        run_id: str,
        *,
        model: Any = None,
        tags: dict[str, str] | None = None,
        aliases: tuple[str, ...] = (),
    ) -> FakeVersion:
        """Register a new version (test setup), optionally with aliases."""
        versions = self.versions.setdefault(name, [])
        version = FakeVersion(
            name=name,
            version=str(len(versions) + 1),
            run_id=run_id,
            model=model,
            tags=dict(tags or {}),
        )
        versions.append(version)
        for alias in aliases:
            self.set_alias(name, alias, version.version)
        return version

    def version(self, name: str, version: str) -> FakeVersion:
        """A registered version (raises ``KeyError`` when absent)."""
        for candidate in self.versions.get(name, []):
            if candidate.version == version:
                return candidate
        raise KeyError(f"{name} v{version} is not registered")

    def version_by_alias(self, name: str, alias: str) -> FakeVersion | None:
        if alias in self.unreachable_aliases:
            raise TrackingUnavailableError(
                f"registry unreachable asking for {name}@{alias}", transient=True
            )
        version = self.aliases.get((name, alias))
        return None if version is None else self.version(name, version)

    def set_alias(self, name: str, alias: str, version: str) -> None:
        self.version(name, version)
        self.aliases[(name, alias)] = version

    def set_version_tag(self, name: str, version: str, key: str, value: str) -> None:
        self.version(name, version).tags[key] = value

    def set_run_tag(self, run_id: str, key: str, value: str) -> None:
        self.runs[run_id].tags[key] = value
