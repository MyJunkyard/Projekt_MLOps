"""tracking/training_runs.py — logging and registering a training run.

Params, tags, metrics, artifacts and the registered model version of one
train run (docs/contracts.md §6-7).
"""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from src.common.families import is_known_future
from src.common.hashing import compute_params_hash, get_git_commit_hash
from src.common.paths import raw_manifest
from src.common.schema import FeatureSchema
from src.common.splits import split_params
from src.common.superset import read_manifest, superset_paths
from src.config.loader import get_active_config_path
from src.config.models import PipelineConfig
from src.tracking.artifacts import (
    FEATURE_IMPORTANCES_ARTIFACT,
    LEARNING_CURVE_ARTIFACT,
    LOGGED_CONFIG,
    PREDICTIONS_VAL_ARTIFACT,
    TRAINING_HISTORY_ARTIFACT,
    predictions_file,
)
from src.tracking.client import Tracker
from src.tracking.schema_artifact import SCHEMA_ARTIFACT_NAME
from src.tracking.tags import PROMOTED_TAG, STAGE

MODULE_LOGGER_NAME = "src.tracking.training_runs"
logger = logging.getLogger(MODULE_LOGGER_NAME)


@dataclass
class RunRecord:
    """Everything one training run logs (docs/contracts.md §6-7).

    Attributes:
        model: The fitted model (scikit-learn compatible).
        metrics: Validation metrics by name.
        registered_model_name: Registered-model name: the model-type key
            (``xgboost``) or ``baseline_*``.
        run_name: MLflow run name.
        candidate: Whether the version may become champion (the primary
            model, never a baseline): it gets the challenger alias, and the
            champion alias when ``mlflow.promote_to_production`` is true.
        is_baseline: Baselines carry no feature schema and no objective tags.
        feature_names: Feature columns, for the feature importances.
        feature_schema: The resolved subset schema the model was trained on,
            logged as ``config/features_schema.json``; ``None`` skips the
            artifact and the schema-derived params.
        row_counts: Rows per split after the NaN / warm-up policy
            (``{"train": n, "val": n, "test": n}``), logged as
            ``n_rows_*``.
        best_iteration: Early-stopping best iteration.
        best_score: Early-stopping best validation score.
        naive_period_resolved: The seasonal-naive period actually used.
        predictions: Val predictions, logged as ``predictions_val.parquet``.
        learning_curve: ``{"val_0": [{"iteration": i, "<eval_metric>": v}]}``,
            logged as ``learning_curve.json``.
        training_history: Wrapper per-epoch history; logged as
            ``learning_curve.json`` (``{"val_0": history}``) when there is no
            ``learning_curve``, else as ``training_history.json``.
        model_tags: Tags of the run and of the registered version
            (``requires_context``, ``output_horizon`` — read by serving to
            refuse models it cannot serve).
    """

    model: Any
    metrics: dict[str, float]
    registered_model_name: str
    run_name: str | None = None
    candidate: bool = False
    is_baseline: bool = False
    feature_names: list[str] | None = None
    feature_schema: FeatureSchema | None = None
    row_counts: dict[str, int] | None = None
    best_iteration: int | None = None
    best_score: float | None = None
    naive_period_resolved: int | None = None
    predictions: pd.DataFrame | None = None
    learning_curve: dict | None = None
    training_history: list[dict] | None = None
    model_tags: dict[str, str] = field(default_factory=dict)


def log_predictions_artifact(
    tracker: Tracker, predictions: pd.DataFrame, artifact_name: str
) -> None:
    """Log a predictions frame as ``<artifact_name>`` at the run root.

    Args:
        tracker: Tracker with an active run.
        predictions: Frame with ``timestamp``, ``y_true``, ``y_pred`` (plus
            ``origin_timestamp`` / ``horizon_step`` for multi-step runs).
        artifact_name: Final artifact file name, e.g.
            ``predictions_val.parquet``.
    """
    with predictions_file(predictions, artifact_name) as path:
        tracker.log_artifact(path)


def _log_param_once(
    tracker: Tracker, key: str, value: object, seen: set[str]
) -> None:
    """Log one MLflow param, refusing to overwrite an already-logged key.

    MLflow raises on a duplicate key with a different value, so a collision
    (a pipeline bug, since config-echo keys are dotted config paths and
    derived params are plain names) must fail here, naming the key, rather
    than deep inside the tracking store.

    Args:
        tracker: Tracker with an active run.
        key: Param name (already section-prefixed by the caller).
        value: Scalar param value (lists must be pre-joined by the caller).
        seen: Keys already logged in this run.

    Raises:
        ValueError: If ``key`` was already logged in this run.
    """
    if key in seen:
        raise ValueError(
            f"MLflow param {key!r} would be logged twice in one run "
            "(see docs/contracts.md §6 for the param naming convention)."
        )
    seen.add(key)
    tracker.log_params({key: value})


def _join(values: list) -> str:
    """Comma-join a list of scalars for a flat MLflow param.

    ``str(list)`` would render ``"[3, 6, 12]"`` — unreadable in the compare
    table and un-sortable — so ``order: [1, 2]`` becomes ``"1,2"`` and
    ``smooth_windows: [3, 6, 12]`` becomes ``"3,6,12"``.

    Args:
        values: The list of scalar values (ints, strings, ...).

    Returns:
        The comma-joined string (``""`` for an empty list).
    """
    return ",".join(str(v) for v in values)


def _flatten(prefix: str, value: object, out: dict[str, object]) -> None:
    """Flatten nested dicts into ``{dotted.path: scalar}`` (lists joined)."""
    if isinstance(value, dict):
        for key, child in value.items():
            _flatten(f"{prefix}.{key}", child, out)
    elif isinstance(value, list):
        out[prefix] = _join(value)
    else:
        out[prefix] = "null" if value is None else value


def config_echo(cfg: PipelineConfig) -> dict[str, object]:
    """The run params that echo the configuration, keyed by config path.

    Covers every leaf of ``temporal``, ``features`` (except ``select``, which
    the caller logs as the run's selection) and ``model`` — e.g.
    ``temporal.strategy``, ``features.target.derivative.smooth_windows``,
    ``model.params.n_estimators``. Lists are comma-joined (:func:`_join`).

    Args:
        cfg: The validated pipeline configuration.

    Returns:
        ``{dotted config path: scalar value}``.
    """
    out: dict[str, object] = {}
    _flatten("temporal", cfg.temporal.model_dump(), out)
    _flatten("features", cfg.features.model_dump(exclude={"select"}), out)
    _flatten("model", cfg.model.model_dump(), out)
    return out


def log_feature_importances(
    tracker: Tracker, model: Any, feature_names: list[str]
) -> None:
    """Log model feature importances as a JSON artifact.

    Args:
        tracker: Tracker with an active run.
        model: A fitted model with a ``feature_importances_`` attribute.
        feature_names: List of feature column names.
    """
    if not hasattr(model, "feature_importances_"):
        return

    importances = model.feature_importances_
    if len(importances) == 0:
        return
    if len(importances) != len(feature_names):
        logger.warning(
            "feature importances not logged: %d values for %d feature names",
            len(importances),
            len(feature_names),
        )
        return

    importance_dict = {
        name: float(imp) for name, imp in zip(feature_names, importances, strict=True)
    }

    # Sort by importance descending
    importance_dict = dict(
        sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
    )
    tracker.log_dict(importance_dict, FEATURE_IMPORTANCES_ARTIFACT)


def log_training_run(
    tracker: Tracker, cfg: PipelineConfig, record: RunRecord
) -> str:
    """Log one training run and register its model.

    Logs:
    - The config echo (:func:`config_echo`): every leaf of ``temporal``,
      ``features`` and ``model`` as a param keyed by its dotted config path
      (``temporal.strategy``, ``features.target.recent.hours``,
      ``model.params.n_estimators``, …), lists comma-joined
    - The run's selection (``features.select.families`` /
      ``features.select.columns``), the families of the superset it read
      (``superset_families``, from the superset manifest) and — only when
      the record has a ``feature_schema`` — the families it trained on
      (``feature_families``, ``n_features``, ``n_features_known``,
      ``n_features_observed``). Every param goes through
      :func:`_log_param_once`, so a duplicate key fails loudly here, not
      inside MLflow.
    - The resolved split (``common.splits.split_params``): ``split_mode``,
      ``train_end_resolved``, ``val_end_resolved``, ``test_end_resolved``.
      ``cfg.data`` must carry concrete boundaries (a rolling split resolved
      by the caller); evaluate reads them back.
    - Per-split row counts as ``n_rows_train/_val/_test`` when given
    - ``run_tags`` from config as tags; ``stage`` (``STAGE``)
    - The resolved subset feature schema as ``config/features_schema.json``
    - Full ``params.yaml``, the raw-data manifest (``config/manifest.json`` +
      ``manifest_sha256`` tag) and the superset manifest
      (``config/superset/manifest.json`` + ``superset_path`` /
      ``superset_materialisation_hash`` tags) for provenance
    - Tags: ``params_hash`` (SHA256 fingerprint), ``git_commit``, ``stage``

    A candidate's registered version gets the challenger alias
    (``mlflow.challenger_alias``), and the champion alias
    (``mlflow.champion_alias``) only when ``mlflow.promote_to_production`` is
    true; otherwise ``python -m src promote`` moves the champion
    (``training.promote``). Baselines get neither alias.

    Args:
        tracker: Where the run is logged.
        cfg: The validated ``PipelineConfig``.
        record: What the run logs.

    Returns:
        The run ID.
    """
    with tracker.start_run(run_name=record.run_name) as run_id:
        # Apply run_tags immediately, before any other tag, so the
        # EXPERIMENTS.md convention keys are the first thing written. An
        # invalid key never reaches here — MlflowConfig.run_tags is validated
        # at load (RESERVED_RUN_TAGS) — so there is no WARNING branch.
        if cfg.mlflow.run_tags:
            tracker.set_tags(
                {key: str(value) for key, value in cfg.mlflow.run_tags.items()}
            )

        # Every param flows through one guard so a model.params key
        # colliding with a pipeline-prefixed key fails here with a clear
        # message, instead of inside MLflow's "Changing param values" error.
        seen: set[str] = set()

        # Config echo: every leaf of temporal / features (minus select) /
        # model, keyed by its dotted config path, so a run's params mirror
        # the config tree and a new config leaf is echoed automatically.
        for key, value in config_echo(cfg).items():
            _log_param_once(tracker, key, value, seen)

        # The run's selection (config echo of features.select).
        select = cfg.features.select
        _log_param_once(
            tracker,
            "features.select.families",
            "all" if select is None else (_join(select.families) or "-"),
            seen,
        )
        _log_param_once(
            tracker,
            "features.select.columns",
            "-" if select is None else (_join(select.columns) or "-"),
            seen,
        )

        # What the superset the run read actually contains (its manifest).
        _log_superset_families(tracker, cfg, seen)

        # Log the run's own feature selection (from resolved subset schema)
        _log_selection_params(tracker, record.feature_schema, seen)

        # The resolved split, so evaluate scores the run on its own window
        for key, value in split_params(cfg.data).items():
            _log_param_once(tracker, key, value, seen)

        # Log per-split row counts
        _log_row_counts(tracker, record.row_counts, seen)

        # Log early-stopping and seasonal-naive params
        _log_fit_params(tracker, record, seen)

        # Log params hash for quick run comparison
        tracker.set_tags({"params_hash": compute_params_hash()})

        # Log the active config file as ``config/params.yaml`` (stable name
        # whatever file --config pointed at) for reproducibility.
        params_path = Path(get_active_config_path())
        if params_path.exists():
            tracker.log_text(params_path.read_text(encoding="utf-8"), LOGGED_CONFIG)

        # Log provenance: raw-data manifest + sha256 tag
        _log_manifest_provenance(tracker, cfg)

        # Log the superset manifest: the provenance of the feature
        # superset this run trained on. Nested under ``config/superset/`` so
        # its ``manifest.json`` basename does not overwrite the raw-data
        # ``config/manifest.json`` (same basename, verified collision).
        # Missing or corrupt manifest → WARNING only: provenance must never
        # fail a trained run (``read_manifest`` returns ``None`` for both).
        superset_paths_for_run = superset_paths(cfg)
        superset_manifest = read_manifest(superset_paths_for_run)
        if superset_manifest is not None:
            # Stable artifact name whatever the on-disk (per-resolution or
            # legacy) manifest file is called.
            tracker.log_text(
                superset_manifest.model_dump_json(indent=2),
                "config/superset/manifest.json",
            )
            tracker.set_tags(
                {
                    "superset_path": str(superset_paths_for_run.parquet),
                    "superset_materialisation_hash": (
                        superset_manifest.materialisation_hash
                    ),
                }
            )
        else:
            logger.warning(
                "No superset manifest found at %s — run provenance tags "
                "(superset_path, superset_materialisation_hash) are skipped.",
                superset_paths_for_run.manifest,
            )

        # Log the feature schema sidecar: the metadata registry describing
        # every column of the superset. It logs the RESOLVED SUBSET schema
        # (the per-run model-instance link) rather than the
        # whole-superset file, so serving/evaluation can resolve a model's
        # exact input contract from its own run's artifacts.
        feature_schema = record.feature_schema
        if feature_schema is not None:
            # log_text writes to the exact relative path, the fixed path
            # read_feature_schema looks up (no temp file, no basename
            # suffixing as with log_artifact).
            tracker.log_text(
                feature_schema.model_dump_json(indent=2),
                "config/" + SCHEMA_ARTIFACT_NAME,
            )
            logger.info(
                "Logged subset feature schema (%d columns) as config/%s",
                len(feature_schema.columns),
                SCHEMA_ARTIFACT_NAME,
            )
        elif record.is_baseline:
            # Baselines don't use model features, so they intentionally
            # carry no subset schema. Logged at DEBUG rather than WARNING
            # so dashboards and alerting don't treat it as a pipeline failure.
            logger.debug(
                "Baseline model logged without feature schema "
                "(expected — baselines do not use model features)."
            )
        else:
            logger.warning(
                "No feature schema supplied — run consumers cannot resolve "
                "this run's input columns from artifacts."
            )

        # Log metrics
        tracker.log_metrics(record.metrics)

        # Training artifacts at exact run-root names.
        if record.predictions is not None:
            log_predictions_artifact(
                tracker, record.predictions, PREDICTIONS_VAL_ARTIFACT
            )
            logger.info("logged val-split predictions as %s", PREDICTIONS_VAL_ARTIFACT)
        if record.learning_curve is not None:
            tracker.log_dict(record.learning_curve, LEARNING_CURVE_ARTIFACT)
            logger.info("logged learning curve as %s", LEARNING_CURVE_ARTIFACT)
        if record.training_history:
            # One producer per file: the wrapper history is THE learning
            # curve unless an early-stopping curve was logged already.
            history_name = (
                TRAINING_HISTORY_ARTIFACT
                if record.learning_curve is not None
                else LEARNING_CURVE_ARTIFACT
            )
            tracker.log_dict({"val_0": record.training_history}, history_name)
            logger.info("logged wrapper training history as %s", history_name)

        # Log model to MLflow, register, and optionally promote to champion
        _log_model_and_aliases(tracker, cfg, record)
        promote = record.candidate and cfg.mlflow.promote_to_production

        # Log feature importances if available
        if record.feature_names is not None:
            log_feature_importances(tracker, record.model, record.feature_names)

        # Log run tags (git_commit, stage, model_type, is_baseline, etc.)
        _log_run_tags(tracker, cfg, record, promote)
        if record.model_tags:
            tracker.set_tags(
                {key: str(value) for key, value in record.model_tags.items()}
            )

        logger.info("MLflow run ID: %s", run_id)

    return run_id


def _log_manifest_provenance(tracker: Tracker, cfg: PipelineConfig) -> None:
    """Log the raw-data manifest artifact and its sha256 tag."""
    raw_manifest_path = raw_manifest(cfg.data.raw_path)
    if raw_manifest_path.exists():
        tracker.log_artifact(raw_manifest_path, artifact_path="config")
        try:
            manifest_sha = json.loads(
                raw_manifest_path.read_text(encoding="utf-8")
            ).get("sha256")
            if manifest_sha:
                tracker.set_tags({"manifest_sha256": manifest_sha})
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Could not read %s: %s", raw_manifest_path, exc)


def _log_superset_families(
    tracker: Tracker, cfg: PipelineConfig, seen: set[str]
) -> None:
    """Log ``superset_families`` from the manifest of the superset read.

    The families come from what was materialised, not from the config, so
    a config edited after the last featurise cannot misreport the superset.
    Baselines and runs without a manifest log nothing.
    """
    manifest = read_manifest(superset_paths(cfg))
    if manifest is not None:
        _log_param_once(
            tracker, "superset_families", _join(sorted(manifest.families)), seen
        )


def _log_selection_params(
    tracker: Tracker, feature_schema: FeatureSchema | None, seen: set[str]
) -> None:
    """Log the run's own feature selection from the resolved subset schema.

    ``n_features_known`` counts known-future inputs (availability
    ``known_future``/``forecastable``); ``n_features_observed`` the rest.
    """
    if feature_schema is not None:
        names = feature_schema.feature_names()
        n_known = sum(
            is_known_future(feature_schema.columns[n].availability)
            for n in names
        )
        _log_param_once(tracker, "n_features", len(names), seen)
        _log_param_once(tracker, "n_features_known", n_known, seen)
        _log_param_once(tracker, "n_features_observed", len(names) - n_known, seen)
        _log_param_once(
            tracker, "feature_families", _join(feature_schema.families()), seen
        )


def _log_row_counts(
    tracker: Tracker, row_counts: dict[str, int] | None, seen: set[str]
) -> None:
    """Log per-split row counts as n_rows_train/_val/_test."""
    if row_counts is not None:
        for split, count in row_counts.items():
            _log_param_once(tracker, f"n_rows_{split}", int(count), seen)


def _log_fit_params(tracker: Tracker, record: RunRecord, seen: set[str]) -> None:
    """Log the early-stopping result and the resolved seasonal-naive period."""
    if record.best_iteration is not None:
        _log_param_once(tracker, "best_iteration", int(record.best_iteration), seen)
    if record.best_score is not None:
        _log_param_once(tracker, "best_score", float(record.best_score), seen)
    if record.naive_period_resolved is not None:
        _log_param_once(
            tracker,
            "naive_period_resolved",
            int(record.naive_period_resolved),
            seen,
        )


def _log_model_and_aliases(
    tracker: Tracker, cfg: PipelineConfig, record: RunRecord
) -> None:
    """Log the model, register it, tag the version, set its aliases.

    Every model — including the ``DirectEnsemble`` of the ``direct`` strategy
    and the sequence wrappers — is logged with cloudpickle and registered (no
    raw-blob side path).

    A candidate version gets the challenger alias and the version tag
    ``promoted`` (``true`` when the config also moves the champion here,
    else ``false`` until ``promote`` moves it).

    Args:
        tracker: Tracker with an active run.
        cfg: The validated config (``mlflow`` aliases and policy).
        record: The run's record (model, name, ``candidate``, model tags).
    """
    name = record.registered_model_name
    version = tracker.log_model(record.model, name)
    if version is None:
        logger.debug("model logged without a registered version")
        return

    for tag_key, tag_value in record.model_tags.items():
        tracker.set_version_tag(name, version, tag_key, str(tag_value))
    if not record.candidate:
        logger.debug("model version %s registered without aliases", version)
        return

    promote = cfg.mlflow.promote_to_production
    tracker.set_version_tag(name, version, PROMOTED_TAG, "true" if promote else "false")
    aliases = [cfg.mlflow.challenger_alias]
    if promote:
        aliases.append(cfg.mlflow.champion_alias)
    for alias in aliases:
        tracker.set_alias(name, alias, version)
        logger.info("Model version %s set as '%s' alias", version, alias)
    if not promote:
        logger.info(
            "champion alias left in place (mlflow.promote_to_production is "
            "false); run `python -m src promote` to decide"
        )


def _log_run_tags(
    tracker: Tracker, cfg: PipelineConfig, record: RunRecord, promote: bool
) -> None:
    """Log run tags: git_commit, stage, model_type, etc.

    ``model_type`` is the registered-model name of THIS run (baselines are
    ``baseline_*``, not the configured primary model type).
    """
    tags = {
        "git_commit": get_git_commit_hash(),
        "stage": STAGE,
        "model_type": record.registered_model_name,
        "is_baseline": "true" if record.is_baseline else "false",
        PROMOTED_TAG: "true" if promote else "false",
    }
    if not record.is_baseline:
        # The primary model's objective / eval_metric (not a baseline's).
        for key in ("objective", "eval_metric"):
            value = cfg.model.params.get(key)
            if value is not None:
                tags[key] = str(value)
    tracker.set_tags(tags)
