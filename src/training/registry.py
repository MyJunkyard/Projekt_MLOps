"""training/registry.py — MLflow logging, registration, and promotion.

The MLflow mechanics are a separate role from the training orchestration.
"""

import logging
import tempfile
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.sklearn import log_model

from src.common.families import is_known_future
from src.common.hashing import compute_params_hash, get_git_commit_hash
from src.common.paths import raw_manifest
from src.common.schema import FeatureSchema
from src.common.schema_artifact import SCHEMA_ARTIFACT_NAME
from src.common.splits import split_params
from src.common.superset import read_manifest, superset_paths
from src.config.loader import get_active_config_path
from src.config.models import PipelineConfig

MODULE_LOGGER_NAME = "src.training.registry"
logger = logging.getLogger(MODULE_LOGGER_NAME)

#: Project stage, logged as the ``stage`` run tag so runs from different
#: stages stay distinguishable. Written by code — never authorable in config.
STAGE = "5"

#: Model-version (and run) tag: whether the version became champion.
PROMOTED_TAG = "promoted"

#: Run tag naming a non-training run's purpose (``kind=promotion`` /
#: ``kind=monitoring``); ``report`` leaves such runs out.
KIND_TAG = "kind"

#: Run-root artifact names (docs/contracts.md §6). Exact names matter:
#: ``modeling.comparison.load_predictions`` reads ``predictions_{split}``.
PREDICTIONS_VAL_ARTIFACT = "predictions_val.parquet"
LEARNING_CURVE_ARTIFACT = "learning_curve.json"
TRAINING_HISTORY_ARTIFACT = "training_history.json"
FEATURE_IMPORTANCES_ARTIFACT = "feature_importances/feature_importances.json"


def log_predictions_artifact(predictions: pd.DataFrame, artifact_name: str) -> None:
    """Log a predictions frame as ``<artifact_name>`` at the run root.

    ``log_artifact`` keeps the local file's basename, so the parquet is
    written under its exact final name inside a temporary directory (a
    ``mkstemp`` file would carry a random name, and
    ``predictions_val.parquet`` would never exist).

    Args:
        predictions: Frame with ``timestamp``, ``y_true``, ``y_pred`` (plus
            ``origin_timestamp`` / ``horizon_step`` for multi-step runs).
        artifact_name: Final artifact file name, e.g.
            ``predictions_val.parquet``.
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        path = Path(tmp_dir) / artifact_name
        predictions.to_parquet(path, index=False)
        mlflow.log_artifact(str(path))


def _log_param_once(key: str, value: object, seen: set[str]) -> None:
    """Log one MLflow param, refusing to overwrite an already-logged key.

    MLflow raises on a duplicate key with a different value, so a collision
    (a pipeline bug, since config-echo keys are dotted config paths and
    derived params are plain names) must fail here, naming the key, rather
    than deep inside the tracking store.

    Args:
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
    mlflow.log_param(key, value)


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


def log_feature_importances(model, feature_names: list[str]) -> None:
    """Log model feature importances as a JSON artifact to MLflow.

    Args:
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
    mlflow.log_dict(importance_dict, FEATURE_IMPORTANCES_ARTIFACT)


def log_to_mlflow(
    model,
    metrics: dict[str, float],
    cfg: PipelineConfig,
    registered_model_name: str,
    feature_names: list[str] | None = None,
    run_name: str | None = None,
    promote_to_production: bool = False,
    feature_schema: FeatureSchema | None = None,
    row_counts: dict[str, int] | None = None,
    *,
    best_iteration: int | None = None,
    best_score: float | None = None,
    naive_period_resolved: int | None = None,
    predictions: pd.DataFrame | None = None,
    learning_curve: dict | None = None,
    training_history: list[dict] | None = None,
    is_baseline: bool = False,
    model_tags: dict[str, str] | None = None,
) -> str:
    """Log model, params, and metrics to MLflow.

    Logs:
    - The config echo (:func:`config_echo`): every leaf of ``temporal``,
      ``features`` and ``model`` as a param keyed by its dotted config path
      (``temporal.strategy``, ``features.target.recent.hours``,
      ``model.params.n_estimators``, …), lists comma-joined
    - The run's selection (``features.select.families`` /
      ``features.select.columns``), the families of the superset it read
      (``superset_families``, from the superset manifest) and — only when
      ``feature_schema`` is passed — the families it trained on
      (``feature_families``, ``n_features``, ``n_features_known``,
      ``n_features_observed``). Every param goes through
      :func:`_log_param_once`, so a duplicate key fails loudly here, not
      inside MLflow.
    - The resolved split (``common.splits.split_params``): ``split_mode``,
      ``train_end_resolved``, ``val_end_resolved``, ``test_end_resolved``.
      ``cfg.data`` must carry concrete boundaries (a rolling split resolved
      by the caller); evaluate reads them back.
    - Per-split row counts as ``n_rows_train/_val/_test`` when given
    - ``run_tags`` from config as MLflow tags; ``stage`` (``STAGE``)
    - The resolved subset feature schema as ``config/features_schema.json``
    - Full ``params.yaml``, the raw-data manifest (``config/manifest.json`` +
      ``manifest_sha256`` tag) and the superset manifest
      (``config/superset/manifest.json`` + ``superset_path`` /
      ``superset_materialisation_hash`` tags) for provenance
    - Tags: ``params_hash`` (SHA256 fingerprint), ``git_commit``, ``stage``

    If ``promote_to_production`` is True (the primary model) and the model
    was registered, the new version gets the challenger alias
    (``mlflow.challenger_alias``); it also gets the champion alias
    (``mlflow.champion_alias``) only when ``mlflow.promote_to_production`` is
    true in the config. Otherwise ``python -m src promote`` moves the champion
    (``training.promote``). Baselines get neither alias.

    Args:
        model: A fitted scikit-learn-compatible model.
        metrics: Dict of metric name to value.
        cfg: The validated ``PipelineConfig``.
        registered_model_name: MLflow registered-model name (bare model-type
            key, e.g. `xgboost` or `baseline_persistence`). This is the
            name under which the model is registered and promoted.
        feature_names: List of feature column names (for feature importances).
        feature_schema: The RESOLVED SUBSET ``FeatureSchema`` actually trained
            on. Logged as ``config/features_schema.json`` so serving and
            evaluation can resolve this model's exact input contract from its
            own run. When ``None`` the artifact is skipped
            with a warning and the schema-derived params (``feature_families``,
            ``n_features``, ``n_features_known``/``_observed``) are omitted.
        row_counts: Optional ``{"train": n, "val": n, "test": n}`` of rows per
            split *after* the NaN/warm-up policy — the number the model
            actually saw. Logged as ``n_rows_train/_val/_test`` so a
            silent row-set shift is visible in the compare table. ``None``
            logs no row-count params.
        run_name: Optional name for the MLflow run.
        promote_to_production: Whether the run is a promotion candidate
            (the primary model): its version gets the challenger alias, and
            the champion alias when the config allows it. Defaults to False
            (baselines are registered but never become candidates).
        best_iteration: Early-stopping best iteration (param), if any.
        best_score: Early-stopping best validation score (param), if any.
        naive_period_resolved: The seasonal-naive period actually used.
        predictions: Val-split predictions, logged as
            ``predictions_val.parquet`` at the run root.
        learning_curve: ``{"val_0": [{"iteration": i, "<eval_metric>": v}]}``,
            logged as ``learning_curve.json``.
        training_history: Wrapper per-epoch history; logged as
            ``learning_curve.json`` (``{"val_0": history}``) when no
            ``learning_curve`` is given, else as ``training_history.json``.
        is_baseline: Baseline runs carry no feature schema (debug log only).
        model_tags: Extra tags written to the run AND the registered model
            version (e.g. ``requires_context``, ``output_horizon`` — read by
            serving to refuse models it cannot serve).

    Returns:
        The MLflow run ID as a string.
    """
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment_name)


    with mlflow.start_run(run_name=run_name) as run:
        run_id = run.info.run_id

        # Apply run_tags immediately, before any other tag, so the
        # EXPERIMENTS.md convention keys are the first thing written. An
        # invalid key never reaches here — MlflowConfig.run_tags is validated
        # at load (RESERVED_RUN_TAGS) — so there is no WARNING branch.
        for tag_key, tag_value in cfg.mlflow.run_tags.items():
            mlflow.set_tag(tag_key, str(tag_value))

        # Every param flows through one guard so a model.params key
        # colliding with a pipeline-prefixed key fails here with a clear
        # message, instead of inside MLflow's "Changing param values" error.
        seen: set[str] = set()

        # Config echo: every leaf of temporal / features (minus select) /
        # model, keyed by its dotted config path, so a run's params mirror
        # the config tree and a new config leaf is echoed automatically.
        for key, value in config_echo(cfg).items():
            _log_param_once(key, value, seen)

        # The run's selection (config echo of features.select).
        select = cfg.features.select
        _log_param_once(
            "features.select.families",
            "all" if select is None else (_join(select.families) or "-"),
            seen,
        )
        _log_param_once(
            "features.select.columns",
            "-" if select is None else (_join(select.columns) or "-"),
            seen,
        )

        # What the superset the run read actually contains (its manifest).
        _log_superset_families(cfg, seen)

        # Log the run's own feature selection (from resolved subset schema)
        _log_selection_params(feature_schema, seen)

        # The resolved split, so evaluate scores the run on its own window
        for key, value in split_params(cfg.data).items():
            _log_param_once(key, value, seen)

        # Log per-split row counts
        _log_row_counts(row_counts, seen)

        # Log early-stopping and seasonal-naive params
        _log_fit_params(best_iteration, best_score, naive_period_resolved, seen)

        # Log params hash for quick run comparison
        params_hash = compute_params_hash()
        mlflow.set_tag("params_hash", params_hash)

        # Log the active config file as ``config/params.yaml`` (stable name
        # whatever file --config pointed at) for reproducibility.
        params_path = Path(get_active_config_path())
        if params_path.exists():
            mlflow.log_text(
                params_path.read_text(encoding="utf-8"), "config/params.yaml"
            )

        # Log provenance: raw-data manifest + sha256 tag
        _log_manifest_provenance(cfg)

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
            mlflow.log_text(
                superset_manifest.model_dump_json(indent=2),
                "config/superset/manifest.json",
            )
            mlflow.set_tag("superset_path", str(superset_paths_for_run.parquet))
            mlflow.set_tag(
                "superset_materialisation_hash",
                superset_manifest.materialisation_hash,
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
        if feature_schema is not None:
            # Log straight to the canonical artifact path. log_text(...,
            # artifact_file=...) writes to the exact relative path (no basename
            # suffixing), so this lands at config/features_schema.json - the fixed
            # path read_feature_schema always
            # looks up. No temp file is needed: unlike log_artifact, which needs a
            # real local file to copy and appends its basename, log_text takes a
            # destination path.
            mlflow.log_text(
                feature_schema.model_dump_json(indent=2),
                artifact_file="config/" + SCHEMA_ARTIFACT_NAME,
            )
            logger.info(
                "Logged subset feature schema (%d columns) as config/%s",
                len(feature_schema.columns),
                SCHEMA_ARTIFACT_NAME,
            )
        elif is_baseline:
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
        for name, value in metrics.items():
            mlflow.log_metric(name, value)

        # Training artifacts at exact run-root names.
        if predictions is not None:
            log_predictions_artifact(predictions, PREDICTIONS_VAL_ARTIFACT)
            logger.info("logged val-split predictions as %s", PREDICTIONS_VAL_ARTIFACT)
        if learning_curve is not None:
            mlflow.log_dict(learning_curve, LEARNING_CURVE_ARTIFACT)
            logger.info("logged learning curve as %s", LEARNING_CURVE_ARTIFACT)
        if training_history:
            # One producer per file: the wrapper history is THE learning
            # curve unless an early-stopping curve was logged already.
            history_name = (
                TRAINING_HISTORY_ARTIFACT
                if learning_curve is not None
                else LEARNING_CURVE_ARTIFACT
            )
            mlflow.log_dict({"val_0": training_history}, history_name)
            logger.info("logged wrapper training history as %s", history_name)

        # Log model to MLflow, register, and optionally promote to champion
        _log_model_and_promote(
            model,
            cfg,
            registered_model_name,
            promote_to_production,
            model_tags or {},
        )
        promote = promote_to_production and cfg.mlflow.promote_to_production

        # Log feature importances if available
        if feature_names is not None:
            log_feature_importances(model, feature_names)

        # Log run tags (git_commit, stage, model_type, is_baseline, etc.)
        _log_run_tags(cfg, registered_model_name, is_baseline, promote)
        for tag_key, tag_value in (model_tags or {}).items():
            mlflow.set_tag(tag_key, str(tag_value))

        logger.debug("MLflow tracking URI: %s", cfg.mlflow.tracking_uri)
        logger.debug("MLflow experiment: %s", cfg.mlflow.experiment_name)
        logger.info("MLflow run ID: %s", run_id)

    return run_id


def _log_manifest_provenance(cfg: PipelineConfig) -> None:
    """Log the raw-data manifest artifact and its sha256 tag."""
    raw_manifest_path = raw_manifest(cfg.data.raw_path)
    if raw_manifest_path.exists():
        mlflow.log_artifact(str(raw_manifest_path), artifact_path="config")
        import json as _json  # local import avoids any scope ambiguity
        try:
            manifest_sha = _json.loads(
                raw_manifest_path.read_text(encoding="utf-8")
            ).get("sha256")
            if manifest_sha:
                mlflow.set_tag("manifest_sha256", manifest_sha)
        except (_json.JSONDecodeError, OSError) as exc:
            logger.warning("Could not read %s: %s", raw_manifest_path, exc)


def _log_superset_families(cfg: PipelineConfig, seen: set[str]) -> None:
    """Log ``superset_families`` from the manifest of the superset read.

    The families come from what was materialised, not from the config, so
    a config edited after the last featurise cannot misreport the superset.
    Baselines and runs without a manifest log nothing.
    """
    manifest = read_manifest(superset_paths(cfg))
    if manifest is not None:
        _log_param_once("superset_families", _join(sorted(manifest.families)), seen)


def _log_selection_params(
    feature_schema: FeatureSchema | None, seen: set[str]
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
        _log_param_once("n_features", len(names), seen)
        _log_param_once("n_features_known", n_known, seen)
        _log_param_once("n_features_observed", len(names) - n_known, seen)
        _log_param_once(
            "feature_families", _join(feature_schema.families()), seen
        )


def _log_row_counts(
    row_counts: dict[str, int] | None, seen: set[str]
) -> None:
    """Log per-split row counts as n_rows_train/_val/_test."""
    if row_counts is not None:
        for split, count in row_counts.items():
            _log_param_once(f"n_rows_{split}", int(count), seen)


def _log_fit_params(
    best_iteration: int | None,
    best_score: float | None,
    naive_period_resolved: int | None,
    seen: set[str],
) -> None:
    """Log the early-stopping result and the resolved seasonal-naive period."""
    if best_iteration is not None:
        _log_param_once("best_iteration", int(best_iteration), seen)
    if best_score is not None:
        _log_param_once("best_score", float(best_score), seen)
    if naive_period_resolved is not None:
        _log_param_once("naive_period_resolved", int(naive_period_resolved), seen)


def _log_model_and_promote(
    model,
    cfg: PipelineConfig,
    registered_model_name: str,
    candidate: bool,
    model_tags: dict[str, str],
) -> None:
    """Log the model, register it, tag the version, set its aliases.

    Every model — including the ``DirectEnsemble`` of the ``direct`` strategy
    and the sequence wrappers — goes through ``mlflow.sklearn.log_model``
    with cloudpickle, so it is always registered (no raw-blob side path).

    A candidate version gets the challenger alias and the version tag
    ``promoted`` (``true`` when the config also moves the champion here,
    else ``false`` until ``promote`` moves it).

    Args:
        model: The fitted model.
        cfg: The validated config (``mlflow`` aliases and policy).
        registered_model_name: Registered-model name (the model-type key).
        candidate: Whether the version may become champion (not a baseline).
        model_tags: Extra version tags (``requires_context``, ...).
    """
    # Use cloudpickle serialization: MLflow 3.x defaults to skops, which
    # refuses to serialize XGBoost models and the custom baseline/wrapper
    # classes unless they are explicitly whitelisted.
    model_info = log_model(
        sk_model=model,
        name="model",
        registered_model_name=registered_model_name,
        serialization_format="cloudpickle",
    )
    version = getattr(model_info, "registered_model_version", None)
    if not version:
        logger.debug("model logged without a registered version")
        return

    client = mlflow.MlflowClient()
    for tag_key, tag_value in model_tags.items():
        client.set_model_version_tag(
            registered_model_name, str(version), tag_key, str(tag_value)
        )
    if not candidate:
        logger.debug("model version %s registered without aliases", version)
        return

    promote = cfg.mlflow.promote_to_production
    client.set_model_version_tag(
        registered_model_name,
        str(version),
        PROMOTED_TAG,
        "true" if promote else "false",
    )
    aliases = [cfg.mlflow.challenger_alias]
    if promote:
        aliases.append(cfg.mlflow.champion_alias)
    for alias in aliases:
        client.set_registered_model_alias(
            name=registered_model_name, alias=alias, version=str(version)
        )
        logger.info("Model version %s set as '%s' alias", version, alias)
    if not promote:
        logger.info(
            "champion alias left in place (mlflow.promote_to_production is "
            "false); run `python -m src promote` to decide"
        )


def _log_run_tags(
    cfg: PipelineConfig,
    registered_model_name: str,
    is_baseline: bool,
    promote: bool,
) -> None:
    """Log MLflow run tags: git_commit, stage, model_type, etc.

    ``model_type`` is the registered-model name of THIS run (baselines are
    ``baseline_*``, not the configured primary model type).
    """
    mlflow.set_tag("git_commit", get_git_commit_hash())
    mlflow.set_tag("stage", STAGE)
    mlflow.set_tag("model_type", registered_model_name)
    mlflow.set_tag("is_baseline", "true" if is_baseline else "false")
    mlflow.set_tag(PROMOTED_TAG, "true" if promote else "false")
    if is_baseline:
        return  # the primary model's objective/eval_metric do not apply

    obj = cfg.model.params.get("objective")
    if obj is not None:
        mlflow.set_tag("objective", str(obj))
    em = cfg.model.params.get("eval_metric")
    if em is not None:
        mlflow.set_tag("eval_metric", str(em))

