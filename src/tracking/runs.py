"""tracking/runs.py — reading runs back and adding results to them.

A run's model, temporal setup, split, logged config, feature columns and
predictions; the run behind a registry alias; evaluation results and DM
results added to an existing run.
"""

import logging
from datetime import date

import mlflow
import pandas as pd
import yaml
from pydantic import ValidationError

from src.common.columns import HORIZON_STEP_COL, TIMESTAMP_COL, Y_PRED_COL, Y_TRUE_COL
from src.common.schema import FeatureSchema
from src.common.selection import resolve_selection
from src.common.splits import resolve_split_for_frame, split_from_params
from src.common.superset import selection_summary
from src.config.models import DataConfig, PipelineConfig
from src.tracking.artifacts import LOGGED_CONFIG, predictions_artifact
from src.tracking.errors import alias_version, is_not_found, unavailable
from src.tracking.schema_artifact import (
    SchemaConnectionError,
    SchemaCorruptionError,
    SchemaNotFoundError,
    read_feature_schema,
)

MODULE_LOGGER_NAME = "src.tracking.runs"
logger = logging.getLogger(MODULE_LOGGER_NAME)


class RunConfigError(RuntimeError):
    """A run's logged config is missing or no longer validates."""


def load_run_config(run_id: str) -> PipelineConfig:
    """The config a run was trained with.

    Args:
        run_id: The training run.

    Returns:
        The validated logged config.

    Raises:
        RunConfigError: If the artifact is missing or no longer validates
            against the current config schema (retrain the model).
        TrackingUnavailableError: If MLflow could not be asked.
    """
    try:
        text = mlflow.artifacts.load_text(f"runs:/{run_id}/{LOGGED_CONFIG}")
    except Exception as exc:  # noqa: BLE001 - classified: absent vs unavailable
        if is_not_found(exc):
            raise RunConfigError(
                f"run {run_id} has no readable {LOGGED_CONFIG}: {exc}"
            ) from exc
        raise unavailable(exc, f"for the config of run {run_id}") from exc
    try:
        return PipelineConfig.model_validate(yaml.safe_load(text) or {})
    except ValidationError as exc:
        raise RunConfigError(
            f"the logged config of run {run_id} does not validate against the "
            f"current config schema — retrain the model: {exc}"
        ) from exc


def load_model_from_registry(
    cfg: PipelineConfig, run_id: str | None = None, model_type: str | None = None
):
    """Load a model from MLflow — the champion alias by default, or a given run.

    With no ``run_id`` (default) the alias ``mlflow.champion_alias`` of
    ``model_type`` (default ``serving.default_model_type``) is used; an alias
    points to exactly one registered version. With ``run_id`` the
    model comes from that run's own artifact via ``runs:/{run_id}/model`` —
    how a non-champion run (a baseline, one arm of EXP-022) is scored.

    The **raw estimator** is returned (``mlflow.sklearn.load_model``; every
    model is logged with the sklearn flavour), not a pyfunc wrapper: the
    pipeline's capability probes (``requires_context``, ``native_horizon``,
    ``DirectEnsemble``) and keyword arguments to ``predict`` (sequence-model
    history) only work on the real object.

    Args:
        cfg: The validated ``PipelineConfig`` (``mlflow`` and ``serving``).
        run_id: Optional MLflow run ID to score directly, bypassing the alias.
        model_type: Optional registered-model name (short model-type key).
            Defaults to ``serving.default_model_type``.

    Returns:
        The loaded estimator.
    """
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    if run_id is not None:
        model_uri = f"runs:/{run_id}/model"
    else:
        alias = cfg.mlflow.champion_alias
        name = model_type or cfg.serving.default_model_type
        model_uri = f"models:/{name}@{alias}"
    logger.info("Loading model from %s", model_uri)
    return mlflow.sklearn.load_model(model_uri)


def get_run_temporal(cfg: PipelineConfig, run_id: str | None) -> tuple[str, int]:
    """Return the ``(strategy, horizon)`` a run was trained with.

    Read from the run's params (``temporal_strategy``, ``horizon``) so a
    champion trained under another strategy is scored the way it was
    trained; falls back to ``cfg.temporal`` when the run or the params are
    unavailable (e.g. runs logged without these params).

    Args:
        cfg: The validated config.
        run_id: The scored run, or ``None``.

    Returns:
        ``(strategy, horizon)``.
    """
    strategy, horizon = cfg.temporal.strategy, cfg.temporal.horizon
    if run_id is None:
        return strategy, horizon
    try:
        params = mlflow.MlflowClient().get_run(run_id).data.params
    except Exception as exc:  # noqa: BLE001 - provenance lookup is best-effort
        logger.warning(
            "Could not read run %s params (%s); using temporal.strategy=%s",
            run_id,
            exc,
            strategy,
        )
        return strategy, horizon
    run_strategy = params.get("temporal.strategy", strategy)
    run_horizon = int(params.get("temporal.horizon", horizon))
    if (run_strategy, run_horizon) != (strategy, horizon):
        logger.info(
            "Run %s was trained with strategy=%s horizon=%d (config says %s/%d); "
            "scoring it as trained",
            run_id,
            run_strategy,
            run_horizon,
            strategy,
            horizon,
        )
    return run_strategy, run_horizon


def get_run_split(
    cfg: PipelineConfig, run_id: str | None, frame: pd.DataFrame
) -> DataConfig:
    """Return the split a run was trained with, as a resolved ``DataConfig``.

    Read from the run's params (``split_mode``, ``train_end_resolved``,
    ``val_end_resolved``, ``test_end_resolved``), so a run is scored on its
    own test window however the config or the data have moved since. Runs
    logged before those params existed fall back to the fixed split of their
    logged ``config/params.yaml``; only when that is unavailable too is the
    current config's split used (resolved against ``frame`` when rolling).

    Args:
        cfg: The validated config.
        run_id: The scored run, or ``None``.
        frame: The superset (resolves a rolling split in the fallback).

    Returns:
        ``cfg.data`` with concrete split boundaries.
    """
    if run_id is not None:
        try:
            params = mlflow.MlflowClient().get_run(run_id).data.params
        except Exception as exc:  # noqa: BLE001 - provenance lookup is best-effort
            logger.warning("Could not read run %s params (%s)", run_id, exc)
        else:
            data = split_from_params(cfg.data, params)
            if data is not None:
                logger.info(
                    "Scoring run %s on its own split (%s): train < %s <= val < %s "
                    "<= test < %s",
                    run_id,
                    data.split.mode,
                    data.train_end,
                    data.val_end,
                    data.test_end or "end of data",
                )
                return data
        data = _split_from_logged_config(cfg.data, run_id)
        if data is not None:
            logger.info(
                "Run %s has no resolved split params; using the fixed split of "
                "its logged config: train < %s <= val < %s <= test < %s",
                run_id,
                data.train_end,
                data.val_end,
                data.test_end or "end of data",
            )
            return data
        logger.warning(
            "Run %s has no resolved split params; using the config's %s split",
            run_id,
            cfg.data.split.mode,
        )
    return resolve_split_for_frame(cfg.data, frame)


def _as_date(value: object) -> date | None:
    """A YAML date value (``date`` or ISO string) as a ``date``."""
    if value is None or isinstance(value, date):
        return value
    return date.fromisoformat(str(value))


def _split_from_logged_config(data: DataConfig, run_id: str) -> DataConfig | None:
    """The fixed split of a run's logged ``config/params.yaml``.

    Args:
        data: ``DataConfig`` from the current config (paths, zone, target).
        run_id: The run.

    Returns:
        ``data`` with the logged ``train_end`` / ``val_end`` / ``test_end``, or
        ``None`` when the file is unavailable, unreadable, or not a fixed split.
    """
    try:
        text = mlflow.artifacts.load_text(f"runs:/{run_id}/{LOGGED_CONFIG}")
        logged = (yaml.safe_load(text) or {}).get("data") or {}
        mode = (logged.get("split") or {}).get("mode", "fixed")
        boundaries = {
            key: _as_date(logged.get(key))
            for key in ("train_end", "val_end", "test_end")
        }
    except Exception as exc:  # noqa: BLE001 - provenance lookup is best-effort
        logger.warning("Could not read the logged config of run %s (%s)", run_id, exc)
        return None
    if (
        mode != "fixed"
        or boundaries["train_end"] is None
        or boundaries["val_end"] is None
    ):
        return None
    split = data.split.model_copy(update={"mode": "fixed"})
    return data.model_copy(update={"split": split, **boundaries})


def get_model_run_id(
    cfg: PipelineConfig,
    model_type: str | None = None,
    alias: str | None = None,
) -> str | None:
    """Resolve the MLflow run ID that produced an aliased model version.

    Looks up the registered version behind the alias (``mlflow.champion_alias``,
    the champion, by default) and returns the run that created it, so
    evaluation results can be attached to the model's own run page. This is
    the *single* alias→run_id resolver; callers that already hold a run id
    (an explicit ``run_id`` override) pass it through directly instead of
    calling here.

    Args:
        cfg: The validated ``PipelineConfig`` (uses the ``mlflow`` and
            ``serving`` sections).
        model_type: Optional model type (short key, doubles as the
            registered-model name). Defaults to ``serving.default_model_type``.
        alias: Optional registry alias, e.g. ``mlflow.challenger_alias``.
            Defaults to ``mlflow.champion_alias``.

    Returns:
        The training run ID, or None when the model or the alias does not
        exist (yet).

    Raises:
        TrackingUnavailableError: When the registry could not be asked.
    """
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    name = model_type or cfg.serving.default_model_type
    alias = alias or cfg.mlflow.champion_alias
    version = alias_version(mlflow.MlflowClient(), name, alias)
    if version is None:
        logger.warning("Model %s has no '%s' alias", name, alias)
        return None
    return str(version.run_id)


def log_evaluation_results(
    cfg: PipelineConfig,
    metrics: dict[str, float],
    artifact_paths: list[str],
    run_id: str | None = None,
) -> None:
    """Log evaluation metrics and artifacts to MLflow.

    Logs to the training run that produced the champion model version, so
    the results are reachable from the model's run page. Falls back to a
    new ``evaluation`` run when the training run cannot be resolved —
    logging outside any active run would silently create an orphan
    anonymous run.

    When ``run_id`` is given the metrics are attached to *that*
    run instead — so scoring a non-champion run via ``make evaluate RUN_ID=``
    lands on the run that was actually scored, never the champion. ``None``
    keeps the default champion-alias resolution.

    Args:
        cfg: The validated ``PipelineConfig`` (uses the ``mlflow`` section).
        metrics: Dict of metric name to value.
        artifact_paths: Paths of files to log as artifacts (may be empty).
        run_id: Optional MLflow run ID to attach the results to; ``None``
            resolves the champion run via the alias.
    """
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    if run_id is None:
        run_id = get_model_run_id(cfg)

    if run_id is not None:
        logger.info("Logging evaluation results to training run %s", run_id)
        with mlflow.start_run(run_id=run_id):
            _log_metrics_and_artifacts(metrics, artifact_paths)
    else:
        logger.warning(
            "Training run not resolved; logging evaluation results to a "
            "new 'evaluation' run"
        )
        with mlflow.start_run(run_name="evaluation"):
            _log_metrics_and_artifacts(metrics, artifact_paths)


def _log_metrics_and_artifacts(
    metrics: dict[str, float], artifact_paths: list[str]
) -> None:
    """Log metrics and artifact files to the active MLflow run."""
    for name, value in metrics.items():
        mlflow.log_metric(name, value)
    for path in artifact_paths:
        mlflow.log_artifact(path)
        logger.debug("Artifact logged: %s", path)


def resolve_run_columns(
    cfg: PipelineConfig, schema: FeatureSchema, run_id: str | None = None
) -> tuple[list[str], FeatureSchema]:
    """Resolve which feature columns the scored model expects.

    The model-instance link is the *subset schema logged
    with the run*, not a copy of the data. Evaluation therefore reads the
    scored run's ``config/features_schema.json`` artifact and uses exactly
    those columns, falling back to the config ``features.select`` when the
    artifact cannot be found.

    With no ``run_id`` (default) the champion run is resolved via the alias;
    when ``run_id`` is given the columns come from *that* run's own
    schema artifact, so a ``RUN_ID=`` evaluation reads the scored run's input
    contract — never the champion's, never the config's.

    Args:
        cfg: The validated ``PipelineConfig`` (uses ``mlflow``/``serving``
            sections and ``features.select``).
        schema: The full superset schema read from disk.
        run_id: Optional MLflow run ID whose schema to read; ``None``
            resolves the champion run via the alias.

    Returns:
        A tuple ``(feature_cols, subset_schema)`` where ``feature_cols`` is
        ordered canonically and ``subset_schema`` is the schema restricted to
        those columns.

    Raises:
        ValueError: If the run's columns are absent from the current superset
            (the superset was rebuilt without a needed feature block, or the
            scored model was trained against a different superset).
    """
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    available = set(schema.feature_names())
    run_schema: FeatureSchema | None = None
    if run_id is None:
        run_id = get_model_run_id(cfg)

    if run_id is not None:
        try:
            run_schema = read_feature_schema(run_id, artifact_root=None)
            if run_schema is not None:
                feature_cols = run_schema.feature_names()
                logger.info(
                    "Feature columns taken from run %s (%d columns)",
                    run_id,
                    len(feature_cols),
                )
            else:
                # Schema was None → missing artifact → fail loudly for real models
                logger.error(
                    "Champion run %s has no feature_schema.json artifact. "
                    "Re-train the model with schema logging enabled "
                    "(baseline runs are excluded).",
                    run_id,
                )
                raise SchemaNotFoundError(
                    f"Run {run_id} is missing its feature schema artifact. "
                    "Re-train with schema logging enabled."
                )
        except SchemaNotFoundError:
            # Re-raise for clarity
            raise
        except SchemaConnectionError:
            # Transient connection error — retry is handled inside
            # read_feature_schema; if it persists, raise (don't fallback)
            logger.error(
                "MLflow connection to read schema for run %s failed after "
                "retries. Aborting evaluation.",
                run_id,
            )
            raise
        except SchemaCorruptionError as exc:
            logger.error("Schema corrupt for run %s: %s", run_id, exc)
            raise
        except Exception:
            # Unexpected error → propagate
            raise

    if run_schema is not None:
        feature_cols = run_schema.feature_names()
        logger.info(
            "Feature columns taken from run %s (%d columns)",
            run_id, len(feature_cols),
        )
    else:
        # No schema → this should not happen for real models
        # (schema is always logged for non-baseline runs)
        feature_cols = resolve_selection(schema, cfg.features.select)
        logger.warning(
            "No feature schema on run %s; falling back to config features.select (%s)",
            run_id,
            selection_summary(cfg.features.select, feature_cols),
        )

    # ``horizon_step`` is an input of ``shared`` models built by stacking at
    # score time (common.columns.HORIZON_STEP_COL) — never a superset column.
    missing = [c for c in feature_cols if c not in available and c != HORIZON_STEP_COL]
    if missing:
        raise ValueError(
            f"The champion model expects {len(missing)} column(s) that are not "
            f"in the current superset: {missing}. Either the superset was "
            "rebuilt without the relevant feature block (re-run `make "
            "featurise` with it enabled) or the champion model was trained "
            "against a different superset (re-train)."
        )

    subset = schema.subset([c for c in feature_cols if c != HORIZON_STEP_COL])
    logger.info(
        "Evaluation selection: %s", selection_summary(cfg.features.select, feature_cols)
    )
    # The run's own column list (training order, incl. ``horizon_step`` for
    # shared runs); the schema covers the superset columns only.
    return list(feature_cols), subset


def read_predictions(run_id: str, split: str) -> pd.DataFrame:
    """Download ``predictions_{split}.parquet`` from an MLflow run (all rows).

    Args:
        run_id: The run that logged the predictions artifact.
        split: ``"val"`` or ``"test"``.

    Returns:
        The predictions frame (``timestamp``, ``y_true``, ``y_pred`` and any
        multi-step columns).

    Raises:
        ValueError: If the artifact is missing (actionable error naming
            ``make evaluate RUN_ID=``) or lacks a required column.
        TrackingUnavailableError: If MLflow could not be asked.
    """
    artifact_name = predictions_artifact(split)
    try:
        local_path = mlflow.artifacts.download_artifacts(
            f"runs:/{run_id}/{artifact_name}"
        )
    except Exception as exc:
        if not is_not_found(exc):
            raise unavailable(exc, f"for {artifact_name} of run {run_id}") from exc
        raise ValueError(
            f"Missing predictions artifact {artifact_name!r} for run {run_id} — "
            f"run `make evaluate RUN_ID={run_id}` first to log "
            f"predictions_{split}.parquet."
        ) from exc

    df = pd.read_parquet(local_path)
    required = {TIMESTAMP_COL, Y_TRUE_COL, Y_PRED_COL}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Predictions artifact {artifact_name!r} for run {run_id} is missing "
            f"columns {sorted(missing)}; expected {sorted(required)}."
        )
    return df


def log_to_run(
    cfg: PipelineConfig,
    run_id: str,
    *,
    metrics: dict[str, float] | None = None,
    tags: dict[str, str] | None = None,
) -> None:
    """Add metrics and tags to an existing run.

    Args:
        cfg: Pipeline config (``mlflow.tracking_uri``).
        run_id: The run to add to.
        metrics: Metric values by name.
        tags: Tag values by name.
    """
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    with mlflow.start_run(run_id=run_id):
        for metric, number in (metrics or {}).items():
            mlflow.log_metric(metric, number)
        for tag, text in (tags or {}).items():
            mlflow.set_tag(tag, text)
