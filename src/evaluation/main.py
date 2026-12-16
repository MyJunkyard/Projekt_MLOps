"""evaluation/main.py — Evaluation orchestration.

Orchestrates: open the superset → resolve the scored run + feature
columns → build the test frame → score it the way the run was trained
(``single_step`` or the multi-step ``direct`` / ``shared`` / ``native``
strategies) → run the shared residual analysis (metrics + plots +
breakdown) → log to MLflow. The only place in the evaluation package
that knows the run order.

Multi-step runs are scored per step on the valid test origins (same
``HorizonBundle`` as training, so the no-leakage rule is identical), log
``{metric}_h{h}`` / ``{metric}_h_mean`` and a long-format
``predictions_test.parquet``; the residual analysis runs on the origins' own
periods (the lead-0 view: the 24 delivery hours at hourly resolution).
"""

import logging
import shutil
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")  # headless backend (no display needed)

from src.common.columns import (  # noqa: E402
    DELIVERY_DATE_COL,
    HORIZON_STEP_COL,
    SLOT_COL,
    TIMESTAMP_COL,
    Y_PRED_COL,
    Y_TRUE_COL,
)
from src.common.logsetup import setup_logging  # noqa: E402
from src.common.schema import FeatureSchema  # noqa: E402
from src.common.selection import drop_selected_nan_rows, open_superset  # noqa: E402
from src.common.splits import get_split_masks  # noqa: E402
from src.config import load_config  # noqa: E402
from src.config.models import PipelineConfig  # noqa: E402
from src.evaluation.analysis import run_analysis  # noqa: E402
from src.evaluation.diagnose import diagnose_split  # noqa: E402
from src.evaluation.reporting import (  # noqa: E402
    get_model_run_id,
    get_run_split,
    get_run_temporal,
    load_model_from_registry,
    log_evaluation_results,
    log_predictions,
    log_results_table,
    resolve_evaluate_columns,
)
from src.training.baselines import target_lookup  # noqa: E402
from src.training.horizon import long_predictions, predict_origins, score_steps
from src.training.loader import (  # noqa: E402
    build_horizon_bundle,
    lead0_view,
    resolve_naive_period,
    row_naive_lag,
)
from src.training.sequence import build_sequence_samples  # noqa: E402

# Stable module name (not `__name__` — under `python -m` it is
# `"__main__"` and would bypass the configured src logger).
MODULE_LOGGER_NAME = "src.evaluation.main"
logger = logging.getLogger(MODULE_LOGGER_NAME)


def _score_multi_step(
    cfg: PipelineConfig,
    model: Any,
    frame: pd.DataFrame,
    feature_cols: list[str],
    schema: FeatureSchema,
    strategy: str,
    horizon: int,
    naive_period: int,
) -> tuple[dict[str, float], pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Score a multi-step run on the test split.

    Returns:
        ``(metrics, predictions_long, df_lead0, y_pred_lead0)``.

    Raises:
        ValueError: If ``strategy`` is not a multi-step strategy.
    """
    run_cfg = cfg.model_copy(
        update={
            "temporal": cfg.temporal.model_copy(
                update={"strategy": strategy, "horizon": horizon}
            )
        }
    )
    base_cols = [c for c in feature_cols if c != HORIZON_STEP_COL]
    bundle = build_horizon_bundle(frame, base_cols, schema.subset(base_cols), run_cfg)
    test = bundle.parts[2]
    if strategy in ("direct", "shared"):
        Y_pred = predict_origins(model, strategy, test.X_steps, feature_cols)
    elif strategy == "native":
        samples = build_sequence_samples(
            bundle, 2, int(model.encoder_length), cfg.data.target_col
        )
        Y_pred = np.asarray(model.predict(samples), dtype=float)
    else:
        raise ValueError(f"not a multi-step strategy: {strategy!r}")

    metrics = score_steps(
        test.Y.to_numpy(dtype=float),
        Y_pred,
        cfg.evaluation.metrics,
        naive_period=naive_period,
        y_train=bundle.parts[0].Y["y_h1"].to_numpy(dtype=float),
    )
    df_lead0, y_pred_lead0 = lead0_view(bundle, 2, Y_pred)
    return (
        metrics,
        long_predictions(test, bundle.layout, Y_pred),
        df_lead0,
        y_pred_lead0,
    )


def score_run_predictions(
    cfg: PipelineConfig,
    frame: pd.DataFrame,
    schema: FeatureSchema,
    run_id: str,
) -> pd.DataFrame:
    """Test-split predictions of a run, scored the way it was trained.

    The same path as :func:`main` (the run's own columns, strategy and
    model), without plots or MLflow logging. The split comes from
    ``cfg.data``, so a caller can score a run on another run's test window
    (``promote`` scores the champion on the challenger's window).

    Args:
        cfg: Config whose ``data`` carries concrete split boundaries.
        frame: The superset.
        schema: The superset schema.
        run_id: The MLflow run whose model is scored.

    Returns:
        The predictions frame, as evaluate logs it: long format
        (``origin_timestamp``, ``horizon_step``, ...) for multi-step runs,
        ``timestamp``, ``y_true``, ``y_pred``, ``delivery_date``, ``slot``
        for single-step runs.
    """
    feature_cols, _ = resolve_evaluate_columns(cfg, schema, run_id=run_id)
    strategy, horizon = get_run_temporal(cfg, run_id)
    model = load_model_from_registry(cfg, run_id=run_id)
    if strategy != "single_step":
        naive_period = resolve_naive_period(
            cfg.temporal.resolution, cfg.evaluation.naive_period
        )
        _, predictions, _, _ = _score_multi_step(
            cfg, model, frame, feature_cols, schema, strategy, horizon, naive_period
        )
        return predictions

    target_col = cfg.data.target_col
    clean = drop_selected_nan_rows(frame, feature_cols, target_col)
    _, _, test_mask = get_split_masks(clean, cfg.data)
    test = clean[test_mask].reset_index(drop=True)
    return pd.DataFrame(
        {
            TIMESTAMP_COL: test[TIMESTAMP_COL].to_numpy(),
            Y_TRUE_COL: test[target_col].to_numpy(dtype=float),
            Y_PRED_COL: np.asarray(model.predict(test[feature_cols]), dtype=float),
            DELIVERY_DATE_COL: test[DELIVERY_DATE_COL].to_numpy(),
            SLOT_COL: test[SLOT_COL].to_numpy(),
        }
    )


def _challenger_run_id(cfg: PipelineConfig) -> str:
    """The run behind the challenger alias of the config's model type.

    Raises:
        ValueError: If the alias cannot be resolved (none yet, or the registry
            is unreachable).
    """
    alias = cfg.mlflow.challenger_alias
    model_type = cfg.model.model_type
    run_id = get_model_run_id(cfg, model_type, alias=alias)
    if run_id is None:
        logger.error("no '%s' alias resolved on model %s", alias, model_type)
        raise ValueError(
            f"Model {model_type!r} has no resolvable {alias!r} alias — train a "
            "model first (`make train`) and check that MLflow is reachable."
        )
    logger.info("Scoring the %s of %s: run %s", alias, model_type, run_id)
    return run_id


def main(run_id: str | None = None, challenger: bool = False) -> None:
    """Orchestrate evaluation: metrics, plots, and residual breakdown.

    Args:
        run_id: Optional MLflow run ID to score on the test split instead of
            the champion alias. When given, the model is loaded from
            that run, its columns come from that run's own schema artifact, and
            the metrics attach to that run — so a non-champion run (a baseline,
            or one arm of EXP-022) can be scored via ``make evaluate RUN_ID=``.
            ``None`` (the default) scores the champion alias of the
            config's own model type (``model.model_type``).
        challenger: Score the challenger alias (``mlflow.challenger_alias``)
            of the config's own model type instead of the champion, i.e. the
            model the last ``train`` registered. Ignored when ``run_id`` is
            given.

    Raises:
        ValueError: If ``challenger`` is set and the alias cannot be resolved.
    """
    cfg = load_config()
    # The whole ``src`` logger tree: every package this stage calls logs
    # with the same handlers and level.
    setup_logging(cfg.logging)
    reports_dir = Path("reports")

    logger.info("Stage: evaluation")
    if run_id is None and challenger:
        run_id = _challenger_run_id(cfg)

    logger.info("Opening feature superset")
    df, schema = open_superset(cfg)

    # Resolve the scored run ONCE, then pass it to every consumer
    # so load, column resolution, and metric logging all agree on the same
    # run (no alias re-resolution between them).
    target_run = (
        run_id if run_id is not None else get_model_run_id(cfg, cfg.model.model_type)
    )
    if target_run is None:
        alias = cfg.mlflow.champion_alias
        logger.error("no '%s' alias on model %s", alias, cfg.model.model_type)
        raise ValueError(
            f"Model {cfg.model.model_type!r} has no {alias!r} alias — train "
            "(and promote) a model first, or pass --run-id."
        )
    logger.info("Resolving feature columns for run %s", target_run)
    feature_cols, _ = resolve_evaluate_columns(cfg, schema, run_id=target_run)
    strategy, horizon = get_run_temporal(cfg, target_run)
    # The run's own split (logged at train time), not a re-resolved one: a
    # rolling run keeps its test window when newer data arrives.
    cfg = cfg.model_copy(update={"data": get_run_split(cfg, target_run, df)})

    # One frame, one NaN policy: rows are dropped only where the resolved
    # selection (or the target) is NaN. ``horizon_step`` (shared) is built at
    # score time, not read from the superset.
    base_cols = [c for c in feature_cols if c != HORIZON_STEP_COL]
    df_clean = drop_selected_nan_rows(df, base_cols, cfg.data.target_col)
    _, _, test_mask = get_split_masks(df_clean, cfg.data)

    logger.info("Loading model from registry")
    model = load_model_from_registry(cfg, run_id=target_run)

    # Seasonal-naive season in origin periods, resolved as at train time; the
    # analysis series are superset rows (24 per day at hourly).
    naive_period_resolved = resolve_naive_period(
        cfg.temporal.resolution, cfg.evaluation.naive_period
    )

    analysis_kwargs: dict[str, Any] = {
        "naive_period": row_naive_lag(cfg.temporal.resolution, naive_period_resolved)
    }
    step_metrics: dict[str, float] | None = None
    predictions_long: pd.DataFrame | None = None
    if strategy == "single_step":
        logger.info("Building the test frame")
        df_test = df_clean[test_mask].reset_index(drop=True)
    else:
        logger.info("Scoring %s run (H=%d) on the test split", strategy, horizon)
        step_metrics, predictions_long, df_test, y_pred_lead0 = _score_multi_step(
            cfg, model, df, feature_cols, schema, strategy, horizon,
            naive_period_resolved,
        )
        analysis_kwargs["y_pred"] = y_pred_lead0

    # One call owns metrics + every residual artifact for the split
    # (split-prefixed). Multi-step runs analyse their lead-0 view.
    logger.info("Running test-split residual analysis")
    result = run_analysis(
        cfg,
        model,
        df_test,
        "test",
        base_cols,
        output_dir=reports_dir,
        **analysis_kwargs,
    )
    metrics = step_metrics if step_metrics is not None else result.metrics
    if predictions_long is not None:
        predictions = predictions_long
    else:
        # Period keys next to timestamp/truth/forecast (as in the val artifact).
        predictions = result.predictions.assign(
            **{
                DELIVERY_DATE_COL: df_test[DELIVERY_DATE_COL].to_numpy(),
                SLOT_COL: df_test[SLOT_COL].to_numpy(),
            }
        )
    log_results_table(metrics)

    # Diagnostics beyond the metric set (own-day periods vs naive baselines).
    diagnostics = diagnose_split(
        cfg,
        predictions,
        target_lookup(df, cfg.data.target_col),
        "test",
        output_dir=reports_dir,
    )

    # Log metrics and artifacts to MLflow, attached to the scored run (the
    # champion alias's run by default, or the explicit RUN_ID). Logging is
    # what evaluate is for: a failure fails the command, so a scheduler
    # retries it instead of reporting a success with nothing logged.
    artifact_paths = list(result.artifact_paths)
    logged_metrics = dict(metrics)
    if diagnostics is not None:
        artifact_paths.extend(diagnostics.artifact_paths)
        logged_metrics.update(diagnostics.metrics)
    # Attach the test-split predictions as a parquet artifact.
    pred_path = log_predictions(predictions, artifact_name="predictions_test.parquet")
    try:
        log_evaluation_results(
            cfg, logged_metrics, [*artifact_paths, pred_path], run_id=target_run
        )
    finally:
        shutil.rmtree(Path(pred_path).parent, ignore_errors=True)

    logger.info("Evaluation complete")


if __name__ == "__main__":
    main()
