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
``predictions_test.parquet``; the residual analysis runs on the step-1 view.
Sequence models get the preceding rows as encoder history.
"""

import logging
import shutil
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")  # headless backend (no display needed)

from src.common.logsetup import setup_logging  # noqa: E402
from src.common.schema import FeatureSchema  # noqa: E402
from src.common.selection import drop_selected_nan_rows, open_superset  # noqa: E402
from src.common.splits import get_split_masks  # noqa: E402
from src.config import load_config  # noqa: E402
from src.config.models import PipelineConfig  # noqa: E402
from src.evaluation.analysis import run_analysis  # noqa: E402
from src.evaluation.reporting import (  # noqa: E402
    get_model_run_id,
    get_run_temporal,
    load_model_from_registry,
    log_evaluation_results,
    log_predictions,
    log_results_table,
    resolve_evaluate_columns,
)
from src.training.horizon import (  # noqa: E402
    HORIZON_STEP_COL,
    long_predictions,
    score_steps,
    stack_shared,
    unstack_shared,
)
from src.training.loader import (  # noqa: E402
    build_horizon_bundle,
    resolve_naive_period,
)
from src.training.sequence import predict_sequence, requires_context  # noqa: E402

# Stable module name (not `__name__` — under `python -m` it is
# `"__main__"` and would bypass the configured src logger).
MODULE_LOGGER_NAME = "src.evaluation.main"
logger = logging.getLogger(MODULE_LOGGER_NAME)


def _score_multi_step(
    cfg: PipelineConfig,
    model: Any,
    frame: pd.DataFrame,
    clean: pd.DataFrame,
    feature_cols: list[str],
    schema: FeatureSchema,
    strategy: str,
    horizon: int,
    naive_period: int,
) -> tuple[dict[str, float], pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Score a multi-step run on the test split.

    Returns:
        ``(metrics, predictions_long, df_step1, y_pred_step1, y_train)``.
    """
    run_cfg = cfg.model_copy(
        update={
            "temporal": cfg.temporal.model_copy(
                update={"strategy": strategy, "horizon": horizon}
            )
        }
    )
    base_cols = [c for c in feature_cols if c != HORIZON_STEP_COL]
    bundle = build_horizon_bundle(
        frame, clean, base_cols, schema.subset(base_cols), run_cfg
    )
    X_test, Y_test, ts_test = bundle.X[2], bundle.Y[2], bundle.origin_ts[2]
    if strategy == "direct":
        Y_pred = np.asarray(model.predict(X_test), dtype=float)
    elif strategy == "shared":
        X_stacked, _, _ = stack_shared(X_test, Y_test, ts_test)
        Y_pred = unstack_shared(
            model.predict(X_stacked[feature_cols]), len(X_test), horizon
        )
    elif strategy == "native":
        test_mask = bundle.split_masks[2]
        Y_all = predict_sequence(
            model, clean, test_mask, base_cols, cfg.data.target_col, mode="all"
        )
        Y_pred = Y_all[bundle.valid[test_mask]]
    else:
        raise ValueError(f"not a multi-step strategy: {strategy!r}")

    Y_true = Y_test.to_numpy(dtype=float)
    y_train = bundle.Y[0]["y_h1"].to_numpy(dtype=float)
    metrics = score_steps(
        Y_true,
        Y_pred,
        cfg.evaluation.metrics,
        naive_period=naive_period,
        y_train=y_train,
    )
    df_step1 = clean.loc[bundle.split_masks[2] & bundle.valid].reset_index(drop=True)
    return (
        metrics,
        long_predictions(ts_test, Y_true, Y_pred, bundle.step),
        df_step1,
        Y_pred[:, 0],
        y_train,
    )


def main(run_id: str | None = None) -> None:
    """Orchestrate evaluation: metrics, plots, and residual breakdown.

    Args:
        run_id: Optional MLflow run ID to score on the test split instead of
            the champion alias. When given, the model is loaded from
            that run, its columns come from that run's own schema artifact, and
            the metrics attach to that run — so a non-champion run (a baseline,
            or one arm of EXP-022) can be scored via ``make evaluate RUN_ID=``.
            ``None`` (the default) scores the champion alias.
    """
    cfg = load_config()
    # Package-scope logger by explicit name (never `__name__`: under
    # `python -m` it is "__main__" and would bypass the configured handlers).
    setup_logging(cfg.logging, logger_name="src.evaluation")
    reports_dir = Path("reports")

    logger.info("Stage: evaluation")
    logger.info("Opening feature superset")
    df, schema = open_superset(cfg)

    # Resolve the scored run ONCE, then pass it to every consumer
    # so load, column resolution, and metric logging all agree on the same
    # run (no alias re-resolution between them).
    target_run = run_id if run_id is not None else get_model_run_id(cfg)
    logger.info(
        "Resolving feature columns for run %s",
        target_run if target_run is not None else "champion (alias)",
    )
    feature_cols, _ = resolve_evaluate_columns(cfg, schema, run_id=target_run)
    strategy, horizon = get_run_temporal(cfg, target_run)

    # One frame, one NaN policy: rows are dropped only where the resolved
    # selection (or the target) is NaN. ``horizon_step`` (shared) is built at
    # score time, not read from the superset.
    base_cols = [c for c in feature_cols if c != HORIZON_STEP_COL]
    df_clean = drop_selected_nan_rows(df, base_cols, cfg.data.target_col)
    _, _, test_mask = get_split_masks(df_clean, cfg.data)

    logger.info("Loading model from registry")
    model = load_model_from_registry(cfg, run_id=target_run)

    # Resolution-aware seasonal-naive lag, resolved as at train time.
    naive_period_resolved = resolve_naive_period(
        cfg.temporal.resolution, cfg.evaluation.naive_period
    )

    analysis_kwargs: dict[str, Any] = {"naive_period": naive_period_resolved}
    step_metrics: dict[str, float] | None = None
    predictions_long: pd.DataFrame | None = None
    if strategy == "single_step":
        logger.info("Building the test frame")
        df_test = df_clean[test_mask].reset_index(drop=True)
        if requires_context(model):
            analysis_kwargs["y_pred"] = predict_sequence(
                model, df_clean, test_mask, base_cols, cfg.data.target_col
            )
    else:
        logger.info("Scoring %s run (H=%d) on the test split", strategy, horizon)
        step_metrics, predictions_long, df_test, y_pred_step1, y_train = (
            _score_multi_step(
                cfg, model, df, df_clean, feature_cols, schema, strategy,
                horizon, naive_period_resolved,
            )
        )
        analysis_kwargs.update(y_pred=y_pred_step1, y_train=y_train)

    # One call owns metrics + every residual artifact for the split
    # (split-prefixed). Multi-step runs analyse their step-1 view.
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
    predictions = predictions_long if predictions_long is not None else (
        result.predictions
    )
    log_results_table(metrics)

    # Log metrics and artifacts to MLflow, attached to the scored run (the
    # champion alias's run by default, or the explicit RUN_ID). Logging
    # outside an active run would silently create an orphan anonymous run.
    try:
        artifact_paths = list(result.artifact_paths)
        # Attach the test-split predictions as a parquet artifact.
        pred_path = log_predictions(
            predictions, artifact_name="predictions_test.parquet"
        )
        artifact_paths.append(pred_path)
        log_evaluation_results(cfg, metrics, artifact_paths, run_id=target_run)
        shutil.rmtree(Path(pred_path).parent, ignore_errors=True)
    except Exception as e:
        logger.warning("Could not log results to MLflow: %s", e)

    logger.info("Evaluation complete")


if __name__ == "__main__":
    main()
