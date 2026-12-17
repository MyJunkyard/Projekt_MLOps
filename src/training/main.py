"""training/main.py — Training orchestration.

Orchestrates: load features → fit the configured model (strategy-specific)
→ score on val → log to MLflow (primary run: challenger alias, champion
when ``mlflow.promote_to_production``) → val-split residual
analysis (gated on ``evaluation.run_analysis_after_train``) → baselines
(registered, never promoted) → drift report on the primary run (gated on
``monitoring.run_after_train``) → summary. The only place in the training
package that knows the run order.

One runner per ``temporal.strategy``:

- ``single_step`` — one model over every superset row: each target period
  forecast from its own origin (at hourly resolution a pooled model over the
  24 delivery hours of each day).
- ``direct``      — one model per step, wrapped in a ``DirectEnsemble``.
- ``shared``      — one model on the stacked ``(origin, step)`` dataset with
  a ``horizon_step`` feature.
- ``native``      — a natively multi-horizon sequence model decodes all H
  steps itself.

Multi-step runs log ``{metric}_h{h}`` and ``{metric}_h_mean`` and a
long-format ``predictions_val.parquet`` (see ``modeling.horizon``).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.common.columns import (
    DELIVERY_DATE_COL,
    HORIZON_STEP_COL,
    SLOT_COL,
    TIMESTAMP_COL,
    Y_PRED_COL,
    Y_TRUE_COL,
)
from src.common.logsetup import setup_logging
from src.common.metrics import compute_metrics
from src.common.schema import FeatureSchema
from src.common.selection import resolve_superset_split
from src.common.splits import get_split_masks
from src.config import load_config
from src.config.models import PipelineConfig
from src.evaluation.analysis import run_analysis
from src.evaluation.diagnose import diagnose_split
from src.modeling.baselines import (
    PersistenceModel,
    SeasonalNaiveModel,
    score_baseline,
    target_lookup,
)
from src.modeling.bundle import (
    HorizonBundle,
    lead0_view,
    resolve_naive_period,
    row_naive_lag,
    target_publication_lag,
)
from src.modeling.horizon import (
    long_predictions,
    score_steps,
    stack_shared,
    unstack_shared,
    with_horizon_step,
)
from src.modeling.sequence import (
    build_sequence_samples,
    is_native_horizon,
    requires_context,
)
from src.monitoring.main import monitor
from src.tracking.client import MlflowTracker, Tracker
from src.tracking.runs import log_evaluation_results
from src.tracking.training_runs import RunRecord, log_training_run
from src.training.ensemble import DirectEnsemble
from src.training.fitting import FitResult, SequenceInputs, fit_model
from src.training.loader import load_model, load_superset_features
from src.training.target_transform import (
    PriceScaler,
    SequenceTargetTransformedModel,
    TargetTransformedModel,
    build_price_scaler,
)

# Stable module logger name (not __name__ — `python -m` sets __name__ to
# "__main__", which would bypass the configured src handlers).
MODULE_LOGGER_NAME = "src.training.main"
logger = logging.getLogger(MODULE_LOGGER_NAME)


@dataclass
class BaselineInputs:
    """What the baselines forecast and score on (the primary model's val rows).

    Attributes:
        target_dates: ``(n, H)`` delivery dates of the scored target periods.
        slots: Their slots (broadcastable to ``(n, H)``).
        lead: Their leads in origin periods (broadcastable to ``(n, H)``).
        history: The period target by ``(delivery_date, slot)``.
        target_lag: Publication delay of the period target (``None``: prices).
        Y_val: ``(n, H)`` val targets (``H = 1`` for single_step).
        y_train: Training target (``mase`` denominator).
        metric_naive_period: Seasonal-naive lag of the scored series.
        row_counts: Rows per split, logged as ``n_rows_*``.
        predictions: Builds the predictions artifact from ``(n, H)`` forecasts.
    """

    target_dates: np.ndarray
    slots: np.ndarray
    lead: np.ndarray
    history: pd.Series
    target_lag: int | None
    Y_val: np.ndarray
    y_train: np.ndarray
    metric_naive_period: int
    row_counts: dict[str, int]
    predictions: Callable[[np.ndarray], pd.DataFrame]


@dataclass
class TrainOutcome:
    """Result of one strategy runner.

    Attributes:
        run_id: MLflow run id of the primary model.
        metrics: The primary model's validation metrics.
        summary_metric: Metric key used in the final comparison log.
        baseline: Inputs for the baselines.
        val_predictions: The primary model's val predictions frame (period
            keys, ``y_true``, ``y_pred``; ``lead`` for multi-step runs), the
            input of the val diagnostics.
    """

    run_id: str
    metrics: dict[str, float]
    summary_metric: str
    baseline: BaselineInputs
    val_predictions: pd.DataFrame | None = None


def _run_name(cfg: PipelineConfig) -> str:
    """``{model_type}-{strategy}`` plus ``-h{H}`` for multi-step strategies."""
    strategy = cfg.temporal.strategy
    name = f"{cfg.model.model_type}-{strategy}"
    if strategy != "single_step":
        name += f"-h{cfg.temporal.horizon}"
    return name


def _model_tags(model: Any, output_horizon: int | None = None) -> dict[str, str]:
    """Model-version tags serving uses to refuse what it cannot serve yet."""
    tags: dict[str, str] = {}
    if requires_context(model):
        tags["requires_context"] = "true"
    if output_horizon is not None and output_horizon > 1:
        tags["output_horizon"] = str(output_horizon)
    return tags


def _attach_val_analysis(
    cfg: PipelineConfig,
    model: Any,
    df_val: pd.DataFrame,
    feature_names: list[str],
    primary_run_id: str,
    **analysis_kwargs: Any,
) -> None:
    """Run the val-split residual analysis and attach it to the primary run.

    The artifacts attach to the run carrying the champion alias, so train
    (val) and evaluate (test) emit the same artifact family under
    split-prefixed names. Empty metrics = artifacts only. A failed attach is
    a WARNING, never a failed training run.
    """
    if not cfg.evaluation.run_analysis_after_train:
        return
    result = run_analysis(cfg, model, df_val, "val", feature_names, **analysis_kwargs)
    try:
        log_evaluation_results(
            cfg, {}, list(result.artifact_paths), run_id=primary_run_id
        )
    except Exception as exc:  # noqa: BLE001 - a train-time hook never fails training
        logger.warning("Could not attach val-split analysis artifacts: %s", exc)
        return
    logger.info("Val-split residual analysis attached to run %s", primary_run_id)


def fit_inputs(
    scaler: PriceScaler | None,
    X_train: pd.DataFrame,
    y_train: Any,
    X_val: pd.DataFrame,
    y_val: Any,
) -> tuple[pd.DataFrame, Any, pd.DataFrame, Any]:
    """Train/val inputs as the model is fitted on them (normalised if configured)."""
    if scaler is None:
        return X_train, y_train, X_val, y_val
    return (
        scaler.transform_features(X_train),
        scaler.transform_target(y_train, X_train),
        scaler.transform_features(X_val),
        scaler.transform_target(y_val, X_val),
    )


def wrap_transformed(model: Any, scaler: PriceScaler | None) -> Any:
    """The model that predicts raw prices (wrapped when a scaler is used)."""
    return model if scaler is None else TargetTransformedModel(model, scaler)


def _attach_val_diagnostics(cfg: PipelineConfig, outcome: TrainOutcome) -> None:
    """Val-split diagnostics (``diag_val_*``) on the primary run.

    Gated like the val residual analysis (``run_analysis_after_train``); a
    failure is a WARNING, never a failed training run.
    """
    if not cfg.evaluation.run_analysis_after_train or outcome.val_predictions is None:
        return
    diagnostics = diagnose_split(
        cfg, outcome.val_predictions, outcome.baseline.history, "val"
    )
    if diagnostics is None:
        return
    try:
        log_evaluation_results(
            cfg,
            diagnostics.metrics,
            diagnostics.artifact_paths,
            run_id=outcome.run_id,
        )
    except Exception as exc:  # noqa: BLE001 - a train-time hook never fails training
        logger.warning("Could not attach val diagnostics: %s", exc)


def _monitor_after_train(cfg: PipelineConfig, run_id: str) -> None:
    """Log a drift report on the run just trained (``monitoring.run_after_train``).

    The report compares the run's training rows with the newest superset
    days. Logging only: a monitoring error or a drift failure is a WARNING,
    never a failed training run.
    """
    if not cfg.monitoring.run_after_train:
        return
    try:
        result = monitor(cfg, run_id=run_id, log_to_run=True)
    except Exception as exc:  # noqa: BLE001 - a train-time hook never fails training
        logger.warning("Could not attach the drift report to run %s: %s", run_id, exc)
        return
    if result.failed:
        logger.warning(
            "Input drift: %s is %.0f%% out of range (monitoring.oor_share_fail %.0f%%)",
            result.oor_family,
            100 * result.oor_share_max,
            100 * cfg.monitoring.oor_share_fail,
        )


def _require_finite(predictions: np.ndarray, model_type: str, what: str) -> None:
    """Refuse NaN or infinite predictions (every strategy).

    Raises:
        ValueError: Naming how many ``what`` are not finite.
    """
    bad = int((~np.isfinite(predictions)).sum())
    if bad:
        raise ValueError(
            f"{model_type} produced non-finite predictions for {bad} {what}"
        )


def _require_bundle(loaded: Any, strategy: str) -> HorizonBundle:
    """The multi-step runners need a :class:`HorizonBundle`."""
    if not isinstance(loaded, HorizonBundle):
        raise TypeError(
            f"strategy {strategy!r} needs a HorizonBundle from "
            "load_superset_features, got a single-step tuple"
        )
    return loaded


def _refuse_sequence_model(model: Any, cfg: PipelineConfig) -> None:
    """Tabular strategies fit independent rows — sequence models must use native."""
    if requires_context(model):
        raise ValueError(
            f"{cfg.model.model_type} is a sequence model; temporal.strategy "
            f"{cfg.temporal.strategy!r} fits independent tabular rows. Use "
            "'native' (natively multi-horizon models, e.g. the TFT)."
        )


# ---------------------------------------------------------------------------
# Strategy runners
# ---------------------------------------------------------------------------


def _run_single_step(
    cfg: PipelineConfig, loaded: Any, naive_period: int, tracker: Tracker
) -> TrainOutcome:
    """Fit one model over every target period and score it on the val split."""
    if isinstance(loaded, HorizonBundle):
        raise TypeError("single_step expects the 5-tuple from load_superset_features")
    X_splits, y_splits, feature_names, subset_schema, clean_frame = loaded
    X_train, y_train = X_splits[0], y_splits[0]
    X_val, y_val = X_splits[1], y_splits[1]
    # Per-split row counts *after* the warm-up/NaN policy — the
    # number the model actually saw, the only one worth comparing.
    row_counts = {
        name: int(len(split))
        for name, split in zip(("train", "val", "test"), X_splits, strict=True)
    }
    _, val_mask, _ = get_split_masks(clean_frame, cfg.data)
    row_lag = row_naive_lag(cfg.temporal.resolution, naive_period)

    logger.info("Loading model: %s", cfg.model.type)
    model, fit_options = load_model(cfg.model)
    _refuse_sequence_model(model, cfg)
    scaler = build_price_scaler(cfg, feature_names, subset_schema)
    logger.info("Training %s (single_step)", cfg.model.model_type)
    fit: FitResult = fit_model(
        model,
        *fit_inputs(scaler, X_train, y_train, X_val, y_val),
        fit_options,
        feature_names=feature_names,
    )
    model = wrap_transformed(model, scaler)
    logger.info("Training complete")

    logger.info("Evaluating on validation set")
    y_pred = np.asarray(model.predict(X_val), dtype=float)
    _require_finite(y_pred, str(cfg.model.model_type), "val rows")
    metrics = compute_metrics(
        y_val,
        y_pred,
        cfg.evaluation.metrics,
        naive_period=row_lag,
        y_train=np.asarray(y_train, dtype=float),
    )
    for name, value in metrics.items():
        logger.info("Validation %s: %.4f", name, value)

    # Val-split predictions frame: positional (np.asarray) to avoid index
    # alignment between the clean frame and y_val.
    df_val = clean_frame[val_mask].reset_index(drop=True)
    predictions_val = _single_step_predictions(
        df_val, np.asarray(y_val, dtype=float), y_pred
    )

    logger.info("Logging %s to MLflow", cfg.model.model_type)
    primary_run_id = log_training_run(
        tracker,
        cfg,
        RunRecord(
            model=model,
            metrics=metrics,
            registered_model_name=str(cfg.model.model_type),
            run_name=_run_name(cfg),
            candidate=True,
            feature_names=feature_names,
            feature_schema=subset_schema,
            row_counts=row_counts,
            best_iteration=fit.best_iteration,
            best_score=fit.best_score,
            naive_period_resolved=naive_period,
            predictions=predictions_val,
            learning_curve=fit.learning_curve,
            training_history=fit.training_history,
            model_tags=_model_tags(model),
        ),
    )

    _attach_val_analysis(
        cfg, model, df_val, feature_names, primary_run_id, naive_period=row_lag
    )

    return TrainOutcome(
        run_id=primary_run_id,
        metrics=metrics,
        summary_metric=cfg.evaluation.primary_metric,
        val_predictions=predictions_val,
        # Each row is its own origin: lead 0, its own date and slot.
        baseline=BaselineInputs(
            target_dates=df_val[DELIVERY_DATE_COL].to_numpy()[:, None],
            slots=df_val[SLOT_COL].to_numpy()[:, None],
            lead=np.zeros((len(df_val), 1), dtype=np.int64),
            history=target_lookup(clean_frame, cfg.data.target_col),
            target_lag=target_publication_lag(cfg),
            Y_val=np.asarray(y_val, dtype=float)[:, None],
            y_train=np.asarray(y_train, dtype=float),
            metric_naive_period=row_lag,
            row_counts=row_counts,
            predictions=lambda Y_pred: _single_step_predictions(
                df_val, np.asarray(y_val, dtype=float), Y_pred[:, 0]
            ),
        ),
    )


def _single_step_predictions(
    df: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray
) -> pd.DataFrame:
    """Single-step predictions artifact: target period keys, truth, forecast."""
    return pd.DataFrame(
        {
            TIMESTAMP_COL: np.asarray(df[TIMESTAMP_COL]),
            DELIVERY_DATE_COL: np.asarray(df[DELIVERY_DATE_COL]),
            SLOT_COL: np.asarray(df[SLOT_COL]),
            Y_TRUE_COL: np.asarray(y_true, dtype=float),
            Y_PRED_COL: np.asarray(y_pred, dtype=float),
        }
    )


def _finish_multi_step(
    cfg: PipelineConfig,
    tracker: Tracker,
    bundle: HorizonBundle,
    model: Any,
    Y_pred_val: np.ndarray,
    naive_period: int,
    *,
    feature_names: list[str],
    schema: FeatureSchema,
    fit: FitResult,
    learning_curve: dict | None = None,
    multi_output: bool = True,
) -> TrainOutcome:
    """Score, log and analyse a multi-step model (shared by the 3 runners).

    ``multi_output`` tags the version with ``output_horizon`` (it emits H
    values per input row: direct, native). A shared model emits one value
    per row (the step is an input feature) and stays servable.
    """
    val = bundle.parts[1]
    Y_val = val.Y.to_numpy(dtype=float)
    y_train = bundle.parts[0].Y["y_h1"].to_numpy(dtype=float)
    Y_pred_val = np.asarray(Y_pred_val, dtype=float)
    _require_finite(
        Y_pred_val, str(cfg.model.model_type), "val (origin, step) cells"
    )
    metrics = score_steps(
        Y_val,
        Y_pred_val,
        cfg.evaluation.metrics,
        naive_period=naive_period,
        y_train=y_train,
    )
    primary = cfg.evaluation.primary_metric
    for h in range(1, bundle.horizon + 1):
        logger.debug("Validation %s_h%d: %.4f", primary, h, metrics[f"{primary}_h{h}"])
    logger.info(
        "Validation %s_h_mean over %d steps: %.4f",
        primary,
        bundle.horizon,
        metrics[f"{primary}_h_mean"],
    )

    predictions_val = long_predictions(val, bundle.layout, Y_pred_val)
    primary_run_id = log_training_run(
        tracker,
        cfg,
        RunRecord(
            model=model,
            metrics=metrics,
            registered_model_name=str(cfg.model.model_type),
            run_name=_run_name(cfg),
            candidate=True,
            feature_names=feature_names,
            feature_schema=schema,
            row_counts=bundle.row_counts,
            best_iteration=fit.best_iteration,
            best_score=fit.best_score,
            naive_period_resolved=naive_period,
            predictions=predictions_val,
            learning_curve=learning_curve
            if learning_curve is not None
            else fit.learning_curve,
            training_history=fit.training_history,
            model_tags=_model_tags(
                model, output_horizon=bundle.horizon if multi_output else None
            ),
        ),
    )

    # The origins' own periods: superset rows the analysis can break down.
    df_val, y_pred_rows = lead0_view(bundle, 1, Y_pred_val)
    _attach_val_analysis(
        cfg,
        model,
        df_val,
        bundle.feature_cols,
        primary_run_id,
        naive_period=row_naive_lag(cfg.temporal.resolution, naive_period),
        y_pred=y_pred_rows,
    )
    layout = bundle.layout
    return TrainOutcome(
        run_id=primary_run_id,
        metrics=metrics,
        summary_metric=f"{primary}_h_mean",
        val_predictions=predictions_val,
        baseline=BaselineInputs(
            target_dates=val.target_dates,
            slots=layout.slot,
            lead=layout.lead,
            history=bundle.history,
            target_lag=bundle.target_lag,
            Y_val=Y_val,
            y_train=y_train,
            metric_naive_period=naive_period,
            row_counts=bundle.row_counts,
            predictions=lambda Y_pred: long_predictions(val, layout, Y_pred),
        ),
    )


def _run_direct(
    cfg: PipelineConfig, loaded: Any, naive_period: int, tracker: Tracker
) -> TrainOutcome:
    """One model per step h (fit on ``y_h``), wrapped in a DirectEnsemble.

    With ``model.target_transform`` every step model is fitted on the
    normalised step target and wrapped to predict raw prices.
    """
    bundle = _require_bundle(loaded, "direct")
    scaler = build_price_scaler(cfg, bundle.feature_cols, bundle.subset_schema)
    members: list[Any] = []
    fits: list[FitResult] = []
    for h in range(1, bundle.horizon + 1):
        model, fit_options = load_model(cfg.model)
        _refuse_sequence_model(model, cfg)
        logger.info(
            "Training %s for step h=%d/%d", cfg.model.model_type, h, bundle.horizon
        )
        train, val = bundle.parts[0], bundle.parts[1]
        fits.append(
            fit_model(
                model,
                *fit_inputs(
                    scaler,
                    train.X_steps[h - 1],
                    train.Y[f"y_h{h}"],
                    val.X_steps[h - 1],
                    val.Y[f"y_h{h}"],
                ),
                fit_options,
                feature_names=bundle.feature_cols,
            )
        )
        # Each step model predicts raw prices; the step features carry the
        # origin's target.scale statistics, so one scaler serves every step.
        members.append(wrap_transformed(model, scaler))
    ensemble = DirectEnsemble(members, [f.best_iteration for f in fits])
    curves = {
        f"val_h{h}": f.learning_curve["val_0"]
        for h, f in enumerate(fits, start=1)
        if f.learning_curve is not None
    }
    return _finish_multi_step(
        cfg,
        tracker,
        bundle,
        ensemble,
        ensemble.predict_steps(bundle.parts[1].X_steps),
        naive_period,
        feature_names=bundle.feature_cols,
        schema=bundle.subset_schema,
        fit=FitResult(model=ensemble, best_iteration=fits[0].best_iteration,
                      best_score=fits[0].best_score),
        learning_curve=curves or None,
    )


def _run_shared(
    cfg: PipelineConfig, loaded: Any, naive_period: int, tracker: Tracker
) -> TrainOutcome:
    """One model on the stacked ``(origin, step)`` dataset (``horizon_step``)."""
    bundle = _require_bundle(loaded, "shared")
    train, val = bundle.parts[0], bundle.parts[1]
    X_tr, y_tr = stack_shared(train.X_steps, train.Y)
    X_va, y_va = stack_shared(val.X_steps, val.Y)
    feature_names = [*bundle.feature_cols, HORIZON_STEP_COL]

    model, fit_options = load_model(cfg.model)
    _refuse_sequence_model(model, cfg)
    scaler = build_price_scaler(cfg, feature_names, bundle.subset_schema)
    logger.info(
        "Training %s on the stacked dataset (%d rows, H=%d)",
        cfg.model.model_type,
        len(X_tr),
        bundle.horizon,
    )
    fit = fit_model(
        model,
        *fit_inputs(scaler, X_tr, y_tr, X_va, y_va),
        fit_options,
        feature_names=feature_names,
    )
    model = wrap_transformed(model, scaler)
    Y_pred = unstack_shared(model.predict(X_va), len(val), bundle.horizon)
    return _finish_multi_step(
        cfg,
        tracker,
        bundle,
        model,
        Y_pred,
        naive_period,
        feature_names=feature_names,
        schema=with_horizon_step(bundle.subset_schema),
        fit=fit,
        multi_output=False,
    )


def _run_native(
    cfg: PipelineConfig, loaded: Any, naive_period: int, tracker: Tracker
) -> TrainOutcome:
    """A natively multi-horizon sequence model decodes all H steps itself.

    Every origin becomes one sample: the superset rows before it (encoder)
    and its H steps as known at the origin (decoder) — ``modeling.sequence``.

    Raises:
        ValueError: If the configured model is not natively multi-horizon.
    """
    bundle = _require_bundle(loaded, "native")
    model, fit_options = load_model(cfg.model)
    if not is_native_horizon(model):
        raise ValueError(
            f"temporal.strategy 'native' needs a natively multi-horizon model "
            f"(e.g. src.training.wrappers.tft.TFTRegressor); {cfg.model.type} "
            "is not — use 'direct' or 'shared' for tabular models."
        )
    scaler = build_price_scaler(cfg, bundle.feature_cols, bundle.subset_schema)
    if scaler is not None:
        model = SequenceTargetTransformedModel(model, scaler)
    target = cfg.data.target_col
    length = int(model.encoder_length)
    train = build_sequence_samples(bundle, 0, length, target)
    val = build_sequence_samples(bundle, 1, length, target)
    logger.info(
        "Training %s (native, H=%d, encoder %d) on %d origins",
        cfg.model.model_type,
        bundle.horizon,
        length,
        len(train),
    )
    fit = fit_model(
        model,
        None,
        None,
        None,
        None,
        fit_options,
        feature_names=bundle.feature_cols,
        sequence_inputs=SequenceInputs(train=train, val=val),
    )
    return _finish_multi_step(
        cfg,
        tracker,
        bundle,
        model,
        model.predict(val),
        naive_period,
        feature_names=bundle.feature_cols,
        schema=bundle.subset_schema,
        fit=fit,
    )


_STRATEGY_RUNNERS: dict[
    str, Callable[[PipelineConfig, Any, int, Tracker], TrainOutcome]
] = {
    "single_step": _run_single_step,
    "direct": _run_direct,
    "shared": _run_shared,
    "native": _run_native,
}


# ---------------------------------------------------------------------------
# Baselines + orchestration
# ---------------------------------------------------------------------------


def _train_baselines(
    cfg: PipelineConfig, tracker: Tracker, inputs: BaselineInputs, naive_period: int
) -> dict[str, dict[str, float]]:
    """Forecast, score and log both baselines (registered, never promoted).

    The baselines forecast exactly the primary model's val target periods from
    the target known at each origin and are scored with the same metric keys.
    Their val predictions are logged as ``predictions_val.parquet`` so a
    baseline run can be the DM reference.
    """
    resolution = cfg.temporal.resolution
    results: dict[str, dict[str, float]] = {}
    for label, baseline_model, registered, run_name in (
        (
            "persistence",
            PersistenceModel(resolution, inputs.target_lag),
            "baseline_persistence",
            "baseline-persistence",
        ),
        (
            "seasonal_naive",
            SeasonalNaiveModel(naive_period, resolution, inputs.target_lag),
            "baseline_seasonal_naive",
            "baseline-seasonal-naive",
        ),
    ):
        logger.info("Scoring baseline: %s", label)
        Y_pred, metrics = score_baseline(
            baseline_model,
            inputs.target_dates,
            inputs.slots,
            inputs.lead,
            inputs.history,
            inputs.Y_val,
            metrics_list=cfg.evaluation.metrics,
            naive_period=inputs.metric_naive_period,
            y_train=inputs.y_train,
        )
        for name, value in metrics.items():
            logger.debug("%s baseline validation %s: %.4f", label, name, value)
        log_training_run(
            tracker,
            cfg,
            RunRecord(
                model=baseline_model,
                metrics=metrics,
                registered_model_name=registered,
                run_name=run_name,
                is_baseline=True,
                row_counts=inputs.row_counts,
                naive_period_resolved=naive_period,
                predictions=inputs.predictions(Y_pred),
            ),
        )
        results[label] = metrics
    return results


def main() -> str:
    """Train the configured model + baselines and log them to MLflow.

    Returns:
        The MLflow run id of the primary model —
        ``scripts/run_experiment.py`` chains it into ``evaluate``.

    Raises:
        ValueError: If ``temporal.strategy`` is unknown or the model does not
            fit the strategy (e.g. a sequence model with ``direct``).
    """
    cfg = load_config()
    # The whole ``src`` logger tree: every package this stage calls logs
    # with the same handlers and level.
    setup_logging(cfg.logging)
    logger.info("Stage: training")
    # One split for the whole run: a rolling split is resolved here against
    # the superset, and every consumer (masks, grids, MLflow params) gets it.
    cfg = resolve_superset_split(cfg)
    # Seasonal-naive season in origin periods, resolved once and threaded to
    # the model's validation metrics and both baselines.
    naive_period = resolve_naive_period(
        cfg.temporal.resolution, cfg.evaluation.naive_period
    )
    logger.info(
        "Resolved naive_period=%s (resolution=%s)",
        naive_period,
        cfg.temporal.resolution,
    )
    strategy = cfg.temporal.strategy
    runner = _STRATEGY_RUNNERS.get(strategy)
    if runner is None:
        raise ValueError(
            f"Unknown temporal.strategy {strategy!r}; expected one of "
            f"{sorted(_STRATEGY_RUNNERS)}"
        )
    logger.info("Loading features from the superset (strategy=%s)", strategy)
    tracker = MlflowTracker(cfg.mlflow)
    outcome = runner(cfg, load_superset_features(cfg), naive_period, tracker)

    baselines = _train_baselines(cfg, tracker, outcome.baseline, naive_period)
    _attach_val_diagnostics(cfg, outcome)
    _monitor_after_train(cfg, outcome.run_id)

    key = outcome.summary_metric
    logger.info(
        "Model comparison (validation %s): %s=%.4f, persistence=%.4f, "
        "seasonal_naive=%.4f",
        key,
        cfg.model.model_type,
        outcome.metrics[key],
        baselines["persistence"][key],
        baselines["seasonal_naive"][key],
    )
    logger.info("Training complete")
    return outcome.run_id
