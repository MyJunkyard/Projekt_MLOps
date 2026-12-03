"""training/main.py — Training orchestration.

Orchestrates: load features → fit the configured model (strategy-specific)
→ score on val → log to MLflow (primary run, promoted) → val-split residual
analysis (gated on ``evaluation.run_analysis_after_train``) → baselines
(registered, never promoted) → summary. The only place in the training
package that knows the run order.

One runner per ``temporal.strategy``:

- ``single_step`` — fit ``X_t -> y_t``.
- ``direct``      — one model per step, wrapped in a ``DirectEnsemble``.
- ``shared``      — one model on the stacked ``(t, h)`` dataset with a
  ``horizon_step`` feature.
- ``native``      — a natively multi-horizon sequence model (TFT) decodes
  all H steps itself.

Multi-step runs log ``{metric}_h{h}`` and ``{metric}_h_mean`` and a
long-format ``predictions_val.parquet`` (see ``training.horizon``).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.common.logsetup import setup_logging
from src.common.metrics import compute_metrics
from src.common.schema import FeatureSchema
from src.common.splits import get_split_masks
from src.config import load_config
from src.config.models import PipelineConfig
from src.evaluation.analysis import run_analysis
from src.evaluation.reporting import log_evaluation_results
from src.training.baselines import (
    PersistenceModel,
    SeasonalNaiveModel,
    score_baseline,
)
from src.training.ensemble import DirectEnsemble
from src.training.fitting import FitResult, SequenceInputs, fit_model
from src.training.horizon import (
    HORIZON_STEP_COL,
    STEP_BY_RESOLUTION,
    long_predictions,
    score_steps,
    stack_shared,
    unstack_shared,
    with_horizon_step,
)
from src.training.loader import (
    HorizonBundle,
    load_model,
    load_superset_features,
    resolve_naive_period,
)
from src.training.registry import log_to_mlflow
from src.training.sequence import (
    feature_availability,
    is_native_horizon,
    predict_sequence,
    requires_context,
)

# Stable module logger name (not __name__ — `python -m` sets __name__ to
# "__main__", which would bypass the configured src handlers).
MODULE_LOGGER_NAME = "src.training.main"
logger = logging.getLogger(MODULE_LOGGER_NAME)


@dataclass
class BaselineInputs:
    """What the baselines forecast and score on (the val origins).

    Attributes:
        origin_ts: Val origin timestamps (the primary model's scored rows).
        target_by_ts: Target history indexed by timestamp.
        Y_val: ``(n, H)`` val targets (``H = 1`` for single_step).
        y_train: Training target (step 1; ``mase`` denominator).
        step: One native period.
        multi_step: Whether the run is multi-step (metric keys, artifact shape).
        row_counts: Rows per split, logged as ``n_rows_*``.
    """

    origin_ts: pd.Series
    target_by_ts: pd.Series
    Y_val: np.ndarray
    y_train: np.ndarray
    step: pd.Timedelta
    multi_step: bool
    row_counts: dict[str, int]


@dataclass
class TrainOutcome:
    """Result of one strategy runner.

    Attributes:
        run_id: MLflow run id of the primary (promoted) model.
        metrics: The primary model's validation metrics.
        summary_metric: Metric key used in the final comparison log.
        baseline: Inputs for the baselines.
    """

    run_id: str
    metrics: dict[str, float]
    summary_metric: str
    baseline: BaselineInputs


def _run_name(cfg: PipelineConfig) -> str:
    """``{model_type}-{strategy}`` plus ``-h{H}`` for multi-step strategies."""
    strategy = cfg.temporal.strategy
    name = f"{cfg.model.model_type}-{strategy}"
    if strategy != "single_step":
        name += f"-h{cfg.temporal.horizon}"
    return name


def _model_tags(model: Any, output_horizon: int | None = None) -> dict[str, str] | None:
    """Model-version tags serving uses to refuse what it cannot serve yet."""
    tags: dict[str, str] = {}
    if requires_context(model):
        tags["requires_context"] = "true"
    if output_horizon is not None and output_horizon > 1:
        tags["output_horizon"] = str(output_horizon)
    return tags or None


def _configure_sequence_model(model: Any, cfg: PipelineConfig) -> None:
    """Native-horizon models decode ``temporal.horizon`` steps by default."""
    if is_native_horizon(model) and getattr(model, "max_prediction_length", 0) is None:
        model.max_prediction_length = cfg.temporal.horizon


def _sequence_inputs(
    model: Any,
    clean: pd.DataFrame,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    schema: FeatureSchema,
    feature_cols: list[str],
) -> SequenceInputs | None:
    """Timestamps + feature availability for a context-requiring model, else None."""
    if not requires_context(model):
        return None
    return SequenceInputs(
        timestamps=clean.loc[train_mask, "timestamp"],
        val_timestamps=clean.loc[val_mask, "timestamp"],
        feature_availability=feature_availability(schema, feature_cols),
    )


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
    except Exception as exc:
        logger.warning("Could not attach val-split analysis artifacts: %s", exc)
    logger.info("Val-split residual analysis attached to run %s", primary_run_id)


def _require_bundle(loaded: Any, strategy: str) -> HorizonBundle:
    """The multi-step runners need a :class:`HorizonBundle`."""
    if not isinstance(loaded, HorizonBundle):
        raise TypeError(
            f"strategy {strategy!r} needs a HorizonBundle from "
            "load_superset_features, got a single-step tuple"
        )
    return loaded


def _refuse_sequence_model(model: Any, cfg: PipelineConfig) -> None:
    """Direct / shared fit tabular rows — sequence models must use native."""
    if requires_context(model):
        raise ValueError(
            f"{cfg.model.model_type} is a sequence model; temporal.strategy "
            f"{cfg.temporal.strategy!r} fits independent tabular rows. Use "
            "'native' (natively multi-horizon models, e.g. the TFT) or "
            "'single_step'."
        )


# ---------------------------------------------------------------------------
# Strategy runners
# ---------------------------------------------------------------------------


def _run_single_step(
    cfg: PipelineConfig, loaded: Any, naive_period: int
) -> TrainOutcome:
    """Fit ``X_t -> y_t`` and score it on the val split."""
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
    train_mask, val_mask, _ = get_split_masks(clean_frame, cfg.data)

    logger.info("Loading model: %s", cfg.model.type)
    model, fit_options = load_model(cfg.model)
    _configure_sequence_model(model, cfg)
    logger.info("Training %s (single_step)", cfg.model.model_type)
    fit: FitResult = fit_model(
        model,
        X_train,
        y_train,
        X_val,
        y_val,
        fit_options,
        feature_names=feature_names,
        sequence_inputs=_sequence_inputs(
            model, clean_frame, train_mask, val_mask, subset_schema, feature_names
        ),
    )
    logger.info("Training complete")

    logger.info("Evaluating on validation set")
    if requires_context(model):
        y_pred = predict_sequence(
            model, clean_frame, val_mask, feature_names, cfg.data.target_col
        )
    else:
        y_pred = np.asarray(model.predict(X_val))
    metrics = compute_metrics(
        y_val,
        y_pred,
        cfg.evaluation.metrics,
        naive_period=naive_period,
        y_train=np.asarray(y_train, dtype=float),
    )
    for name, value in metrics.items():
        logger.info("Validation %s: %.4f", name, value)

    # Val-split predictions frame: positional (np.asarray) to avoid index
    # alignment between the clean frame and y_val.
    df_val = clean_frame[val_mask].reset_index(drop=True)
    predictions_val = pd.DataFrame(
        {
            "timestamp": np.asarray(df_val["timestamp"]),
            "y_true": np.asarray(y_val, dtype=float),
            "y_pred": np.asarray(y_pred, dtype=float),
        }
    )

    logger.info("Logging %s to MLflow", cfg.model.model_type)
    primary_run_id = log_to_mlflow(
        model,
        metrics,
        cfg,
        registered_model_name=str(cfg.model.model_type),
        feature_names=feature_names,
        feature_schema=subset_schema,
        run_name=_run_name(cfg),
        promote_to_production=True,
        row_counts=row_counts,
        best_iteration=fit.best_iteration,
        best_score=fit.best_score,
        naive_period_resolved=naive_period,
        predictions=predictions_val,
        learning_curve=fit.learning_curve,
        training_history=fit.training_history,
        model_tags=_model_tags(model),
    )

    analysis_kwargs: dict[str, Any] = {"naive_period": naive_period}
    if requires_context(model):
        analysis_kwargs["y_pred"] = y_pred
    _attach_val_analysis(
        cfg, model, df_val, feature_names, primary_run_id, **analysis_kwargs
    )

    return TrainOutcome(
        run_id=primary_run_id,
        metrics=metrics,
        summary_metric=cfg.evaluation.primary_metric,
        # The 5-tuple carries no full frame, so the history is the clean frame:
        # rows dropped for NaN features fall back to the last observed value.
        baseline=BaselineInputs(
            origin_ts=df_val["timestamp"],
            target_by_ts=clean_frame.set_index("timestamp")[cfg.data.target_col],
            Y_val=np.asarray(y_val, dtype=float)[:, None],
            y_train=np.asarray(y_train, dtype=float),
            step=STEP_BY_RESOLUTION[cfg.temporal.resolution],
            multi_step=False,
            row_counts=row_counts,
        ),
    )


def _finish_multi_step(
    cfg: PipelineConfig,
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
    Y_val = bundle.Y[1].to_numpy(dtype=float)
    y_train = bundle.Y[0]["y_h1"].to_numpy(dtype=float)
    Y_pred_val = np.asarray(Y_pred_val, dtype=float)
    if not np.isfinite(Y_pred_val).all():
        raise ValueError(
            f"{cfg.model.model_type} produced non-finite predictions for "
            f"{int((~np.isfinite(Y_pred_val)).sum())} val (origin, step) cells"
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

    primary_run_id = log_to_mlflow(
        model,
        metrics,
        cfg,
        registered_model_name=str(cfg.model.model_type),
        feature_names=feature_names,
        feature_schema=schema,
        run_name=_run_name(cfg),
        promote_to_production=True,
        row_counts=bundle.row_counts,
        best_iteration=fit.best_iteration,
        best_score=fit.best_score,
        naive_period_resolved=naive_period,
        predictions=long_predictions(
            bundle.origin_ts[1], Y_val, Y_pred_val, bundle.step
        ),
        learning_curve=learning_curve if learning_curve is not None
        else fit.learning_curve,
        training_history=fit.training_history,
        model_tags=_model_tags(
            model, output_horizon=bundle.horizon if multi_output else None
        ),
    )

    # Step-1 view of the val split: y_h1 == y_t, so the target column of the
    # valid val origins is exactly the step-1 truth.
    df_val = bundle.clean_frame.loc[bundle.split_masks[1] & bundle.valid]
    _attach_val_analysis(
        cfg,
        model,
        df_val.reset_index(drop=True),
        bundle.feature_cols,
        primary_run_id,
        naive_period=naive_period,
        y_pred=Y_pred_val[:, 0],
        y_train=y_train,
    )
    return TrainOutcome(
        run_id=primary_run_id,
        metrics=metrics,
        summary_metric=f"{primary}_h_mean",
        baseline=BaselineInputs(
            origin_ts=bundle.origin_ts[1],
            target_by_ts=bundle.target_by_ts,
            Y_val=Y_val,
            y_train=y_train,
            step=bundle.step,
            multi_step=True,
            row_counts=bundle.row_counts,
        ),
    )


def _run_direct(cfg: PipelineConfig, loaded: Any, naive_period: int) -> TrainOutcome:
    """One model per step h (fit on ``y_h``), wrapped in a DirectEnsemble."""
    bundle = _require_bundle(loaded, "direct")
    members: list[Any] = []
    fits: list[FitResult] = []
    for h in range(1, bundle.horizon + 1):
        model, fit_options = load_model(cfg.model)
        _refuse_sequence_model(model, cfg)
        logger.info(
            "Training %s for step h=%d/%d", cfg.model.model_type, h, bundle.horizon
        )
        fits.append(
            fit_model(
                model,
                bundle.X[0],
                bundle.Y[0][f"y_h{h}"],
                bundle.X[1],
                bundle.Y[1][f"y_h{h}"],
                fit_options,
                feature_names=bundle.feature_cols,
            )
        )
        members.append(model)
    ensemble = DirectEnsemble(members, [f.best_iteration for f in fits])
    curves = {
        f"val_h{h}": f.learning_curve["val_0"]
        for h, f in enumerate(fits, start=1)
        if f.learning_curve is not None
    }
    return _finish_multi_step(
        cfg,
        bundle,
        ensemble,
        ensemble.predict(bundle.X[1]),
        naive_period,
        feature_names=bundle.feature_cols,
        schema=bundle.subset_schema,
        fit=FitResult(model=ensemble, best_iteration=fits[0].best_iteration,
                      best_score=fits[0].best_score),
        learning_curve=curves or None,
    )


def _run_shared(cfg: PipelineConfig, loaded: Any, naive_period: int) -> TrainOutcome:
    """One model on the stacked ``(t, h)`` dataset (``horizon_step`` feature)."""
    bundle = _require_bundle(loaded, "shared")
    X_tr, y_tr, _ = stack_shared(bundle.X[0], bundle.Y[0], bundle.origin_ts[0])
    X_va, y_va, _ = stack_shared(bundle.X[1], bundle.Y[1], bundle.origin_ts[1])
    feature_names = [*bundle.feature_cols, HORIZON_STEP_COL]

    model, fit_options = load_model(cfg.model)
    _refuse_sequence_model(model, cfg)
    logger.info(
        "Training %s on the stacked dataset (%d rows, H=%d)",
        cfg.model.model_type,
        len(X_tr),
        bundle.horizon,
    )
    fit = fit_model(
        model, X_tr, y_tr, X_va, y_va, fit_options, feature_names=feature_names
    )
    Y_pred = unstack_shared(model.predict(X_va), len(bundle.X[1]), bundle.horizon)
    return _finish_multi_step(
        cfg,
        bundle,
        model,
        Y_pred,
        naive_period,
        feature_names=feature_names,
        schema=with_horizon_step(bundle.subset_schema),
        fit=fit,
        multi_output=False,
    )


def _run_native(cfg: PipelineConfig, loaded: Any, naive_period: int) -> TrainOutcome:
    """A natively multi-horizon sequence model decodes all H steps itself."""
    bundle = _require_bundle(loaded, "native")
    model, fit_options = load_model(cfg.model)
    if not is_native_horizon(model):
        raise ValueError(
            f"temporal.strategy 'native' needs a natively multi-horizon model "
            f"(e.g. src.training.wrappers.tft.TFTRegressor); {cfg.model.type} "
            "is not — use 'direct' or 'shared' for tabular models."
        )
    _configure_sequence_model(model, cfg)
    clean = bundle.clean_frame
    train_mask, val_mask, _ = bundle.split_masks
    feats = bundle.feature_cols
    target = cfg.data.target_col
    logger.info("Training %s (native, H=%d)", cfg.model.model_type, bundle.horizon)
    fit = fit_model(
        model,
        clean.loc[train_mask, feats],
        clean.loc[train_mask, target],
        clean.loc[val_mask, feats],
        clean.loc[val_mask, target],
        fit_options,
        feature_names=feats,
        sequence_inputs=_sequence_inputs(
            model, clean, train_mask, val_mask, bundle.subset_schema, feats
        ),
    )
    # (n_val_rows, H) for every val row, then keep the valid origins.
    Y_all = predict_sequence(model, clean, val_mask, feats, target, mode="all")
    Y_pred = Y_all[bundle.valid[val_mask]]
    return _finish_multi_step(
        cfg,
        bundle,
        model,
        Y_pred,
        naive_period,
        feature_names=feats,
        schema=bundle.subset_schema,
        fit=fit,
    )


_STRATEGY_RUNNERS: dict[str, Callable[[PipelineConfig, Any, int], TrainOutcome]] = {
    "single_step": _run_single_step,
    "direct": _run_direct,
    "shared": _run_shared,
    "native": _run_native,
}


# ---------------------------------------------------------------------------
# Baselines + orchestration
# ---------------------------------------------------------------------------


def _train_baselines(
    cfg: PipelineConfig, inputs: BaselineInputs, naive_period: int
) -> dict[str, dict[str, float]]:
    """Forecast, score and log both baselines (registered, never promoted).

    The baselines forecast the primary model's val origins from the target
    history (rolling origin, every step from the origin's own past) and are
    scored with the same metric keys. Their val predictions are logged as
    ``predictions_val.parquet`` so a baseline run can be the DM reference.
    """
    results: dict[str, dict[str, float]] = {}
    for label, baseline_model, registered, run_name in (
        (
            "persistence",
            PersistenceModel(step=inputs.step),
            "baseline_persistence",
            "baseline-persistence",
        ),
        (
            "seasonal_naive",
            SeasonalNaiveModel(season_length=naive_period, step=inputs.step),
            "baseline_seasonal_naive",
            "baseline-seasonal-naive",
        ),
    ):
        logger.info("Scoring baseline: %s", label)
        Y_pred, metrics = score_baseline(
            baseline_model,
            inputs.origin_ts,
            inputs.target_by_ts,
            inputs.Y_val,
            metrics_list=cfg.evaluation.metrics,
            naive_period=naive_period,
            y_train=inputs.y_train,
        )
        if inputs.multi_step:
            predictions = long_predictions(
                inputs.origin_ts, inputs.Y_val, Y_pred, inputs.step
            )
        else:
            predictions = pd.DataFrame(
                {
                    "timestamp": np.asarray(inputs.origin_ts),
                    "y_true": inputs.Y_val[:, 0],
                    "y_pred": Y_pred[:, 0],
                }
            )
        for name, value in metrics.items():
            logger.debug("%s baseline validation %s: %.4f", label, name, value)
        log_to_mlflow(
            baseline_model,
            metrics,
            cfg,
            registered_model_name=registered,
            run_name=run_name,
            row_counts=inputs.row_counts,
            is_baseline=True,
            naive_period_resolved=naive_period,
            predictions=predictions,
        )
        results[label] = metrics
    return results


def main() -> str:
    """Train the configured model + baselines and log them to MLflow.

    Returns:
        The MLflow run id of the primary (promoted) model —
        ``scripts/run_experiment.py`` chains it into ``evaluate``.

    Raises:
        ValueError: If ``temporal.strategy`` is unknown or the model does not
            fit the strategy (e.g. a sequence model with ``direct``).
    """
    cfg = load_config()
    # Package-scope logger by explicit name (never `__name__`: under
    # `python -m` it is "__main__" and would bypass the configured handlers).
    setup_logging(cfg.logging, logger_name="src.training")
    logger.info("Stage: training")
    # Resolution-aware seasonal-naive lag, resolved once and threaded to the
    # model's validation metrics and both baselines.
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
    outcome = runner(cfg, load_superset_features(cfg), naive_period)

    baselines = _train_baselines(cfg, outcome.baseline, naive_period)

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
