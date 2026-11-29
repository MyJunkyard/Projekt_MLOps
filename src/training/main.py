"""
training/main.py — Training orchestration.

Orchestrates: load features → fit XGBoost + baselines → evaluate on
val → log to MLflow → val-split residual analysis (WS4, gated on
``evaluation.run_analysis_after_train``). The only place in the
training package that knows the run order. Moved verbatim from
``train.py`` (Workstream 0 module restructure).
"""

import logging

import numpy as np
import pandas as pd
import xgboost as xgb

from src.common.logsetup import setup_logging
from src.common.metrics import compute_metrics
from src.common.splits import get_split_masks
from src.config import load_config
from src.evaluation.analysis import run_analysis
from src.evaluation.reporting import log_evaluation_results
from src.training.baselines import (
    train_baseline_persistence,
    train_baseline_seasonal_naive,
)
from src.training.loader import (
    HorizonBundle,
    load_model,
    load_superset_features,
    resolve_naive_period,
)
from src.training.registry import log_to_mlflow

# Stable module logger name (not __name__ — `python -m` sets __name__ to
# "__main__", which would bypass the configured src handlers).
MODULE_LOGGER_NAME = "src.training.main"
logger = logging.getLogger(MODULE_LOGGER_NAME)


def main():
    """Orchestrate training pipeline: train XGBoost + baselines, log to MLflow."""
    cfg = load_config()
    # Configure the *package* logger by explicit name (never `__name__` —
    # under `python -m` that resolves to "__main__" and would bypass the
    # configured handlers; see MODULE_LOGGER_NAME above). Package scope so
    # every sibling module logger (loader, registry, baselines, ...)
    # inherits the handlers and level; leaf-scope would leave them
    # unconfigured (effective WARNING, INFO logs silently dropped).
    setup_logging(cfg.logging, logger_name="src.training")
    logger.info("Stage: training")
    # Resolution-aware seasonal-naive lag, resolved once and threaded to the
    # XGBoost validation metrics and both baselines so rMAE shares a single
    # config-driven value (§4.4).
    naive_period = resolve_naive_period(
        cfg.temporal.resolution, cfg.evaluation.naive_period
    )
    logger.info(
        "Resolved naive_period=%s (resolution=%s)",
        naive_period,
        cfg.temporal.resolution,
    )
    logger.info("Loading features from the superset")
    loaded = load_superset_features(cfg)

    # WS1: load_superset_features returns a HorizonBundle for direct/shared
    # strategies, or the plain 5-tuple for single_step.
    is_horizon = isinstance(loaded, HorizonBundle)
    if is_horizon:
        bundle: HorizonBundle = loaded
        strategy = bundle.strategy
        horizon = bundle.horizon
        feature_names = bundle.feature_cols
        subset_schema = bundle.subset_schema
        clean_frame = bundle.clean_frame

        # Re-split the concatenated X using the recorded split boundaries.
        train_end, val_end, _ = bundle.split_end_indices
        X_all = bundle.X
        X_train = X_all.iloc[:train_end]
        X_val = X_all.iloc[train_end:val_end]
        X_test = X_all.iloc[val_end:]

        row_counts = {
            "train": int(len(X_train)),
            "val": int(len(X_val)),
            "test": int(len(X_test)),
        }

        if strategy == "direct":
            # y_splits: list[list[pd.Series]] — per split, per horizon step.
            y_splits = bundle.y_splits
            y_train_list = y_splits[0]  # [y_h1, …, y_hH] for train
            y_val_list = y_splits[1]    # for val
            y_train = y_train_list  # used by direct fit loop below
        else:  # shared
            y_all = bundle.y_splits  # single pd.Series (stacked)
            y_train = y_all.iloc[:train_end]
            y_val = y_all.iloc[train_end:val_end]
    else:
        X_splits, y_splits, feature_names, subset_schema, clean_frame = loaded
        X_train, y_train = X_splits[0], y_splits[0]
        X_val, y_val = X_splits[1], y_splits[1]
        X_test = X_splits[2]

        # Per-split row counts (WS6 D6): logged on every run so a silent row-set
        # shift is visible in the compare table. len() counts rows *after* the
        # warm-up/NaN policy (drop_selected_nan_rows in common.selection) — the
        # number the model actually saw, the only one worth comparing.
        row_counts = {
            name: int(len(split))
            for name, split in zip(("train", "val", "test"), X_splits, strict=True)
        }

    # --- Train XGBoost ---
    logger.info("Loading model: %s", cfg.model.type)
    model, fit_options = load_model(cfg.model)
    logger.debug("Model: %s", model)

    logger.info("Training XGBoost")
    training_history = None
    if is_horizon and strategy == "direct":
        # Direct: train H models below (after "Training complete").
        pass
    elif is_horizon and strategy == "shared":
        # Shared: train stacked model below (after "Training complete").
        pass
    elif fit_options.early_stopping_rounds is not None:
        # XGBoost >= 2.0 removed ``early_stopping_rounds``/``eval_metric``
        # from the scikit-learn API. Early stopping therefore lives on the
        # native Booster API; we train there and re-attach the fitted state
        # onto the sklearn wrapper so every consumer below keeps working.
        xgb_params = dict(model.get_params())
        if fit_options.eval_metric is not None:
            xgb_params["eval_metric"] = fit_options.eval_metric
        dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=feature_names)
        dval = xgb.DMatrix(X_val, label=y_val, feature_names=feature_names)
        evals_result: dict = {}
        model._Booster = xgb.train(
            xgb_params,
            dtrain,
            num_boost_round=int(xgb_params["n_estimators"]),
            evals=[(dval, "val")],
            early_stopping_rounds=fit_options.early_stopping_rounds,
            evals_result=evals_result,
            verbose_eval=False,
        )
        model.best_iteration_ = int(model._Booster.best_iteration or 0)
        model.best_score_ = (
            float(model._Booster.best_score)
            if getattr(model._Booster, "best_score", None) is not None
            else None
        )
        model.evals_result_ = evals_result
    else:
        model.fit(X_train, y_train)
    # WS5: capture wrapper training history for the loss-curve artifact.
    training_history = getattr(model, "training_history_", None)
    logger.info("Training complete")

    # WS1 direct: train one model per horizon step.
    if is_horizon and strategy == "direct":
        models: dict[int, object] = {}
        horizon_metrics: dict[str, float] = {}
        training_history = []
        for h in range(1, horizon + 1):
            m, fo = load_model(cfg.model)
            y_train_h = y_train[h - 1]
            y_val_h = y_val[h - 1]
            if fo.early_stopping_rounds is not None:
                xgb_params = dict(m.get_params())
                if fo.eval_metric is not None:
                    xgb_params["eval_metric"] = fo.eval_metric
                dtrain = xgb.DMatrix(
                    X_train, label=y_train_h, feature_names=feature_names
                )
                dval = xgb.DMatrix(
                    X_val, label=y_val_h, feature_names=feature_names
                )
                evals_result: dict = {}
                m._Booster = xgb.train(
                    xgb_params,
                    dtrain,
                    num_boost_round=int(xgb_params["n_estimators"]),
                    evals=[(dval, "val")],
                    early_stopping_rounds=fo.early_stopping_rounds,
                    evals_result=evals_result,
                    verbose_eval=False,
                )
                m.best_iteration_ = int(m._Booster.best_iteration or 0)
                m.best_score_ = (
                    float(m._Booster.best_score)
                    if getattr(m._Booster, "best_score", None) is not None
                    else None
                )
                m.evals_result_ = evals_result
            else:
                m.fit(X_train, y_train_h)
            # WS5: capture wrapper training history from each horizon model.
            if hasattr(m, "training_history_"):
                training_history.extend(m.training_history_)
            y_pred_h = np.asarray(m.predict(X_val))
            metrics_h = compute_metrics(
                y_val_h, y_pred_h, cfg.evaluation.metrics, naive_period=naive_period
            )
            models[h] = m
            for name, value in metrics_h.items():
                horizon_metrics[f"{name}_h{h}"] = value
                logger.info("Validation %s_h%d: %.4f", name, h, value)

        primary = cfg.evaluation.primary_metric
        agg_key = f"{primary}_h_mean"
        horizon_metrics[agg_key] = float(
            sum(
                horizon_metrics[f"{primary}_h{h}"]
                for h in range(1, horizon + 1)
            )
            / horizon
        )
        logger.info("Validation aggregate %s: %.4f", agg_key, horizon_metrics[agg_key])

        import cloudpickle

        ensemble_blob = cloudpickle.dumps(models)
        metrics = horizon_metrics
        y_val_for_preds = y_val_list[0]
        y_pred_for_frame = np.asarray(models[1].predict(X_val))

        _, val_mask, _ = get_split_masks(clean_frame, cfg.data)
        df_val = clean_frame[val_mask].reset_index(drop=True)
        predictions_val = pd.DataFrame(
            {
                "timestamp": np.asarray(df_val[cfg.data.date_col]),
                "y_true": np.asarray(y_val_for_preds),
                "y_pred": y_pred_for_frame,
            }
        )

        best_iteration = None
        best_score = None
        learning_curve = None

        logger.info("Logging direct horizon ensemble to MLflow")
        primary_run_id = log_to_mlflow(
            models,
            metrics,
            cfg,
            registered_model_name=cfg.model.model_type,
            feature_names=feature_names,
            feature_schema=subset_schema,
            run_name=f"xgboost-direct-h{horizon}",
            promote_to_production=True,
            row_counts=row_counts,
            best_iteration=best_iteration,
            best_score=best_score,
            naive_period_resolved=naive_period,
            predictions=predictions_val,
            learning_curve=learning_curve,
            training_history=training_history,
            model_artifact_blob=ensemble_blob,
            model_artifact_name="direct_ensemble",
        )

        if cfg.evaluation.run_analysis_after_train:
            df_val_analysis = clean_frame[val_mask].reset_index(drop=True)
            result = run_analysis(
                cfg, models[1], df_val_analysis, "val",
                feature_names, naive_period=naive_period,
            )
            try:
                log_evaluation_results(
                    cfg, {}, list(result.artifact_paths), run_id=primary_run_id
                )
            except Exception as exc:
                logger.warning(
                    "Could not attach val-split analysis artifacts: %s", exc
                )
            logger.info(
                "Val-split residual analysis attached to run %s", primary_run_id
            )

    # WS1 shared: train one model on the stacked (t, h) dataset.
    if is_horizon and strategy == "shared":
        logger.info("Training shared horizon model on stacked dataset")
        if fo.early_stopping_rounds is not None:
            xgb_params = dict(model.get_params())
            if fo.eval_metric is not None:
                xgb_params["eval_metric"] = fo.eval_metric
            dtrain = xgb.DMatrix(
                X_train, label=y_train, feature_names=feature_names
            )
            dval = xgb.DMatrix(
                X_val, label=y_val, feature_names=feature_names
            )
            evals_result: dict = {}
            model._Booster = xgb.train(
                xgb_params,
                dtrain,
                num_boost_round=int(xgb_params["n_estimators"]),
                evals=[(dval, "val")],
                early_stopping_rounds=fo.early_stopping_rounds,
                evals_result=evals_result,
                verbose_eval=False,
            )
            model.best_iteration_ = int(model._Booster.best_iteration or 0)
            model.best_score_ = (
                float(model._Booster.best_score)
                if getattr(model._Booster, "best_score", None) is not None
                else None
            )
            model.evals_result_ = evals_result
        else:
            model.fit(X_train, y_train)
        # WS5: capture wrapper training history.
        training_history = getattr(model, "training_history_", None)

        y_val_steps: list[np.ndarray] = []
        y_pred_steps: list[np.ndarray] = []
        for h in range(1, horizon + 1):
            X_val_h = X_val.copy()
            X_val_h["horizon_step"] = h
            y_pred_h = np.asarray(model.predict(X_val_h))
            y_val_h = y_val.iloc[: len(y_pred_h)]
            y_val_steps.append(y_val_h)
            y_pred_steps.append(y_pred_h)
            metrics_h = compute_metrics(
                y_val_h, y_pred_h, cfg.evaluation.metrics, naive_period=naive_period
            )
            for name, value in metrics_h.items():
                logger.info("Validation %s_h%d: %.4f", name, h, value)

        metrics: dict[str, float] = {}
        for name in cfg.evaluation.metrics:
            values = [
                compute_metrics(
                    y_val_steps[h - 1], y_pred_steps[h - 1],
                    [name], naive_period=naive_period,
                )[name]
                for h in range(1, horizon + 1)
            ]
            metrics[name] = float(sum(values) / len(values))
        for name, value in metrics.items():
            logger.info("Validation %s (shared agg): %.4f", name, value)

        _, val_mask, _ = get_split_masks(clean_frame, cfg.data)
        df_val = clean_frame[val_mask].reset_index(drop=True)
        X_val_h1 = X_val.copy()
        X_val_h1["horizon_step"] = 1
        y_pred_h1 = np.asarray(model.predict(X_val_h1))
        y_val_h1 = y_val.iloc[: len(y_pred_h1)]
        predictions_val = pd.DataFrame(
            {
                "timestamp": np.asarray(df_val[cfg.data.date_col]),
                "y_true": np.asarray(y_val_h1),
                "y_pred": y_pred_h1,
            }
        )

        best_iteration = getattr(model, "best_iteration", None)
        best_score = getattr(model, "best_score", None)
        learning_curve = None
        if fo.early_stopping_rounds is not None and hasattr(model, "evals_result_"):
            es_result = model.evals_result_
            if isinstance(es_result, dict):
                val_metrics = es_result.get("val", {})
                metric_name = fo.eval_metric or "mae"
                if isinstance(val_metrics, dict) and metric_name in val_metrics:
                    learning_curve = {
                        metric_name: [
                            {"iteration": i + 1, "mae": float(v)}
                            for i, v in enumerate(val_metrics[metric_name])
                        ]
                    }

        logger.info("Logging shared horizon model to MLflow")
        primary_run_id = log_to_mlflow(
            model,
            metrics,
            cfg,
            registered_model_name=cfg.model.model_type,
            feature_names=feature_names,
            feature_schema=subset_schema,
            run_name=f"xgboost-shared-h{horizon}",
            promote_to_production=True,
            row_counts=row_counts,
            best_iteration=best_iteration,
            best_score=best_score,
            naive_period_resolved=naive_period,
            predictions=predictions_val,
            learning_curve=learning_curve,
            training_history=training_history,
        )

        if cfg.evaluation.run_analysis_after_train:
            df_val_analysis = clean_frame[val_mask].reset_index(drop=True)
            result = run_analysis(
                cfg, model, df_val_analysis, "val",
                feature_names, naive_period=naive_period,
            )
            try:
                log_evaluation_results(
                    cfg, {}, list(result.artifact_paths), run_id=primary_run_id
                )
            except Exception as exc:
                logger.warning(
                    "Could not attach val-split analysis artifacts: %s", exc
                )
            logger.info(
                "Val-split residual analysis attached to run %s", primary_run_id
            )

    if not is_horizon:
        logger.info("Evaluating on validation set")
        y_pred = np.asarray(model.predict(X_val))
        metrics = compute_metrics(
            y_val, y_pred, cfg.evaluation.metrics, naive_period=naive_period
        )
        for name, value in metrics.items():
            logger.info("Validation %s: %.4f", name, value)

    # Val-split predictions frame (D4): timestamp from df_val, y_true, y_pred.
    # Use np.asarray to avoid pandas index alignment between df_val (default
    # 0-based index after reset_index) and y_val (original index from clean),
    # and to accept both pandas Series and numpy arrays for y_val.
    _, val_mask, _ = get_split_masks(clean_frame, cfg.data)
    df_val = clean_frame[val_mask].reset_index(drop=True)
    predictions_val = pd.DataFrame(
        {
            "timestamp": np.asarray(df_val[cfg.data.date_col]),
            "y_true": np.asarray(y_val),
            "y_pred": y_pred,
        }
    )

    # Learning curve from evals_result_ when early stopping was active.
    learning_curve = None
    if (
        fit_options.early_stopping_rounds is not None
        and hasattr(model, "evals_result_")
    ):
        es_result = model.evals_result_
        if isinstance(es_result, dict):
            val_metrics = es_result.get("val", {})
            metric_name = fit_options.eval_metric or "mae"
            if isinstance(val_metrics, dict) and metric_name in val_metrics:
                learning_curve = {
                    metric_name: [
                        {"iteration": i + 1, "mae": float(v)}
                        for i, v in enumerate(val_metrics[metric_name])
                    ]
                }

    best_iteration = None
    best_score = None
    if fit_options.early_stopping_rounds is not None:
        best_iteration = getattr(model, "best_iteration", None)
        if best_iteration is None:
            best_iteration = getattr(model, "n_estimators", None)
        best_score = getattr(model, "best_score", None)

    logger.info("Logging XGBoost to MLflow")
    # Primary model: promoted to the champion alias. The *subset* schema is
    # logged so evaluation and serving read the model's own input contract
    # (WS0 decision D-c) rather than re-deriving it from config. The returned
    # run id anchors the WS4 val-split analysis artifacts below.
    primary_run_id = log_to_mlflow(
        model,
        metrics,
        cfg,
        registered_model_name=cfg.model.model_type,
        feature_names=feature_names,
        feature_schema=subset_schema,
        run_name="xgboost-v1",
        promote_to_production=True,
        row_counts=row_counts,
        best_iteration=best_iteration,
        best_score=best_score,
        naive_period_resolved=naive_period,
        predictions=predictions_val,
        learning_curve=learning_curve,
        training_history=training_history,
    )

    # WS4 (D4): val-split residual analysis, gated on the config flag. The
    # artifacts attach to the PRIMARY run — the one carrying the champion
    # alias — so train (val) and evaluate (test) emit the same artifact
    # family under split-prefixed names (D4-c). The empty metrics dict means
    # "artifacts only": train already logged its val metrics above. A failed
    # attach is a WARNING, never a failed training run (mirrors evaluate).
    if cfg.evaluation.run_analysis_after_train:
        _, val_mask, _ = get_split_masks(clean_frame, cfg.data)
        df_val = clean_frame[val_mask].reset_index(drop=True)
        result = run_analysis(
            cfg, model, df_val, "val", feature_names, naive_period=naive_period
        )
        try:
            log_evaluation_results(
                cfg, {}, list(result.artifact_paths), run_id=primary_run_id
            )
        except Exception as exc:
            logger.warning("Could not attach val-split analysis artifacts: %s", exc)
        logger.info("Val-split residual analysis attached to run %s", primary_run_id)

    # --- Train baselines ---
    # Baselines are registered for comparison but NEVER promoted
    # (promote_to_production defaults to False).
    logger.info("Training baseline: persistence")
    persistence_model, persistence_metrics = train_baseline_persistence(
        X_train,
        y_train,
        X_val,
        y_val,
        metrics_list=cfg.evaluation.metrics,
        naive_period=naive_period,
    )
    for name, value in persistence_metrics.items():
        logger.info("Persistence baseline validation %s: %.4f", name, value)

    logger.info("Logging persistence baseline to MLflow")
    log_to_mlflow(
        persistence_model,
        persistence_metrics,
        cfg,
        registered_model_name="baseline_persistence",
        run_name="baseline-persistence",
        row_counts=row_counts,
        is_baseline=True,
    )

    logger.info("Training baseline: seasonal naive")
    seasonal_model, seasonal_metrics = train_baseline_seasonal_naive(
        X_train,
        y_train,
        X_val,
        y_val,
        metrics_list=cfg.evaluation.metrics,
        naive_period=naive_period,
    )
    for name, value in seasonal_metrics.items():
        logger.info("Seasonal naive baseline validation %s: %.4f", name, value)

    logger.info("Logging seasonal naive baseline to MLflow")
    log_to_mlflow(
        seasonal_model,
        seasonal_metrics,
        cfg,
        registered_model_name="baseline_seasonal_naive",
        run_name="baseline-seasonal-naive",
        row_counts=row_counts,
        is_baseline=True,
    )

    # --- Summary ---
    logger.info(
        "Model comparison (validation RMSE): xgboost=%.4f, "
        "persistence=%.4f, seasonal_naive=%.4f",
        metrics["rmse"],
        persistence_metrics["rmse"],
        seasonal_metrics["rmse"],
    )

    logger.info("Training complete")


if __name__ == "__main__":
    main()




