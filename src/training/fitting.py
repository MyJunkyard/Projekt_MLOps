"""training/fitting.py — Model fitting with per-family early stopping.

Early stopping dispatches on the model family (a capability probe on the
class's top-level module, per ``docs/contracts.md``; a project wrapper
declares the library it wraps as ``model_family``):

==============  ===============================================================
family          early stopping
==============  ===============================================================
xgboost         native ``xgb.train`` + ``evals``; fitted state re-attached to
                the sklearn wrapper (XGBoost >= 2 removed it from ``fit``)
lightgbm        ``fit(eval_set=…, callbacks=[early_stopping, record_evaluation])``
catboost        ``fit(eval_set=…, early_stopping_rounds=…)``
sequence model  the wrapper's own val-loss early stopping (``fit`` gets the
                val split + timestamps + feature availability)
anything else   ``ValueError`` when early stopping is configured (fail loudly)
==============  ===============================================================

A model whose class sets ``needs_feature_names = True`` (e.g. the CatBoost
categorical wrapper, which resolves configured column names) gets
``feature_names`` in ``fit`` on every path.

Every path returns a :class:`FitResult` with the learning curve already in
the contract shape ``{"val_0": [{"iteration": i, "<eval_metric>": v}]}``.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.training.loader import FitOptions
from src.training.sequence import requires_context

MODULE_LOGGER_NAME = "src.training.fitting"
logger = logging.getLogger(MODULE_LOGGER_NAME)

#: ``eval_metric`` spelling per family (config uses the lowercase XGBoost
#: vocabulary ``mae`` / ``rmse``).
_CATBOOST_METRICS = {"mae": "MAE", "rmse": "RMSE"}
_LIGHTGBM_METRICS = {"mae": "l1", "rmse": "rmse"}


@dataclass
class FitResult:
    """Outcome of :func:`fit_model`.

    Attributes:
        model: The fitted model (same object that was passed in).
        best_iteration: Early-stopping best iteration, if any.
        best_score: Best validation score, if any.
        learning_curve: Contract-shaped curve, or ``None``.
        training_history: Wrapper per-epoch history (``training_history_``).
    """

    model: Any
    best_iteration: int | None = None
    best_score: float | None = None
    learning_curve: dict | None = None
    training_history: list[dict] | None = None


@dataclass(frozen=True)
class SequenceInputs:
    """Extra inputs a context-requiring (sequence) model needs at fit time."""

    timestamps: pd.Series
    val_timestamps: pd.Series
    feature_availability: Mapping[str, str]


def model_family(model: object) -> str:
    """The model's library family (``xgboost``, ``lightgbm``, ``catboost``, …).

    The class's declared ``model_family`` (project wrappers), otherwise the
    top-level module of its class.
    """
    declared = getattr(type(model), "model_family", None)
    if isinstance(declared, str):
        return declared
    return type(model).__module__.split(".")[0]


def _no_catboost_training_files(model: Any) -> None:
    """Stop CatBoost writing ``catboost_info/`` into the working directory.

    CatBoost logs every fit to disk by default; nothing in the pipeline reads
    those files (the learning curve comes from ``get_evals_result``). An
    explicit ``allow_writing_files`` in ``model.params`` is respected.
    """
    if model.get_params().get("allow_writing_files") is None:
        model.set_params(allow_writing_files=False)


def _name_kwargs(model: object, feature_names: Sequence[str] | None) -> dict:
    """``{"feature_names": [...]}`` for models that need them, else ``{}``.

    Raises:
        ValueError: If the model needs names and none were given.
    """
    if not getattr(type(model), "needs_feature_names", False):
        return {}
    if feature_names is None:
        raise ValueError(f"{type(model).__name__}.fit needs feature_names")
    return {"feature_names": list(feature_names)}


def normalise_learning_curve(
    values: Sequence[float], eval_metric: str | None
) -> dict:
    """Contract shape ``{"val_0": [{"iteration": i, "<metric>": v}, …]}``."""
    metric = eval_metric or "loss"
    return {
        "val_0": [
            {"iteration": i + 1, metric: float(v)} for i, v in enumerate(values)
        ]
    }


def fit_model(
    model: Any,
    X_train: Any,
    y_train: Any,
    X_val: Any,
    y_val: Any,
    fit_options: FitOptions,
    *,
    feature_names: Sequence[str] | None = None,
    sequence_inputs: SequenceInputs | None = None,
) -> FitResult:
    """Fit ``model`` with the early-stopping mechanism of its family.

    Args:
        model: An unfitted model from ``load_model``.
        X_train: Training features.
        y_train: Training target.
        X_val: Validation features (early stopping / val loss).
        y_val: Validation target.
        fit_options: Early-stopping options popped from ``model.params``.
        feature_names: Feature names (XGBoost DMatrix labels).
        sequence_inputs: Required for context-requiring models.

    Returns:
        The :class:`FitResult`.

    Raises:
        ValueError: Early stopping configured for a model family that has no
            supported early-stopping path, or a sequence model without
            ``sequence_inputs``.
    """
    es_rounds = fit_options.early_stopping_rounds
    eval_metric = fit_options.eval_metric

    if requires_context(model):
        if sequence_inputs is None:
            raise ValueError(
                f"{type(model).__name__} needs timestamps and feature availability "
                "(sequence_inputs) to fit"
            )
        if es_rounds is not None:
            logger.warning(
                "model.params early_stopping_rounds is ignored for %s — "
                "sequence wrappers early-stop on val loss "
                "(early_stopping_patience)",
                type(model).__name__,
            )
        model.fit(
            X_train,
            y_train,
            timestamps=sequence_inputs.timestamps,
            feature_availability=sequence_inputs.feature_availability,
            X_val=X_val,
            y_val=y_val,
            val_timestamps=sequence_inputs.val_timestamps,
        )
        return FitResult(
            model=model, training_history=getattr(model, "training_history_", None)
        )

    family = model_family(model)
    if family == "catboost":
        _no_catboost_training_files(model)
    name_kwargs = _name_kwargs(model, feature_names)
    if es_rounds is None:
        model.fit(X_train, y_train, **name_kwargs)
        return FitResult(
            model=model, training_history=getattr(model, "training_history_", None)
        )
    if family == "xgboost":
        return _fit_xgboost(
            model, X_train, y_train, X_val, y_val, es_rounds, eval_metric,
            feature_names,
        )
    if family == "lightgbm":
        return _fit_lightgbm(
            model, X_train, y_train, X_val, y_val, es_rounds, eval_metric
        )
    if family == "catboost":
        return _fit_catboost(
            model, X_train, y_train, X_val, y_val, es_rounds, eval_metric,
            name_kwargs,
        )
    raise ValueError(
        f"model.params.early_stopping_rounds is set but {type(model).__name__} "
        f"({family}) has no supported early-stopping path (xgboost, lightgbm, "
        "catboost, sequence wrappers). Remove early_stopping_rounds / "
        "eval_metric from model.params for this model."
    )


def _fit_xgboost(
    model: Any,
    X_train: Any,
    y_train: Any,
    X_val: Any,
    y_val: Any,
    es_rounds: int,
    eval_metric: str | None,
    feature_names: Sequence[str] | None,
) -> FitResult:
    """Native ``xgb.train`` with early stopping, re-attached to the wrapper.

    XGBoost >= 2.0 removed ``early_stopping_rounds``/``eval_metric`` from the
    scikit-learn ``fit``; the Booster API keeps them. The fitted state
    (``_Booster``, ``best_iteration_``, ``best_score_``, ``evals_result_``)
    is copied back so every consumer keeps working with the sklearn object.
    """
    import xgboost as xgb

    params = dict(model.get_params())
    if eval_metric is not None:
        params["eval_metric"] = eval_metric
    names = list(feature_names) if feature_names is not None else None
    dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=names)
    dval = xgb.DMatrix(X_val, label=y_val, feature_names=names)
    evals_result: dict = {}
    booster = xgb.train(
        params,
        dtrain,
        num_boost_round=int(params.get("n_estimators") or 100),
        evals=[(dval, "val")],
        early_stopping_rounds=es_rounds,
        evals_result=evals_result,
        verbose_eval=False,
    )
    model._Booster = booster
    model.best_iteration_ = int(getattr(booster, "best_iteration", 0) or 0)
    best_score = getattr(booster, "best_score", None)
    model.best_score_ = float(best_score) if best_score is not None else None
    model.evals_result_ = evals_result

    val_history = evals_result.get("val", {})
    metric = eval_metric or (next(iter(val_history)) if val_history else None)
    curve = (
        normalise_learning_curve(val_history[metric], metric)
        if metric is not None and metric in val_history
        else None
    )
    return FitResult(
        model=model,
        best_iteration=model.best_iteration_,
        best_score=model.best_score_,
        learning_curve=curve,
    )


def _fit_lightgbm(
    model: Any,
    X_train: Any,
    y_train: Any,
    X_val: Any,
    y_val: Any,
    es_rounds: int,
    eval_metric: str | None,
) -> FitResult:
    """LightGBM sklearn API with the early-stopping + recording callbacks."""
    import lightgbm as lgb

    lgb_metric = _LIGHTGBM_METRICS.get((eval_metric or "").lower(), eval_metric)
    recorded: dict = {}
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        eval_metric=lgb_metric,
        callbacks=[
            lgb.early_stopping(es_rounds, verbose=False),
            lgb.record_evaluation(recorded),
        ],
    )
    history = recorded.get("valid_0", {})
    metric_key = lgb_metric if lgb_metric in history else next(iter(history), None)
    curve = (
        normalise_learning_curve(history[metric_key], eval_metric or metric_key)
        if metric_key is not None
        else None
    )
    best_scores = getattr(model, "best_score_", {}).get("valid_0", {})
    best_score = best_scores.get(metric_key) if metric_key else None
    return FitResult(
        model=model,
        best_iteration=int(getattr(model, "best_iteration_", 0) or 0),
        best_score=float(best_score) if best_score is not None else None,
        learning_curve=curve,
    )


def _fit_catboost(
    model: Any,
    X_train: Any,
    y_train: Any,
    X_val: Any,
    y_val: Any,
    es_rounds: int,
    eval_metric: str | None,
    name_kwargs: dict,
) -> FitResult:
    """CatBoost ``fit(eval_set=…, early_stopping_rounds=…)``."""
    cb_metric = None
    if eval_metric is not None:
        cb_metric = _CATBOOST_METRICS.get(eval_metric.lower(), eval_metric)
        model.set_params(eval_metric=cb_metric)
    model.fit(
        X_train,
        y_train,
        eval_set=(X_val, y_val),
        early_stopping_rounds=es_rounds,
        verbose=False,
        **name_kwargs,
    )
    history = model.get_evals_result().get("validation", {})
    metric_key = cb_metric if cb_metric in history else next(iter(history), None)
    curve = (
        normalise_learning_curve(history[metric_key], eval_metric or metric_key)
        if metric_key is not None
        else None
    )
    best = model.get_best_score().get("validation", {}).get(metric_key)
    return FitResult(
        model=model,
        best_iteration=int(model.get_best_iteration() or 0),
        best_score=float(best) if best is not None else None,
        learning_curve=curve,
    )


def as_array(values: Any) -> np.ndarray:
    """``np.asarray`` helper for Series/arrays (keeps call sites short)."""
    return np.asarray(values, dtype=float)
