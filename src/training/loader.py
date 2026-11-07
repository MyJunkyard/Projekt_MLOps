"""
training/loader.py — model loading and the split-feature assembly (WS4 D4-h).

WS0 (stage 4, scheme B): training reads the materialised feature superset
(``{superset_dir}/features_{resolution}.parquet``) instead of a pre-split
``features.parquet``. All three superset files (parquet, schema sidecar,
manifest) are REQUIRED — a missing artifact is an actionable error pointing at
``make featurise``, never a silent fallback, because a half-materialised
superset must not train a model on the wrong columns.

The superset covers every enabled feature block. Each experiment narrows it
via ``features.select`` (groups and/or explicit columns), so the dropna
policy is *per selection*: rows are dropped only where the selected feature
columns (or the target) are NaN. That is what lets a selection without
weekly-scale lags keep rows a union-dropna artifact would discard.
"""

import importlib
import logging
from dataclasses import dataclass

import pandas as pd

from src.common.hashing import get_git_commit_hash
from src.common.schema import FeatureSchema
from src.common.selection import (
    drop_selected_nan_rows,
    open_superset,
    resolve_selection,
)
from src.common.splits import get_split_masks
from src.common.superset import selection_summary
from src.config.models import ModelConfig, PipelineConfig

MODULE_LOGGER_NAME = "src.training.loader"
logger = logging.getLogger(MODULE_LOGGER_NAME)

__all__ = [
    "FitOptions",
    "get_git_commit_hash",
    "load_model",
    "load_superset_features",
    "resolve_naive_period",
]


#: Default seasonal-naive lag (one weekly season) in native steps per temporal
#: resolution. One week expressed in the run's native step: 168 hours (hourly),
#: 7 days (daily), 1 week (weekly). Used by :func:`resolve_naive_period` when
#: no explicit ``evaluation.naive_period`` is supplied.
_NAIVE_PERIOD_DEFAULT_BY_RESOLUTION: dict[str, int] = {
    "hourly": 168,  # 7 days x 24 h
    "daily": 7,  # 7 days
    "weekly": 1,  # 1 week
}


def resolve_naive_period(resolution: str, naive_period: int | None = None) -> int:
    """Resolve the seasonal-naive lag in native time steps.

    ``naive_period`` is the seasonal-naive lag expressed in native steps for
    the run's ``temporal.resolution``. When it is not supplied, a default of
    one weekly season is chosen per resolution (168 h / 7 d / 1 wk).

    Guards: a zero/negative lag would make the rMAE/mASE denominator empty,
    so non-positive values raise instead of silently yielding NaN downstream
    (parent G9). An unknown resolution raises unless an explicit period is
    given.

    Args:
        resolution: ``temporal.resolution`` (``hourly``, ``daily``,
            ``weekly``).
        naive_period: Optional explicit seasonal-naive lag in native steps.
            Defaults to the per-resolution weekly-season default.

    Returns:
        The seasonal-naive lag in native steps (>= 1).

    Raises:
        ValueError: If the resolved period is not positive, or the resolution
            is unknown and no explicit ``naive_period`` is given.
    """
    if naive_period is None:
        try:
            naive_period = _NAIVE_PERIOD_DEFAULT_BY_RESOLUTION[resolution]
        except KeyError as exc:
            raise ValueError(
                f"Unknown temporal.resolution {resolution!r}; expected one of "
                f"{sorted(_NAIVE_PERIOD_DEFAULT_BY_RESOLUTION)} — or set "
                "naive_period explicitly."
            ) from exc
    naive_period = int(naive_period)
    if naive_period <= 0:
        raise ValueError(
            f"naive_period must be a positive int (got {naive_period!r}) — "
            "the seasonal-naive denominator would be empty (parent G9)."
        )
    return naive_period


@dataclass(frozen=True)
class FitOptions:
    """Options returned by :func:`load_model` for the caller to pass to ``fit``.

    ``early_stopping_rounds`` and ``eval_metric`` are popped from
    ``model_cfg.params`` before dynamic class construction (§4.5a / F1) so a
    future non-XGBoost experiment is never handed XGBoost-specific kwargs.
    ``objective`` is left in the params dict and forwarded by the model's own
    param handling (F6).

    ``main()`` consumes these options in its XGBoost training branch: when
    ``early_stopping_rounds`` is set it trains through the native Booster API
    (``xgboost.train`` with ``evals``/``early_stopping_rounds``/``eval_metric``
    in the params) and re-attaches the fitted state onto the sklearn wrapper
    (``_Booster``, ``best_iteration_``, ``best_score_``, ``evals_result_``);
    otherwise it falls back to the generic ``model.fit(X_train, y_train)``.

    Args:
        early_stopping_rounds: ES rounds popped from params, or ``None``.
        eval_metric: ES metric popped from params, or ``None``.
    """

    early_stopping_rounds: int | None = None
    eval_metric: str | None = None


def load_model(model_cfg: ModelConfig) -> tuple[object, FitOptions]:
    """Dynamically load a model class from its fully qualified name.

    Pops ``early_stopping_rounds`` and ``eval_metric`` from
    ``model_cfg.params`` **before** construction (§4.5a / F1), returning them
    in a :class:`FitOptions` so the caller decides how to pass them to ``fit``.
    ``objective`` stays in the params dict (F6).

    Example: "sklearn.dummy.DummyRegressor" → sklearn.dummy.DummyRegressor

    Args:
        model_cfg: ``ModelConfig`` with ``type`` (dotted path) and
            ``params`` (constructor kwargs).

    Returns:
        ``(model, fit_options)`` — the instantiated model and the popped
        early-stopping options.

    Raises:
        ImportError: If the module path cannot be imported.
        AttributeError: If the class name is not found in the module.
    """
    params = dict(model_cfg.params)
    early_stopping_rounds = params.pop("early_stopping_rounds", None)
    eval_metric = params.pop("eval_metric", None)

    module_path, class_name = model_cfg.type.rsplit(".", 1)
    module = importlib.import_module(module_path)
    model_class = getattr(module, class_name)
    model = model_class(**params)

    fit_options = FitOptions(
        early_stopping_rounds=early_stopping_rounds,
        eval_metric=eval_metric,
    )
    return model, fit_options


def load_superset_features(
    cfg: PipelineConfig,
) -> tuple[
    list[pd.DataFrame],
    list[pd.DataFrame],
    list[str],
    FeatureSchema,
    pd.DataFrame,
]:
    """Open the superset, apply the selection, and build the split matrices.

    Args:
        cfg: Loaded pipeline configuration.

    Returns:
        ``(X_splits, y_splits, feature_cols, subset_schema, clean_frame)``
        where ``X_splits``/``y_splits`` are ``[train, val, test]`` and
        ``subset_schema`` is the superset schema narrowed to the selection
        (logged to MLflow as the per-run model-instance link, decision D-c).
    """
    frame, schema = open_superset(cfg)
    feature_cols = resolve_selection(schema, cfg.features.select)
    logger.info(
        "Feature selection: %s",
        selection_summary(cfg.features.select, feature_cols),
    )

    clean = drop_selected_nan_rows(frame, feature_cols, cfg.data.target_col)
    subset_schema = schema.subset(feature_cols)

    train_mask, val_mask, test_mask = get_split_masks(clean, cfg.data)
    X = clean[feature_cols]
    y = clean[cfg.data.target_col]
    X_splits = [X[train_mask], X[val_mask], X[test_mask]]
    y_splits = [y[train_mask], y[val_mask], y[test_mask]]

    for name, part in zip(("train", "val", "test"), X_splits, strict=True):
        logger.debug("X_%s: %s", name, part.shape)

    return X_splits, y_splits, feature_cols, subset_schema, clean
