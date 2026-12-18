"""training/loader.py — model loading and the split-feature assembly.

Training reads the materialised feature superset
(``{superset_dir}/features_{resolution}.parquet``). All three superset files
(parquet, schema sidecar, manifest) are REQUIRED — a missing artifact is an
actionable error pointing at ``make featurise``, never a silent fallback,
because a half-materialised superset must not train a model on the wrong
columns.

The superset covers every enabled feature block. Each experiment narrows it
via ``features.select`` (families and/or explicit columns), so the dropna
policy is *per selection*: rows are dropped only where the selected feature
columns (or the target) are NaN. That is what lets a selection without
weekly-scale lags keep rows a union-dropna artifact would discard.
"""

import importlib
import logging
from dataclasses import dataclass
from typing import Any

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
from src.modeling.bundle import HorizonBundle, build_horizon_bundle

MODULE_LOGGER_NAME = "src.training.loader"
logger = logging.getLogger(MODULE_LOGGER_NAME)

__all__ = [
    "FitOptions",
    "get_git_commit_hash",
    "load_model",
    "load_superset_features",
]


@dataclass(frozen=True)
class FitOptions:
    """Options returned by :func:`load_model` for the caller to pass to ``fit``.

    ``early_stopping_rounds`` and ``eval_metric`` are popped from
    ``model_cfg.params`` before dynamic class construction so a non-XGBoost
    model is never handed XGBoost-specific kwargs. ``objective`` is left in
    the params dict and forwarded by the model's own param handling.

    ``training.fitting.fit_model`` consumes these options and dispatches
    early stopping per model family; without ``early_stopping_rounds`` it
    calls the generic ``model.fit(X_train, y_train)``.

    Attributes:
        early_stopping_rounds: ES rounds popped from params, or ``None``.
        eval_metric: ES metric popped from params, or ``None``.
    """

    early_stopping_rounds: int | None = None
    eval_metric: str | None = None


def load_model(model_cfg: ModelConfig) -> tuple[Any, FitOptions]:
    """Dynamically load a model class from its fully qualified name.

    Pops ``early_stopping_rounds`` and ``eval_metric`` from
    ``model_cfg.params`` **before** construction, returning them
    in a :class:`FitOptions` so the caller decides how to pass them to ``fit``.
    ``objective`` stays in the params dict.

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
] | HorizonBundle:
    """Open the superset, apply the selection, and build the split matrices.

    For ``single_step`` strategy, returns a 5-tuple.
    For multi-step strategies, returns a :class:`HorizonBundle`.

    Args:
        cfg: Loaded pipeline configuration.

    Returns:
        For ``single_step``: ``(X_splits, y_splits, feature_cols,
        subset_schema, clean_frame)`` where ``X_splits``/``y_splits`` are
        ``[train, val, test]``.

        For ``direct`` / ``shared`` / ``native``: a :class:`HorizonBundle`
        (``shared`` stacking happens in ``training.main``).
    """
    frame, schema = open_superset(cfg)
    feature_cols = resolve_selection(schema, cfg.features.select)
    logger.info(
        "Feature selection: %s",
        selection_summary(cfg.features.select, feature_cols),
    )

    clean = drop_selected_nan_rows(frame, feature_cols, cfg.data.target_col)
    subset_schema = schema.subset(feature_cols)

    if cfg.temporal.strategy == "single_step":
        train_mask, val_mask, test_mask = get_split_masks(clean, cfg.data)
        X = clean[feature_cols]
        y = clean[cfg.data.target_col]
        X_splits = [X[train_mask], X[val_mask], X[test_mask]]
        y_splits = [y[train_mask], y[val_mask], y[test_mask]]

        for name, part in zip(("train", "val", "test"), X_splits, strict=True):
            logger.debug("X_%s: %s", name, part.shape)

        return X_splits, y_splits, feature_cols, subset_schema, clean

    # Multi-step strategies (direct / shared / native): one bundle shape.
    return build_horizon_bundle(frame, feature_cols, subset_schema, cfg)
