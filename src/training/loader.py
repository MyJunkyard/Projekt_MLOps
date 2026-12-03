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

import numpy as np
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
from src.training.horizon import (
    STEP_BY_RESOLUTION,
    build_horizon_targets,
    horizon_valid_mask,
)

MODULE_LOGGER_NAME = "src.training.loader"
logger = logging.getLogger(MODULE_LOGGER_NAME)

__all__ = [
    "FitOptions",
    "HorizonBundle",
    "build_horizon_bundle",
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
    so non-positive values raise instead of silently yielding NaN
    downstream. An unknown resolution raises unless an explicit period is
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
            "the seasonal-naive denominator would be empty."
        )
    return naive_period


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


@dataclass(frozen=True)
class HorizonBundle:
    """Multi-step data for the ``direct`` / ``shared`` / ``native`` strategies.

    Returned by :func:`load_superset_features` for every strategy except
    ``single_step`` (which keeps its 5-tuple). Built by
    :func:`build_horizon_bundle`, which evaluation reuses for the test split.

    Attributes:
        X: Per split ``[train, val, test]``: features of the **valid**
            origins (see ``training.horizon.horizon_valid_mask``), original
            index kept.
        Y: Per split: ``y_h1 … y_hH`` targets of those origins.
        origin_ts: Per split: the origin timestamps.
        feature_cols: Selected feature columns (no ``horizon_step``).
        subset_schema: Superset schema narrowed to the selection.
        clean_frame: The per-selection NaN-dropped frame (all rows).
        split_masks: ``(train, val, test)`` boolean masks over ``clean_frame``.
        valid: Boolean mask over ``clean_frame`` of valid origins.
        strategy: ``"direct"``, ``"shared"`` or ``"native"``.
        horizon: Number of steps H.
        step: One native period.
        target_by_ts: The full superset target indexed by timestamp (NaN
            dropped) — the history the naive baselines forecast from.
    """

    X: list[pd.DataFrame]
    Y: list[pd.DataFrame]
    origin_ts: list[pd.Series]
    feature_cols: list[str]
    subset_schema: FeatureSchema
    clean_frame: pd.DataFrame
    split_masks: tuple[np.ndarray, np.ndarray, np.ndarray]
    valid: np.ndarray
    strategy: str
    horizon: int
    step: pd.Timedelta
    target_by_ts: pd.Series

    @property
    def row_counts(self) -> dict[str, int]:
        """Valid origins per split (logged as ``n_rows_*``)."""
        return {
            name: int(len(part))
            for name, part in zip(("train", "val", "test"), self.X, strict=True)
        }


def build_horizon_bundle(
    frame: pd.DataFrame,
    clean: pd.DataFrame,
    feature_cols: list[str],
    subset_schema: FeatureSchema,
    cfg: PipelineConfig,
) -> HorizonBundle:
    """Build the multi-step bundle from a (clean) superset frame.

    Args:
        frame: The full superset (targets are looked up here, by timestamp,
            so a future target exists even when that row's features are NaN).
        clean: ``frame`` after the per-selection NaN drop (the origins).
        feature_cols: Selected feature columns.
        subset_schema: Schema of the selection.
        cfg: Pipeline config (target, splits, resolution, horizon, strategy).

    Returns:
        The :class:`HorizonBundle`.
    """
    horizon = cfg.temporal.horizon
    step = STEP_BY_RESOLUTION[cfg.temporal.resolution]
    target_col = cfg.data.target_col
    target_by_ts = frame.set_index("timestamp")[target_col].dropna()

    origin_ts_all = clean["timestamp"]
    targets = build_horizon_targets(origin_ts_all, target_by_ts, step, horizon)
    valid = horizon_valid_mask(origin_ts_all, targets, step, horizon, cfg.data)
    split_masks = get_split_masks(clean, cfg.data)

    X_parts, Y_parts, ts_parts = [], [], []
    for mask in split_masks:
        keep = mask & valid
        X_parts.append(clean.loc[keep, feature_cols])
        Y_parts.append(targets.loc[keep])
        ts_parts.append(origin_ts_all[keep])
    dropped = int((~valid).sum())
    logger.info(
        "Horizon bundle (%s, H=%d): %d valid origins, %d dropped (targets "
        "missing or crossing a split boundary)",
        cfg.temporal.strategy,
        horizon,
        int(valid.sum()),
        dropped,
    )
    return HorizonBundle(
        X=X_parts,
        Y=Y_parts,
        origin_ts=ts_parts,
        feature_cols=list(feature_cols),
        subset_schema=subset_schema,
        clean_frame=clean,
        split_masks=split_masks,
        valid=valid,
        strategy=cfg.temporal.strategy,
        horizon=horizon,
        step=step,
        target_by_ts=target_by_ts,
    )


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
    return build_horizon_bundle(frame, clean, feature_cols, subset_schema, cfg)
