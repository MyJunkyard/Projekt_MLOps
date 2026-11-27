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
from src.training.horizon import (
    build_horizon_targets,
    drop_split_tail,
    stack_shared_horizon,
)

MODULE_LOGGER_NAME = "src.training.loader"
logger = logging.getLogger(MODULE_LOGGER_NAME)

__all__ = [
    "FitOptions",
    "HorizonBundle",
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


@dataclass(frozen=True)
class HorizonBundle:
    """Container for multi-step horizon targets (WS1).

    Returned by :func:`load_superset_features` when
    ``cfg.temporal.strategy`` is ``"direct"`` or ``"shared"``. The
    ``single_step`` strategy keeps the existing 5-tuple return.

    Attributes:
        X: Feature matrix (aligned to horizon targets for ``direct``,
            or stacked for ``shared``).
        y_splits: Per-horizon-target splits for ``direct``
            (list of ``[y_h1, …, y_hH]`` per split), or a single stacked
            ``y`` for ``shared``.
        feature_cols: Selected feature column names.
        subset_schema: Superset schema narrowed to the selection.
        clean_frame: The full clean frame (for predictions artifacts).
        strategy: ``"direct"`` or ``"shared"``.
        horizon: Number of ahead steps (H).
        split_end_indices: Exclusive end indices of train/val/test in the
            full frame, used by ``drop_split_tail``.
    """

    X: pd.DataFrame
    y_splits: list[list[pd.Series]] | pd.Series
    feature_cols: list[str]
    subset_schema: FeatureSchema
    clean_frame: pd.DataFrame
    strategy: str
    horizon: int
    split_end_indices: tuple[int, int, int]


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
] | HorizonBundle:
    """Open the superset, apply the selection, and build the split matrices.

    For ``single_step`` strategy, returns the existing 5-tuple unchanged.
    For ``direct`` / ``shared`` strategies, returns a :class:`HorizonBundle`
    with per-horizon targets or the stacked dataset.

    Args:
        cfg: Loaded pipeline configuration.

    Returns:
        For ``single_step``: ``(X_splits, y_splits, feature_cols,
        subset_schema, clean_frame)`` where ``X_splits``/``y_splits`` are
        ``[train, val, test]``.

        For ``direct`` / ``shared``: a :class:`HorizonBundle` with the
        strategy-specific target layout.
    """
    frame, schema = open_superset(cfg)
    feature_cols = resolve_selection(schema, cfg.features.select)
    logger.info(
        "Feature selection: %s",
        selection_summary(cfg.features.select, feature_cols),
    )

    clean = drop_selected_nan_rows(frame, feature_cols, cfg.data.target_col)
    subset_schema = schema.subset(feature_cols)

    strategy = cfg.temporal.strategy
    horizon = cfg.temporal.horizon

    if strategy == "single_step":
        train_mask, val_mask, test_mask = get_split_masks(clean, cfg.data)
        X = clean[feature_cols]
        y = clean[cfg.data.target_col]
        X_splits = [X[train_mask], X[val_mask], X[test_mask]]
        y_splits = [y[train_mask], y[val_mask], y[test_mask]]

        for name, part in zip(("train", "val", "test"), X_splits, strict=True):
            logger.debug("X_%s: %s", name, part.shape)

        return X_splits, y_splits, feature_cols, subset_schema, clean

    # --- Multi-step horizon strategies (WS1) ---
    # Build horizon targets on the full clean frame before splitting
    # (mirrors the lag-block ordering rule).
    clean = build_horizon_targets(clean, cfg.data.target_col, horizon)

    train_mask, val_mask, test_mask = get_split_masks(clean, cfg.data)
    split_end_indices = (
        int(train_mask.sum()),
        int(train_mask.sum() + val_mask.sum()),
        int(train_mask.sum() + val_mask.sum() + test_mask.sum()),
    )

    X = clean[feature_cols]

    if strategy == "direct":
        # Per-horizon targets: y_h1 … y_hH, each split independently.
        y_cols = [f"y_h{h}" for h in range(1, horizon + 1)]
        y_cols_splits: list[list[pd.Series]] = []
        for mask in (train_mask, val_mask, test_mask):
            y_cols_splits.append([clean.loc[mask, c] for c in y_cols])
        # Trim split tails so no horizon target crosses a boundary.
        trimmed_X_splits: list[pd.DataFrame] = []
        trimmed_y_splits: list[list[pd.Series]] = []
        for mask, end_idx, y_split in zip(
            (train_mask, val_mask, test_mask),
            split_end_indices,
            y_cols_splits,
            strict=True,
        ):
            X_part = X[mask]
            for h_idx in range(horizon):
                X_part, y_split[h_idx] = drop_split_tail(
                    X_part, y_split[h_idx], end_idx, horizon
                )
            trimmed_X_splits.append(X_part)
            trimmed_y_splits.append(y_split)

        for name, part in zip(("train", "val", "test"), trimmed_X_splits, strict=True):
            logger.debug("X_%s: %s", name, part.shape)

        return HorizonBundle(
            X=pd.concat(trimmed_X_splits, ignore_index=True),
            y_splits=trimmed_y_splits,
            feature_cols=feature_cols,
            subset_schema=subset_schema,
            clean_frame=clean,
            strategy="direct",
            horizon=horizon,
            split_end_indices=split_end_indices,
        )

    if strategy == "shared":
        # Stacked dataset: one row per (t, h) with horizon_step feature.
        stacked = stack_shared_horizon(
            clean, cfg.data.target_col, horizon
        )
        # feature_cols + horizon_step are the model inputs.
        stacked_feature_cols = list(feature_cols) + ["horizon_step"]
        X_stacked = stacked[stacked_feature_cols]
        y_stacked = stacked["y"]

        # Map stacked rows back to splits using timestamp boundaries.
        train_mask, val_mask, test_mask = get_split_masks(clean, cfg.data)
        train_end = clean.loc[train_mask, "timestamp"].max()
        val_end = clean.loc[val_mask, "timestamp"].max()

        def _stack_mask(
            df_stacked: pd.DataFrame, end_ts: pd.Timestamp | None
        ) -> pd.Series:
            ts = df_stacked["timestamp"]
            if end_ts is None:
                return ts <= train_end
            return (ts > train_end) & (ts <= end_ts)

        train_s_mask = _stack_mask(X_stacked, train_end)
        val_s_mask = _stack_mask(X_stacked, val_end)
        test_s_mask = ~train_s_mask & ~val_s_mask

        X_splits = [
            X_stacked[train_s_mask],
            X_stacked[val_s_mask],
            X_stacked[test_s_mask],
        ]
        y_splits = [
            y_stacked[train_s_mask],
            y_stacked[val_s_mask],
            y_stacked[test_s_mask],
        ]

        for name, part in zip(("train", "val", "test"), X_splits, strict=True):
            logger.debug("X_%s: %s", name, part.shape)

        return HorizonBundle(
            X=pd.concat(X_splits, ignore_index=True),
            y_splits=pd.concat(y_splits, ignore_index=True),
            feature_cols=stacked_feature_cols,
            subset_schema=subset_schema,
            clean_frame=clean,
            strategy="shared",
            horizon=horizon,
            split_end_indices=split_end_indices,
        )

    raise ValueError(
        f"Unknown temporal.strategy {strategy!r}; expected one of "
        f"'single_step', 'direct', 'shared'"
    )
