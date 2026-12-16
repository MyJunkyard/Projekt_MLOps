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

from src.common.clock import SLOTS_PER_DAY, market_tz
from src.common.columns import DELIVERY_DATE_COL, SLOT_COL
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
from src.training.baselines import target_lookup
from src.training.horizon import (
    HorizonGrid,
    HorizonSplit,
    StepLayout,
    assemble_grid,
    lead0_steps,
    split_grid,
    step_layout,
)

MODULE_LOGGER_NAME = "src.training.loader"
logger = logging.getLogger(MODULE_LOGGER_NAME)

__all__ = [
    "FitOptions",
    "HorizonBundle",
    "build_horizon_bundle",
    "get_git_commit_hash",
    "lead0_view",
    "load_model",
    "load_superset_features",
    "resolve_naive_period",
    "row_naive_lag",
    "target_publication_lag",
]


#: Default seasonal-naive season (one week) in origin periods per resolution:
#: 7 days at hourly and daily resolution, 1 week at weekly. Used by
#: :func:`resolve_naive_period` when no explicit ``evaluation.naive_period``
#: is supplied.
_NAIVE_PERIOD_DEFAULT_BY_RESOLUTION: dict[str, int] = {
    "hourly": 7,
    "daily": 7,
    "weekly": 1,
}


def resolve_naive_period(resolution: str, naive_period: int | None = None) -> int:
    """Resolve the seasonal-naive season in origin periods.

    The season is counted on the origin grid — days at hourly and daily
    resolution, weeks at weekly — which is also the grid of every per-step
    series of a multi-step run. When it is not supplied, one week is used.

    Args:
        resolution: ``temporal.resolution`` (``hourly``, ``daily``,
            ``weekly``).
        naive_period: Optional explicit season in origin periods.

    Returns:
        The season in origin periods (>= 1).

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


def row_naive_lag(resolution: str, naive_period: int) -> int:
    """The seasonal-naive lag in superset rows (24 slots per day at hourly).

    Metrics on a series of superset rows (``single_step`` runs, the lead-0
    analysis view) compare each row with the row ``naive_period`` origin
    periods earlier; at hourly resolution that is ``24 * naive_period`` rows.
    """
    return naive_period * SLOTS_PER_DAY if resolution == "hourly" else naive_period


def target_publication_lag(cfg: PipelineConfig) -> int | None:
    """When the period target of the day before the origin is known.

    ``None`` when every value is known (prices); the load's publication delay
    when a daily/weekly target is load-weighted (``common.clock.fresh_lag``).
    """
    if cfg.temporal.effective_target_aggregation == "load_weighted":
        return cfg.features.external.load.availability_lag_hours
    return None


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
        parts: ``[train, val, test]`` valid origins (``training.horizon``).
        grid: Every origin before splitting (sequence models read it).
        layout: Lead and slot of each step.
        feature_cols: Selected feature columns (no ``horizon_step``).
        subset_schema: Superset schema narrowed to the selection.
        frame: The full superset.
        strategy: ``"direct"``, ``"shared"`` or ``"native"``.
        tz: Market timezone.
        history: The period target by ``(delivery_date, slot)`` — what the
            naive baselines forecast from.
        target_lag: Publication delay of the period target
            (:func:`target_publication_lag`).
    """

    parts: list[HorizonSplit]
    grid: HorizonGrid
    layout: StepLayout
    feature_cols: list[str]
    subset_schema: FeatureSchema
    frame: pd.DataFrame
    strategy: str
    tz: str
    history: pd.Series
    target_lag: int | None

    @property
    def horizon(self) -> int:
        """Number of steps H."""
        return self.layout.horizon

    @property
    def row_counts(self) -> dict[str, int]:
        """Valid origins per split (logged as ``n_rows_*``)."""
        return {
            name: len(part)
            for name, part in zip(("train", "val", "test"), self.parts, strict=True)
        }


def build_horizon_bundle(
    frame: pd.DataFrame,
    feature_cols: list[str],
    subset_schema: FeatureSchema,
    cfg: PipelineConfig,
) -> HorizonBundle:
    """Build the multi-step bundle from the superset.

    Args:
        frame: The full superset (NaN rows kept; an origin with a NaN in any
            selected feature of any step, or in any target, is dropped).
        feature_cols: Selected feature columns.
        subset_schema: Schema of the selection (alignments).
        cfg: Pipeline config (target, splits, resolution, horizon, strategy).

    Returns:
        The :class:`HorizonBundle`.
    """
    layout = step_layout(cfg.temporal.resolution, cfg.temporal.horizon)
    tz = market_tz(cfg.data.entsoe.bidding_zone)
    target_col = cfg.data.target_col
    grid = assemble_grid(
        frame, feature_cols, subset_schema, target_col, layout, cfg.data
    )
    parts = [split_grid(grid, split, tz) for split in (0, 1, 2)]
    logger.info(
        "Horizon bundle (%s, H=%d): %d valid origins, %d dropped (missing values "
        "or crossing a split boundary)",
        cfg.temporal.strategy,
        layout.horizon,
        int(grid.valid.sum()),
        int((~grid.valid).sum()),
    )
    return HorizonBundle(
        parts=parts,
        grid=grid,
        layout=layout,
        feature_cols=list(feature_cols),
        subset_schema=subset_schema,
        frame=frame,
        strategy=cfg.temporal.strategy,
        tz=tz,
        history=target_lookup(frame, target_col),
        target_lag=target_publication_lag(cfg),
    )


def lead0_view(
    bundle: HorizonBundle, split: int, Y_pred: np.ndarray
) -> tuple[pd.DataFrame, np.ndarray]:
    """The superset rows of the origins' own periods, with their forecasts.

    The steps with lead 0 target the origin's own period(s) — the 24 hours of
    the delivery day at hourly resolution. Their features are exactly the
    superset rows ``(O, slot)``, which is what the residual analysis needs.

    Args:
        bundle: The horizon bundle.
        split: 0 train, 1 val, 2 test.
        Y_pred: ``(n, H)`` forecasts of that split.

    Returns:
        ``(rows, y_pred)`` ordered by origin, then step.
    """
    part = bundle.parts[split]
    steps = lead0_steps(bundle.layout)
    keyed = bundle.frame.set_index([DELIVERY_DATE_COL, SLOT_COL])
    dates = np.repeat(pd.DatetimeIndex(part.origin_dates).to_numpy(), len(steps))
    slots = np.tile(bundle.layout.slot[steps], len(part))
    rows = keyed.loc[pd.MultiIndex.from_arrays([dates, slots])].reset_index()
    return rows, np.asarray(Y_pred, dtype=float)[:, steps].ravel()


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
