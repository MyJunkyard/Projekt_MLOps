"""modeling/horizon.py — Origins, steps and the (origin, step) feature assembly.

Pure helpers shared by training and evaluation for the multi-step strategies
(``direct``, ``shared``, ``native``).

**Origins.** A forecast origin is one period ``O`` of the superset's origin
grid — a local delivery day at hourly and daily resolution, a delivery week at
weekly — identified by its first delivery date. Its origin time is 12:00 local
on the day before (``common.clock.origin_utc``).

**Steps.** Step ``s = 1..H`` of an origin targets one superset row
``(T, slot)`` (:class:`StepLayout`):

- hourly: ``lead = (s - 1) // 24`` days, ``slot = (s - 1) % 24``
  (``H`` is a whole number of days, 24..168);
- daily / weekly: ``lead = s - 1`` periods, ``slot = 0``;

with ``T = O + lead`` periods. Step 1..24 of an hourly origin are the 24 hours
of ``O`` itself — the day-ahead auction.

**Features of (O, s).** Every superset row holds the features of its own
period as known at its own origin (lead 0). A step with ``lead > 0`` takes
each feature from the row its ``alignment`` names
(``common.schema.Alignment``): ``origin`` from ``(O, slot)``, ``target`` from
``(T, slot)``, ``weekly`` from the latest week of ``T`` still known at ``O``.
Lookups are by key, never by position, so missing periods yield NaN and the
origin is dropped instead of shifting values.

**No leakage across splits.** An origin is kept only when every step has a
finite target and finite features and its last target period lies in the
origin's split.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.common.clock import DAYS_PER_PERIOD, SLOTS_PER_DAY, fresh_lag, origin_utc
from src.common.columns import (
    DELIVERY_DATE_COL,
    HORIZON_STEP_COL,
    SLOT_COL,
    TIMESTAMP_COL,
    Y_PRED_COL,
    Y_TRUE_COL,
)
from src.common.metrics import compute_metrics
from src.common.schema import ColumnRole, ColumnSpec, FeatureSchema
from src.common.splits import split_ids_for_dates
from src.config.models import DataConfig

#: Longest hourly horizon: 7 delivery days.
MAX_HOURLY_HORIZON = 7 * SLOTS_PER_DAY

#: Periods in one week per resolution (the step of ``weekly`` alignment).
_PERIODS_PER_WEEK: dict[str, int] = {"hourly": 7, "daily": 7, "weekly": 1}


def validate_horizon(resolution: str, horizon: int) -> None:
    """Check that ``horizon`` fits the origin grid of ``resolution``.

    Raises:
        ValueError: If ``horizon`` < 1, or at hourly resolution is not a whole
            number of delivery days between 24 and 168.
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if resolution == "hourly" and (
        horizon % SLOTS_PER_DAY or horizon > MAX_HOURLY_HORIZON
    ):
        raise ValueError(
            "an hourly day-ahead horizon covers whole delivery days: "
            f"temporal.horizon must be 24, 48, ..., {MAX_HOURLY_HORIZON}, "
            f"got {horizon}"
        )


@dataclass(frozen=True)
class StepLayout:
    """Lead and slot of every step of an origin.

    Attributes:
        resolution: Temporal resolution.
        lead: ``(H,)`` lead of each step in origin periods (days at
            hourly/daily, weeks at weekly).
        slot: ``(H,)`` slot (local hour) of each step's target period.
    """

    resolution: str
    lead: np.ndarray
    slot: np.ndarray

    @property
    def horizon(self) -> int:
        """Number of steps H."""
        return len(self.lead)

    @property
    def period(self) -> pd.Timedelta:
        """Length of one origin period."""
        return pd.Timedelta(days=DAYS_PER_PERIOD[self.resolution])


def step_layout(resolution: str, horizon: int) -> StepLayout:
    """Build the :class:`StepLayout` of ``horizon`` steps (see the module docs).

    Raises:
        ValueError: If the horizon does not fit the resolution
            (:func:`validate_horizon`).
    """
    validate_horizon(resolution, horizon)
    steps = np.arange(horizon)
    if resolution == "hourly":
        return StepLayout(resolution, steps // SLOTS_PER_DAY, steps % SLOTS_PER_DAY)
    return StepLayout(resolution, steps, np.zeros(horizon, dtype=np.int64))


def target_columns(horizon: int) -> list[str]:
    """``["y_h1", …, "y_hH"]``."""
    return [f"y_h{h}" for h in range(1, horizon + 1)]


def _publication_lag(spec: ColumnSpec, target_col: str) -> int | None:
    """``None`` for price features (every price of D-1 is known), else the delay."""
    if spec.derived_from == [target_col]:
        return None
    return spec.availability_lag_hours


def source_offset(
    spec: ColumnSpec, layout: StepLayout, step: int, target_col: str
) -> int:
    """Periods between a step's target period and the row its feature is read from.

    Args:
        spec: The feature column's spec (``alignment`` decides).
        layout: The step layout.
        step: 0-based step index.
        target_col: The target column (price features are known up to D-1).

    Returns:
        ``k`` such that the feature of step ``step`` is read at ``T - k``
        periods, same slot.

    Raises:
        ValueError: If the column has no alignment, or a ``weekly`` column
            appears at weekly resolution.
    """
    lead = int(layout.lead[step])
    if spec.alignment == "target":
        return 0
    if spec.alignment == "origin":
        return lead
    if spec.alignment == "weekly":
        week = _PERIODS_PER_WEEK[layout.resolution]
        if week == 1:
            raise ValueError(
                f"weekly-aligned feature {spec.name!r} at weekly resolution"
            )
        fresh = int(
            fresh_lag(
                layout.resolution,
                int(layout.slot[step]),
                _publication_lag(spec, target_col),
            )
        )
        total = week * -(-(lead + fresh) // week)  # ceil to whole weeks
        return total - week
    raise ValueError(
        f"feature {spec.name!r} has no alignment — re-run `make featurise`"
    )


@dataclass(frozen=True)
class HorizonGrid:
    """Every origin of a frame with its H steps, before splitting.

    Attributes:
        origin_dates: ``(n,)`` first delivery date of each origin.
        X_steps: ``H`` feature frames (``n`` rows each, RangeIndex).
        Y: ``(n, H)`` targets.
        target_ts: ``(n, H)`` UTC start of each step's target period (naive).
        target_dates: ``(n, H)`` delivery date of each step's target period.
        valid: ``(n,)`` origins with every target and feature finite and the
            last target in the origin's split.
        split: ``(n,)`` split id of each origin (0 train, 1 val, 2 test).
    """

    origin_dates: pd.DatetimeIndex
    X_steps: list[pd.DataFrame]
    Y: np.ndarray
    target_ts: np.ndarray
    target_dates: np.ndarray
    valid: np.ndarray
    split: np.ndarray


def assemble_grid(
    frame: pd.DataFrame,
    feature_cols: Sequence[str],
    schema: FeatureSchema,
    target_col: str,
    layout: StepLayout,
    data: DataConfig,
) -> HorizonGrid:
    """Assemble the features and targets of every ``(origin, step)``.

    Args:
        frame: The superset (``delivery_date``, ``slot``, ``timestamp``, the
            target and the features); NaN rows are allowed.
        feature_cols: Selected feature columns.
        schema: Superset schema (alignments, publication delays).
        target_col: The target column.
        layout: The step layout.
        data: ``DataConfig`` (split boundaries).

    Returns:
        The :class:`HorizonGrid` over every delivery date of ``frame``.
    """
    keyed = frame.set_index([DELIVERY_DATE_COL, SLOT_COL]).sort_index()
    # Steps past the end of the data are NaN after reindexing; a bool column
    # would become ``object`` there, so flags are 0/1 floats on every step.
    flags = [c for c in feature_cols if pd.api.types.is_bool_dtype(keyed[c])]
    if flags:
        keyed = keyed.astype(dict.fromkeys(flags, float))
    origins = pd.DatetimeIndex(keyed.index.get_level_values(0).unique())
    n, horizon = len(origins), layout.horizon
    Y = np.full((n, horizon), np.nan)
    target_ts = np.empty((n, horizon), dtype="datetime64[ns]")
    target_dates = np.empty((n, horizon), dtype="datetime64[ns]")
    finite = np.ones(n, dtype=bool)
    X_steps: list[pd.DataFrame] = []
    for h in range(horizon):
        slot = int(layout.slot[h])
        targets = origins + int(layout.lead[h]) * layout.period
        keys = pd.MultiIndex.from_arrays([targets, np.full(n, slot)])
        at_target = keyed.reindex(keys)
        Y[:, h] = at_target[target_col].to_numpy(dtype=float)
        stamps = pd.DatetimeIndex(at_target[TIMESTAMP_COL])
        target_ts[:, h] = (stamps.tz_convert(None) if stamps.tz else stamps).to_numpy()
        target_dates[:, h] = targets.to_numpy()
        by_offset: dict[int, list[str]] = {}
        for col in feature_cols:
            offset = source_offset(schema.columns[col], layout, h, target_col)
            by_offset.setdefault(offset, []).append(col)
        parts = []
        for offset, cols in by_offset.items():
            sources = targets - offset * layout.period
            rows = keyed[cols].reindex(
                pd.MultiIndex.from_arrays([sources, np.full(n, slot)])
            )
            parts.append(rows.reset_index(drop=True))
        X_h = (
            pd.concat(parts, axis=1)[list(feature_cols)]
            if parts
            else pd.DataFrame(index=range(n))
        )
        X_steps.append(X_h)
        finite &= X_h.notna().all(axis=1).to_numpy()
    finite &= np.isfinite(Y).all(axis=1)
    split = split_ids_for_dates(origins, data)
    last_split = split_ids_for_dates(target_dates[:, -1], data)
    return HorizonGrid(
        origin_dates=origins,
        X_steps=X_steps,
        Y=Y,
        target_ts=target_ts,
        target_dates=target_dates,
        valid=finite & (split == last_split),
        split=split,
    )


@dataclass(frozen=True)
class HorizonSplit:
    """The valid origins of one split.

    Attributes:
        origin_dates: ``(n,)`` first delivery dates of the origins.
        origin_ts: ``(n,)`` origin times (12:00 local on the day before), UTC.
        X_steps: ``H`` feature frames of ``n`` rows (RangeIndex).
        Y: ``y_h1 … y_hH`` targets (``n`` rows).
        target_ts: ``(n, H)`` UTC start of each target period (naive).
        target_dates: ``(n, H)`` delivery date of each target period.
    """

    origin_dates: pd.Series
    origin_ts: pd.Series
    X_steps: list[pd.DataFrame]
    Y: pd.DataFrame
    target_ts: np.ndarray
    target_dates: np.ndarray

    def __len__(self) -> int:
        return len(self.origin_dates)


def split_grid(grid: HorizonGrid, split: int, tz: str) -> HorizonSplit:
    """The valid origins of ``split`` (0 train, 1 val, 2 test)."""
    keep = grid.valid & (grid.split == split)
    dates = grid.origin_dates[keep]
    horizon = grid.Y.shape[1]
    return HorizonSplit(
        origin_dates=pd.Series(dates),
        origin_ts=pd.Series(origin_utc(dates, tz)),
        X_steps=[X[keep].reset_index(drop=True) for X in grid.X_steps],
        Y=pd.DataFrame(grid.Y[keep], columns=target_columns(horizon)),
        target_ts=grid.target_ts[keep],
        target_dates=grid.target_dates[keep],
    )


def stack_shared(
    X_steps: Sequence[pd.DataFrame], Y: pd.DataFrame
) -> tuple[pd.DataFrame, pd.Series]:
    """Stack one split into the ``(origin, step)`` dataset of ``shared``.

    Stacking happens **per split** (on its valid origins), so a stacked row
    can never carry a target from another split.

    Args:
        X_steps: The H per-step feature frames (``n`` rows each).
        Y: Their ``y_h1 … y_hH`` targets (``n`` rows).

    Returns:
        ``(X_stacked, y_stacked)`` with ``n * H`` rows ordered by step then
        origin; ``X_stacked`` gains an integer ``horizon_step`` column (1..H).
    """
    parts_y = [
        Y[f"y_h{h}"].reset_index(drop=True) for h in range(1, len(X_steps) + 1)
    ]
    return (
        stack_shared_features(X_steps),
        pd.concat(parts_y, ignore_index=True).rename("y"),
    )


def stack_shared_features(X_steps: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """The feature half of :func:`stack_shared` (no targets needed).

    Args:
        X_steps: The H per-step feature frames (``n`` rows each).

    Returns:
        ``n * H`` rows ordered by step then origin, with an integer
        ``horizon_step`` column (1..H).
    """
    # concat, not assign: a step frame is joined from many column blocks,
    # and inserting into it would warn about fragmentation.
    parts = [
        pd.concat(
            [
                X.reset_index(drop=True),
                pd.DataFrame({HORIZON_STEP_COL: np.full(len(X), h, dtype=np.int64)}),
            ],
            axis=1,
        )
        for h, X in enumerate(X_steps, start=1)
    ]
    return pd.concat(parts, ignore_index=True)


def unstack_shared(
    y_stacked_pred: np.ndarray, n_origins: int, horizon: int
) -> np.ndarray:
    """Inverse of :func:`stack_shared` for predictions: ``(n*H,) -> (n, H)``."""
    return np.asarray(y_stacked_pred, dtype=float).reshape(horizon, n_origins).T


def predict_origins(
    model: Any,
    strategy: str,
    X_steps: Sequence[pd.DataFrame],
    feature_cols: Sequence[str],
) -> np.ndarray:
    """Forecast every step of every origin with a tabular multi-step model.

    The one dispatch from the per-step feature frames to an ``(n, H)``
    forecast, shared by evaluation and the day-ahead serving path.

    Args:
        model: ``DirectEnsemble`` (``direct``) or a single model trained on
            the stacked dataset (``shared``); target transforms are inside.
        strategy: ``"direct"`` or ``"shared"``.
        X_steps: The H per-step feature frames of ``n`` origins.
        feature_cols: The model's input columns in training order (with
            ``horizon_step`` for ``shared``).

    Returns:
        ``(n, H)`` forecasts.

    Raises:
        ValueError: For another strategy (``native`` models take sequence
            samples; ``single_step`` predicts rows).
    """
    horizon = len(X_steps)
    n_origins = len(X_steps[0]) if horizon else 0
    if strategy == "direct":
        return np.asarray(model.predict_steps(X_steps), dtype=float)
    if strategy == "shared":
        stacked = stack_shared_features(X_steps)
        y_stacked = model.predict(stacked[list(feature_cols)])
        return unstack_shared(y_stacked, n_origins, horizon)
    raise ValueError(f"predict_origins needs direct or shared, got {strategy!r}")


def with_horizon_step(schema: FeatureSchema) -> FeatureSchema:
    """The subset schema plus the ``horizon_step`` feature (``shared`` runs).

    Logged with the run so evaluation/serving know the model expects it.
    """
    columns = dict(schema.columns)
    columns[HORIZON_STEP_COL] = ColumnSpec(
        name=HORIZON_STEP_COL,
        role=ColumnRole.FEATURE,
        family="horizon",
        alignment="target",
        dtype="int64",
        description="forecast step 1..H of the shared multi-step model",
    )
    return FeatureSchema(columns=columns)


def score_steps(
    Y_true: np.ndarray,
    Y_pred: np.ndarray,
    metrics: Sequence[str],
    *,
    naive_period: int | None = None,
    y_train: np.ndarray | None = None,
) -> dict[str, float]:
    """Per-step metrics ``{m}_h{h}`` plus their mean ``{m}_h_mean``.

    Each step is scored only against its own target column (a step-h
    prediction is never compared to another step's truth). The per-step series
    run over the origins, so ``naive_period`` counts origin periods.

    Args:
        Y_true: ``(n_origins, H)`` true targets.
        Y_pred: ``(n_origins, H)`` predictions.
        metrics: Metric names for ``compute_metrics``.
        naive_period: Seasonal-naive lag in origin periods (rmae / mase).
        y_train: Training target series on the origin grid (mase).

    Returns:
        The flat metrics dict.
    """
    Y_true = np.asarray(Y_true, dtype=float)
    Y_pred = np.asarray(Y_pred, dtype=float)
    if Y_true.shape != Y_pred.shape:
        raise ValueError(
            f"Y_true {Y_true.shape} and Y_pred {Y_pred.shape} shapes differ"
        )
    horizon = Y_true.shape[1]
    out: dict[str, float] = {}
    per_metric: dict[str, list[float]] = {m: [] for m in metrics}
    for h in range(1, horizon + 1):
        step_metrics = compute_metrics(
            Y_true[:, h - 1],
            Y_pred[:, h - 1],
            metrics,
            naive_period=naive_period,
            y_train=y_train,
        )
        for name, value in step_metrics.items():
            out[f"{name}_h{h}"] = value
            per_metric[name].append(value)
    for name, values in per_metric.items():
        out[f"{name}_h_mean"] = float(np.mean(values))
    return out


def long_predictions(
    part: HorizonSplit,
    layout: StepLayout,
    Y_pred: np.ndarray,
) -> pd.DataFrame:
    """Long-format predictions artifact for multi-step runs.

    Columns: ``origin_timestamp`` (the origin time, UTC), ``horizon_step``,
    ``lead`` (origin periods), ``timestamp`` (UTC start of the target period),
    ``delivery_date`` and ``slot`` of the target, ``y_true``, ``y_pred`` — one
    row per (origin, step), sorted by origin then step.
    """
    n, horizon = part.Y.shape
    Y_true = part.Y.to_numpy(dtype=float)
    Y_pred = np.asarray(Y_pred, dtype=float)
    origin_ts = np.repeat(pd.DatetimeIndex(part.origin_ts).to_numpy(), horizon)
    return pd.DataFrame(
        {
            "origin_timestamp": pd.to_datetime(origin_ts, utc=True),
            HORIZON_STEP_COL: np.tile(np.arange(1, horizon + 1), n),
            "lead": np.tile(layout.lead, n),
            TIMESTAMP_COL: pd.to_datetime(part.target_ts.ravel(), utc=True),
            DELIVERY_DATE_COL: part.target_dates.ravel(),
            SLOT_COL: np.tile(layout.slot, n),
            Y_TRUE_COL: Y_true.ravel(),
            Y_PRED_COL: Y_pred.ravel(),
        }
    )


def lead0_steps(layout: StepLayout) -> np.ndarray:
    """0-based indices of the steps that target the origin's own period(s)."""
    return np.flatnonzero(layout.lead == 0)
