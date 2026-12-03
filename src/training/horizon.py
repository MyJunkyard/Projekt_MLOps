"""training/horizon.py — Multi-step horizon targets and scoring.

Pure helpers shared by training and evaluation for the multi-step strategies
(``direct``, ``shared``, ``native``).

**Origin convention.** A row with timestamp ``t`` is a forecast *origin*: its
features know data up to ``t - 1`` (target lags start at ``lag_1``,
availability lags are ≥ 1 period). Step ``h`` of the forecast is the target at
``t + (h - 1) * step`` — so ``y_h1 == y_t`` and step 1 of every multi-step
strategy equals the ``single_step`` problem.

**By time, not by position.** Targets are looked up by timestamp in the full
superset target series, so rows dropped by the NaN policy (gaps) can never
shift a target onto the wrong hour.

**No leakage across splits.** :func:`horizon_valid_mask` keeps an origin only
when every one of its H target timestamps exists and lies in the *same* split
as the origin — one rule that covers train→val and val→test.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from src.common.metrics import compute_metrics
from src.common.schema import ColumnRole, ColumnSpec, FeatureSchema
from src.config.models import DataConfig

#: One native period per temporal resolution.
STEP_BY_RESOLUTION: dict[str, pd.Timedelta] = {
    "hourly": pd.Timedelta(hours=1),
    "daily": pd.Timedelta(days=1),
    "weekly": pd.Timedelta(weeks=1),
}

#: Feature added to the stacked ``shared`` dataset.
HORIZON_STEP_COL = "horizon_step"


def target_columns(horizon: int) -> list[str]:
    """``["y_h1", …, "y_hH"]``."""
    return [f"y_h{h}" for h in range(1, horizon + 1)]


def build_horizon_targets(
    origin_ts: pd.Series,
    target_by_ts: pd.Series,
    step: pd.Timedelta,
    horizon: int,
) -> pd.DataFrame:
    """Look up the H future targets of every origin, by timestamp.

    Args:
        origin_ts: Origin timestamps (tz-aware UTC), any index.
        target_by_ts: Target values indexed by timestamp (the full superset
            target; NaN or absent timestamps yield NaN targets).
        step: One native period (see ``STEP_BY_RESOLUTION``).
        horizon: Number of steps H (≥ 1).

    Returns:
        DataFrame indexed like ``origin_ts`` with columns ``y_h1 … y_hH``,
        where ``y_hh`` is the target at ``origin + (h - 1) * step``.

    Raises:
        ValueError: If ``horizon`` < 1.
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    lookup = target_by_ts[~target_by_ts.index.duplicated()]
    columns = {
        f"y_h{h}": lookup.reindex(origin_ts + (h - 1) * step).to_numpy()
        for h in range(1, horizon + 1)
    }
    return pd.DataFrame(columns, index=origin_ts.index)


def split_index(timestamps: pd.Series, data: DataConfig) -> np.ndarray:
    """Split id per timestamp: 0 train, 1 val, 2 test (``common.splits`` rule)."""
    train_end = pd.Timestamp(data.train_end, tz="UTC")
    val_end = pd.Timestamp(data.val_end, tz="UTC")
    ts = pd.Series(timestamps).to_numpy()
    return np.where(ts < train_end, 0, np.where(ts < val_end, 1, 2))


def horizon_valid_mask(
    origin_ts: pd.Series,
    targets: pd.DataFrame,
    step: pd.Timedelta,
    horizon: int,
    data: DataConfig,
) -> np.ndarray:
    """Origins whose H targets all exist and stay inside the origin's split.

    Splits are contiguous time intervals, so the last target
    (``origin + (H-1) * step``) being in the origin's split implies every
    earlier one is too.

    Args:
        origin_ts: Origin timestamps.
        targets: ``y_h1 … y_hH`` from :func:`build_horizon_targets`.
        step: One native period.
        horizon: Number of steps H.
        data: ``DataConfig`` (split boundaries).

    Returns:
        Boolean array over the origins.
    """
    complete = targets.notna().all(axis=1).to_numpy()
    last_target_ts = pd.Series(origin_ts).reset_index(drop=True) + (horizon - 1) * step
    same_split = split_index(origin_ts, data) == split_index(last_target_ts, data)
    return complete & same_split


def stack_shared(
    X: pd.DataFrame, Y: pd.DataFrame, origin_ts: pd.Series
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Stack one split into the ``(t, h)`` dataset of the ``shared`` strategy.

    Stacking happens **per split** (after the valid-origin filter), so a
    stacked row can never carry a target from another split.

    Args:
        X: Features of the split's valid origins.
        Y: Their ``y_h1 … y_hH`` targets (same index as ``X``).
        origin_ts: Their origin timestamps (same index as ``X``).

    Returns:
        ``(X_stacked, y_stacked, origin_stacked)`` with ``len(X) * H`` rows
        ordered by step then origin; ``X_stacked`` gains an integer
        ``horizon_step`` column (1..H).
    """
    horizon = Y.shape[1]
    parts_x, parts_y, parts_ts = [], [], []
    for h in range(1, horizon + 1):
        parts_x.append(X.assign(**{HORIZON_STEP_COL: h}))
        parts_y.append(Y[f"y_h{h}"])
        parts_ts.append(origin_ts)
    return (
        pd.concat(parts_x, ignore_index=True),
        pd.concat(parts_y, ignore_index=True).rename("y"),
        pd.concat(parts_ts, ignore_index=True),
    )


def unstack_shared(
    y_stacked_pred: np.ndarray, n_origins: int, horizon: int
) -> np.ndarray:
    """Inverse of :func:`stack_shared` for predictions: ``(n*H,) -> (n, H)``."""
    return np.asarray(y_stacked_pred, dtype=float).reshape(horizon, n_origins).T


def with_horizon_step(schema: FeatureSchema) -> FeatureSchema:
    """The subset schema plus the ``horizon_step`` feature (``shared`` runs).

    Logged with the run so evaluation/serving know the model expects it.
    """
    columns = dict(schema.columns)
    columns[HORIZON_STEP_COL] = ColumnSpec(
        name=HORIZON_STEP_COL,
        role=ColumnRole.FEATURE,
        family="horizon",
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
    prediction is never compared to another step's truth).

    Args:
        Y_true: ``(n_origins, H)`` true targets.
        Y_pred: ``(n_origins, H)`` predictions.
        metrics: Metric names for ``compute_metrics``.
        naive_period: Seasonal-naive lag (rmae / mase).
        y_train: Training target (mase).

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
    origin_ts: pd.Series,
    Y_true: np.ndarray,
    Y_pred: np.ndarray,
    step: pd.Timedelta,
) -> pd.DataFrame:
    """Long-format predictions artifact for multi-step runs.

    Columns: ``origin_timestamp``, ``horizon_step``, ``timestamp`` (the target
    time), ``y_true``, ``y_pred`` — one row per (origin, step). DM comparison
    uses the ``horizon_step == 1`` rows (``training.comparison``).
    """
    origin = pd.Series(origin_ts).reset_index(drop=True)
    horizon = np.asarray(Y_true).shape[1]
    frames = [
        pd.DataFrame(
            {
                "origin_timestamp": origin,
                "horizon_step": h,
                "timestamp": origin + (h - 1) * step,
                "y_true": np.asarray(Y_true, dtype=float)[:, h - 1],
                "y_pred": np.asarray(Y_pred, dtype=float)[:, h - 1],
            }
        )
        for h in range(1, horizon + 1)
    ]
    return (
        pd.concat(frames, ignore_index=True)
        .sort_values(["origin_timestamp", "horizon_step"])
        .reset_index(drop=True)
    )
