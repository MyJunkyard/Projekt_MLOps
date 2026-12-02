"""training/baselines.py — Rolling-origin naive baselines.

Both baselines follow the forecast-origin convention of
:mod:`src.training.horizon`: an origin ``t`` knows the target up to ``t - 1``
and step ``h`` forecasts the target at ``τ = t + (h - 1) * step``.

- **Persistence:** ``ŷ(t, h) = y(t - 1)`` for every step ``h``.
- **Seasonal naive** (season ``s`` native steps):
  ``ŷ(t, h) = y(τ - s * ceil(h / s) * step)`` — ``y(t - s)`` at ``h = 1``; the
  reference time is always ``≤ t - 1``, also when ``H > s``.

History is looked up **by timestamp** in the target series with
``Series.asof`` (last observed value at or before the reference time), so
gaps and rows dropped by the NaN policy never shift a value onto the wrong
period. The baselines need that history at predict time
(``requires_context``); ``predict(X)`` therefore raises.

**Cloudpickle caveat:** these classes are cloudpickled *by reference*
into MLflow; their module path is part of the pickle.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import pandas as pd

from src.common.metrics import compute_metrics
from src.training.horizon import score_steps

#: Default native period (hourly).
_HOURLY = pd.Timedelta(hours=1)


def _lookup_asof(target_by_ts: pd.Series, ref_ts: pd.Series) -> np.ndarray:
    """Last observed target at or before each reference time (NaN if none)."""
    series = target_by_ts.dropna()
    series = series[~series.index.duplicated(keep="last")].sort_index()
    ref = pd.DatetimeIndex(pd.Series(ref_ts).to_numpy())
    if series.empty:
        return np.full(len(ref), np.nan)
    positions = series.index.searchsorted(ref, side="right") - 1
    values = series.to_numpy(dtype=float)
    out = np.where(positions >= 0, values[np.clip(positions, 0, None)], np.nan)
    return np.asarray(out, dtype=float)


def persistence_forecast(
    origin_ts: pd.Series,
    target_by_ts: pd.Series,
    step: pd.Timedelta,
    horizon: int,
) -> np.ndarray:
    """``(n, H)`` persistence forecasts: ``y(t - 1)`` repeated over the steps.

    Args:
        origin_ts: Origin timestamps (tz-aware UTC).
        target_by_ts: Target values indexed by timestamp.
        step: One native period.
        horizon: Number of steps H (≥ 1).

    Returns:
        Float array of shape ``(len(origin_ts), horizon)``; NaN where an
        origin has no history.
    """
    origin = pd.Series(origin_ts).reset_index(drop=True)
    last = _lookup_asof(target_by_ts, origin - step)
    return np.repeat(last[:, None], horizon, axis=1)


def seasonal_naive_forecast(
    origin_ts: pd.Series,
    target_by_ts: pd.Series,
    step: pd.Timedelta,
    horizon: int,
    season_length: int,
) -> np.ndarray:
    """``(n, H)`` seasonal-naive forecasts (see the module docstring).

    Args:
        origin_ts: Origin timestamps (tz-aware UTC).
        target_by_ts: Target values indexed by timestamp.
        step: One native period.
        horizon: Number of steps H (≥ 1).
        season_length: Season ``s`` in native steps (≥ 1).

    Returns:
        Float array of shape ``(len(origin_ts), horizon)``; NaN where an
        origin has no history.

    Raises:
        ValueError: If ``season_length`` < 1.
    """
    if season_length < 1:
        raise ValueError(f"season_length must be >= 1, got {season_length}")
    origin = pd.Series(origin_ts).reset_index(drop=True)
    columns = []
    for h in range(1, horizon + 1):
        seasons_back = -(-h // season_length)  # ceil(h / s)
        offset = (h - 1) - season_length * seasons_back  # always <= -1
        columns.append(_lookup_asof(target_by_ts, origin + offset * step))
    return np.column_stack(columns) if columns else np.empty((len(origin), 0))


class _NaiveBaseline:
    """Shared behaviour: no features, history-driven predictions."""

    #: Predictions need the target history (``training.sequence`` probe).
    requires_context = True

    def __init__(self, step: pd.Timedelta = _HOURLY) -> None:
        self.step = pd.Timedelta(step)

    def fit(
        self, X: npt.ArrayLike | None = None, y: npt.ArrayLike | None = None
    ) -> _NaiveBaseline:
        """No-op (the baselines learn nothing); returns ``self``."""
        return self

    def predict(self, X: npt.ArrayLike) -> np.ndarray:
        """Not supported — the baselines need timestamps and history.

        Raises:
            TypeError: Always; use ``predict_origins``.
        """
        raise TypeError(
            f"{type(self).__name__} forecasts from the target history: call "
            "predict_origins(origin_ts, target_by_ts, horizon)."
        )

    def predict_origins(
        self, origin_ts: pd.Series, target_by_ts: pd.Series, horizon: int = 1
    ) -> np.ndarray:
        """``(n, H)`` forecasts for the given origins."""
        raise NotImplementedError

    @property
    def feature_importances_(self) -> np.ndarray:
        """Empty (the baselines use no features)."""
        return np.array([])


class PersistenceModel(_NaiveBaseline):
    """Persistence baseline: every step forecasts the last observed value."""

    def predict_origins(
        self, origin_ts: pd.Series, target_by_ts: pd.Series, horizon: int = 1
    ) -> np.ndarray:
        """``(n, H)`` persistence forecasts (see :func:`persistence_forecast`)."""
        return persistence_forecast(origin_ts, target_by_ts, self.step, horizon)


class SeasonalNaiveModel(_NaiveBaseline):
    """Seasonal-naive baseline: the same period one (or more) seasons back.

    Args:
        season_length: The resolved ``naive_period`` in native steps (168
            hourly / 7 daily / 1 weekly).
        step: Duration of one native step.
    """

    def __init__(
        self, season_length: int = 168, step: pd.Timedelta = _HOURLY
    ) -> None:
        super().__init__(step)
        self.season_length = season_length

    def predict_origins(
        self, origin_ts: pd.Series, target_by_ts: pd.Series, horizon: int = 1
    ) -> np.ndarray:
        """``(n, H)`` forecasts (see :func:`seasonal_naive_forecast`)."""
        return seasonal_naive_forecast(
            origin_ts, target_by_ts, self.step, horizon, self.season_length
        )


def score_baseline(
    model: _NaiveBaseline,
    origin_ts: pd.Series,
    target_by_ts: pd.Series,
    Y_true: npt.ArrayLike,
    *,
    metrics_list: Sequence[str] = ("rmse", "mae"),
    naive_period: int | None = None,
    y_train: npt.ArrayLike | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Forecast the origins with a baseline and score them.

    Args:
        model: A :class:`PersistenceModel` or :class:`SeasonalNaiveModel`.
        origin_ts: Origin timestamps of the scored split.
        target_by_ts: Target history indexed by timestamp.
        Y_true: ``(n, H)`` true targets (or a 1-D array for H = 1).
        metrics_list: Metric names for ``compute_metrics``.
        naive_period: Seasonal-naive lag for ``rmae`` / ``mase``.
        y_train: Training target (``mase``).

    Returns:
        ``(Y_pred, metrics)`` — ``Y_pred`` is ``(n, H)``. Metric keys are
        ``{m}`` for H = 1 and ``{m}_h{h}`` / ``{m}_h_mean`` for H > 1 (the
        same keys as the primary model).

    Raises:
        ValueError: If an origin has no history to forecast from.
    """
    Y = np.asarray(Y_true, dtype=float)
    if Y.ndim == 1:
        Y = Y[:, None]
    horizon = Y.shape[1]
    Y_pred = model.predict_origins(origin_ts, target_by_ts, horizon)
    missing = ~np.isfinite(Y_pred)
    if missing.any():
        raise ValueError(
            f"{type(model).__name__}: {int(missing.any(axis=1).sum())} origin(s) "
            "have no target history at the reference time"
        )
    y_tr = None if y_train is None else np.asarray(y_train, dtype=float)
    if horizon == 1:
        metrics = compute_metrics(
            Y[:, 0], Y_pred[:, 0], metrics_list, naive_period=naive_period, y_train=y_tr
        )
    else:
        metrics = score_steps(
            Y, Y_pred, metrics_list, naive_period=naive_period, y_train=y_tr
        )
    return Y_pred, metrics
