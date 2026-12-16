"""training/baselines.py — Naive day-ahead baselines.

Both baselines forecast a target period ``(T, slot)`` from the period target
known at its origin ``O = T - lead`` (``training.horizon``), the standard
naive benchmarks of electricity price forecasting:

- **Persistence:** the freshest same-slot value known at the origin,
  ``ŷ(T, slot) = y(O - m, slot)``, where ``m`` is the freshest known lag
  (``common.clock.fresh_lag``: 1 for prices, which are all known for the day
  before; 2 for a load-weighted daily/weekly target, whose load of the day
  before is not yet published). At hourly resolution and lead 0 that is
  ``y(D-1, h)``.
- **Seasonal naive** (season ``s`` origin periods, 7 days by default): the
  same slot ``s * ceil((lead + m) / s)`` periods before ``T`` — ``y(D-7, h)``
  for the day-ahead hours.

Values are looked up **by key** ``(delivery_date, slot)`` in the period
target, never by position, so a missing period yields NaN instead of a value
from the wrong day. The baselines need that history at predict time
(``requires_context``); ``predict(X)`` therefore raises.

**Cloudpickle caveat:** these classes are cloudpickled *by reference*
into MLflow; their module path is part of the pickle.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import pandas as pd

from src.common.clock import DAYS_PER_PERIOD, fresh_lag
from src.common.columns import DELIVERY_DATE_COL, SLOT_COL
from src.common.metrics import compute_metrics
from src.training.horizon import score_steps


def target_lookup(frame: pd.DataFrame, target_col: str) -> pd.Series:
    """The period target indexed by ``(delivery_date, slot)`` (NaN dropped).

    Args:
        frame: A superset frame (``delivery_date``, ``slot``, the target).
        target_col: The target column.

    Returns:
        The target series with a ``(delivery_date, slot)`` MultiIndex.
    """
    series = frame.set_index([DELIVERY_DATE_COL, SLOT_COL])[target_col].dropna()
    return series[~series.index.duplicated(keep="last")].sort_index()


class _NaiveBaseline:
    """Shared behaviour: no features, history-driven predictions.

    Args:
        resolution: Temporal resolution (the period length and fresh lag).
        publication_lag_hours: ``None`` when the target is known up to the
            day before the origin (prices); the load's publication delay for a
            load-weighted daily/weekly target.
    """

    #: Predictions need the target history (``training.sequence`` probe).
    requires_context = True

    def __init__(
        self, resolution: str = "hourly", publication_lag_hours: int | None = None
    ) -> None:
        self.resolution = resolution
        self.publication_lag_hours = publication_lag_hours

    def fit(
        self, X: npt.ArrayLike | None = None, y: npt.ArrayLike | None = None
    ) -> _NaiveBaseline:
        """No-op (the baselines learn nothing); returns ``self``."""
        return self

    def predict(self, X: npt.ArrayLike) -> np.ndarray:
        """Not supported — the baselines need the target grid and history.

        Raises:
            TypeError: Always; use ``predict_grid``.
        """
        raise TypeError(
            f"{type(self).__name__} forecasts from the target history: call "
            "predict_grid(target_dates, slots, lead, history)."
        )

    def offsets(self, slots: np.ndarray, lead: np.ndarray) -> np.ndarray:
        """Periods between each target period and the value it is forecast with."""
        raise NotImplementedError

    def _fresh(self, slots: np.ndarray) -> np.ndarray:
        return fresh_lag(self.resolution, slots, self.publication_lag_hours)

    def predict_grid(
        self,
        target_dates: npt.ArrayLike,
        slots: npt.ArrayLike,
        lead: npt.ArrayLike,
        history: pd.Series,
    ) -> np.ndarray:
        """Forecast every target period of a grid.

        Args:
            target_dates: ``(n, H)`` delivery dates of the target periods.
            slots: Their slots (broadcastable to ``(n, H)``).
            lead: Their leads in origin periods (broadcastable to ``(n, H)``).
            history: The period target (:func:`target_lookup`).

        Returns:
            ``(n, H)`` forecasts; NaN where the reference period is missing.
        """
        dates = np.asarray(target_dates, dtype="datetime64[ns]")
        if dates.ndim == 1:
            dates = dates[:, None]
        slots_arr = np.broadcast_to(np.asarray(slots, dtype=np.int64), dates.shape)
        lead_arr = np.broadcast_to(np.asarray(lead, dtype=np.int64), dates.shape)
        offsets = self.offsets(slots_arr, lead_arr)
        period = np.timedelta64(DAYS_PER_PERIOD[self.resolution], "D")
        sources = dates - offsets * period
        keys = pd.MultiIndex.from_arrays(
            [pd.DatetimeIndex(sources.ravel()), slots_arr.ravel()]
        )
        values = history.reindex(keys).to_numpy(dtype=float)
        return values.reshape(dates.shape)

    @property
    def feature_importances_(self) -> np.ndarray:
        """Empty (the baselines use no features)."""
        return np.array([])


class PersistenceModel(_NaiveBaseline):
    """Persistence: the freshest same-slot value known at the origin."""

    def offsets(self, slots: np.ndarray, lead: np.ndarray) -> np.ndarray:
        """``lead + m`` periods back (``y(O - m, slot)``)."""
        return lead + self._fresh(slots)


class SeasonalNaiveModel(_NaiveBaseline):
    """Seasonal naive: the same slot in the latest season known at the origin.

    Args:
        season_length: Season in origin periods (the resolved ``naive_period``:
            7 days at hourly/daily, 1 week at weekly).
        resolution: Temporal resolution.
        publication_lag_hours: See :class:`_NaiveBaseline`.
    """

    def __init__(
        self,
        season_length: int = 7,
        resolution: str = "hourly",
        publication_lag_hours: int | None = None,
    ) -> None:
        if season_length < 1:
            raise ValueError(f"season_length must be >= 1, got {season_length}")
        super().__init__(resolution, publication_lag_hours)
        self.season_length = season_length

    def offsets(self, slots: np.ndarray, lead: np.ndarray) -> np.ndarray:
        """``s * ceil((lead + m) / s)`` periods back."""
        season = self.season_length
        return season * -(-(lead + self._fresh(slots)) // season)


def score_baseline(
    model: _NaiveBaseline,
    target_dates: npt.ArrayLike,
    slots: npt.ArrayLike,
    lead: npt.ArrayLike,
    history: pd.Series,
    Y_true: npt.ArrayLike,
    *,
    metrics_list: Sequence[str] = ("rmse", "mae"),
    naive_period: int | None = None,
    y_train: npt.ArrayLike | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Forecast a target grid with a baseline and score it.

    Args:
        model: A :class:`PersistenceModel` or :class:`SeasonalNaiveModel`.
        target_dates: ``(n, H)`` delivery dates of the scored target periods.
        slots: Their slots.
        lead: Their leads in origin periods.
        history: The period target (:func:`target_lookup`).
        Y_true: ``(n, H)`` true targets (or a 1-D array for H = 1).
        metrics_list: Metric names for ``compute_metrics``.
        naive_period: Seasonal-naive lag of the scored series (``rmae`` /
            ``mase``).
        y_train: Training target (``mase``).

    Returns:
        ``(Y_pred, metrics)`` — ``Y_pred`` is ``(n, H)``. Metric keys are
        ``{m}`` for H = 1 and ``{m}_h{h}`` / ``{m}_h_mean`` for H > 1 (the
        same keys as the primary model).

    Raises:
        ValueError: If a target period has no reference value.
    """
    Y = np.asarray(Y_true, dtype=float)
    if Y.ndim == 1:
        Y = Y[:, None]
    Y_pred = model.predict_grid(target_dates, slots, lead, history)
    missing = ~np.isfinite(Y_pred)
    if missing.any():
        raise ValueError(
            f"{type(model).__name__}: {int(missing.any(axis=1).sum())} target "
            "row(s) have no known reference value"
        )
    y_tr = None if y_train is None else np.asarray(y_train, dtype=float)
    if Y.shape[1] == 1:
        metrics = compute_metrics(
            Y[:, 0], Y_pred[:, 0], metrics_list, naive_period=naive_period, y_train=y_tr
        )
    else:
        metrics = score_steps(
            Y, Y_pred, metrics_list, naive_period=naive_period, y_train=y_tr
        )
    return Y_pred, metrics
