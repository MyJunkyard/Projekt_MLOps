"""training/sequence.py — The sequence-model contract (LSTM, TFT).

Sequence models forecast every step of an origin from the **history before
it**. On the day-ahead superset that history is a run of earlier superset
rows, and an origin's sample has three parts (:class:`SequenceSamples`):

- **encoder** — the ``L`` superset rows before the origin's first period (on
  the 24-slot grid at hourly resolution: the last ``L`` hours up to 23:00 of
  the day before). Each row carries its own features (known at its own,
  earlier origin) and its target. Every price before the origin's day is
  published at the origin; a load-weighted daily/weekly target is masked for
  the periods whose load is not yet published (``common.clock.fresh_lag``).
- **decoder** — the features of the H steps as known at the origin, exactly
  the ``(origin, step)`` rows of ``training.horizon``.
- **targets** — the H target values.

Missing encoder values (data gaps, the start of the data, masked targets) are
forward-filled within the sample, then back-filled; a column with no value at
all is left to the wrapper's scaling (zero = mean).

The pipeline recognises sequence models by capability probe
(``docs/contracts.md``: duck typing only as a capability probe):
``requires_context`` and ``native_horizon`` class flags. They run under
``temporal.strategy: native``. This module imports no torch so the training
package stays importable without the ``[deep]`` extra.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd

from src.common.clock import (
    DAYS_PER_PERIOD,
    DELIVERY_DATE_COL,
    SLOT_COL,
    SLOTS_PER_DAY,
    fresh_lag,
)
from src.common.schema import FeatureSchema

if TYPE_CHECKING:
    from src.training.horizon import StepLayout
    from src.training.loader import HorizonBundle


@dataclass(frozen=True)
class SequenceSamples:
    """One sample per forecast origin.

    Attributes:
        encoder: ``(n, L, F)`` features of the ``L`` rows before each origin.
        encoder_y: ``(n, L)`` their targets (as known at the origin).
        decoder: ``(n, H, F)`` features of each step, as known at the origin.
        y: ``(n, H)`` targets of the steps.
        feature_names: The ``F`` feature names.
    """

    encoder: np.ndarray
    encoder_y: np.ndarray
    decoder: np.ndarray
    y: np.ndarray
    feature_names: list[str]

    def __len__(self) -> int:
        return int(self.encoder.shape[0])

    @property
    def encoder_length(self) -> int:
        """Encoder length ``L``."""
        return int(self.encoder.shape[1])

    @property
    def horizon(self) -> int:
        """Number of steps H."""
        return int(self.decoder.shape[1])


@runtime_checkable
class SequenceForecaster(Protocol):
    """Interface of the sequence wrappers (``training.wrappers``).

    Attributes:
        requires_context: Always ``True`` — predict needs the history.
        native_horizon: Always ``True`` — one forward pass emits all H steps.
        encoder_length: Encoder length ``L`` the samples are built with.
    """

    requires_context: bool
    native_horizon: bool
    encoder_length: int

    def fit(
        self, train: SequenceSamples, val: SequenceSamples | None = None
    ) -> Any:
        """Fit on the train samples; early-stop on the val samples."""
        ...

    def predict(self, samples: SequenceSamples) -> np.ndarray:
        """``(n, H)`` forecasts, one row per sample."""
        ...


def requires_context(model: object) -> bool:
    """Capability probe: does ``model.predict`` need history?

    Read from the class and compared with ``is True`` so arbitrary objects
    (and test doubles that invent attributes on access) never qualify.
    """
    return getattr(type(model), "requires_context", False) is True


def is_native_horizon(model: object) -> bool:
    """Capability probe: does the model emit all H steps natively?"""
    return getattr(type(model), "native_horizon", False) is True


def feature_availability(
    schema: FeatureSchema, feature_cols: Sequence[str]
) -> dict[str, str]:
    """``{column: availability}`` for the model's input columns."""
    return {
        name: str(schema.columns[name].availability) for name in feature_cols
    }


def _fill_along_time(values: np.ndarray) -> np.ndarray:
    """Forward-, then back-fill NaN along axis 1 of ``(n, L[, F])``."""
    if not np.isnan(values).any():
        return values
    shape = values.shape
    flat = values.reshape(shape[0], shape[1], -1)
    out = np.empty_like(flat)
    for i in range(shape[0]):
        frame = pd.DataFrame(flat[i])
        out[i] = frame.ffill().bfill().to_numpy()
    return out.reshape(shape)


def build_sequence_samples(
    bundle: HorizonBundle, split: int, encoder_length: int, target_col: str
) -> SequenceSamples:
    """The sequence samples of one split's valid origins.

    Args:
        bundle: The horizon bundle (superset, origins, per-step features).
        split: 0 train, 1 val, 2 test.
        encoder_length: Encoder length ``L`` in superset rows.
        target_col: The target column.

    Returns:
        The :class:`SequenceSamples` (rows aligned with ``bundle.parts[split]``).

    Raises:
        ValueError: If ``encoder_length`` < 1.
    """
    part = bundle.parts[split]
    return origin_samples(
        bundle.frame,
        bundle.layout,
        bundle.feature_cols,
        target_col,
        bundle.target_lag,
        pd.DatetimeIndex(part.origin_dates),
        part.X_steps,
        part.Y.to_numpy(dtype=float),
        encoder_length,
    )


def origin_samples(
    frame: pd.DataFrame,
    layout: StepLayout,
    feature_cols: Sequence[str],
    target_col: str,
    target_lag: int | None,
    origin_dates: pd.DatetimeIndex,
    X_steps: Sequence[pd.DataFrame],
    Y: np.ndarray,
    encoder_length: int,
) -> SequenceSamples:
    """The sequence samples of the given origins.

    Training and evaluation reach it through :func:`build_sequence_samples`;
    serving calls it for the one origin ``D``, whose targets are unknown.

    Args:
        frame: Feature rows with ``delivery_date``, ``slot``, the target and
            ``feature_cols``; it must hold the ``L`` rows before every origin.
        layout: Lead and slot of each step.
        feature_cols: The model's input columns, in training order.
        target_col: The target column.
        target_lag: Publication delay of the period target
            (``training.loader.target_publication_lag``).
        origin_dates: ``(n,)`` first delivery date of each origin.
        X_steps: ``H`` frames of ``n`` rows: each step's features.
        Y: ``(n, H)`` targets (NaN where unknown).
        encoder_length: Encoder length ``L`` in rows.

    Returns:
        The :class:`SequenceSamples`, one per origin.

    Raises:
        ValueError: If ``encoder_length`` < 1.
    """
    if encoder_length < 1:
        raise ValueError(f"encoder_length must be >= 1, got {encoder_length}")
    slots_per_period = SLOTS_PER_DAY if layout.resolution == "hourly" else 1
    period = pd.Timedelta(days=DAYS_PER_PERIOD[layout.resolution])

    # The full period grid: every period from the first to the last, every slot.
    keyed = frame.set_index([DELIVERY_DATE_COL, SLOT_COL]).sort_index()
    dates = pd.DatetimeIndex(keyed.index.get_level_values(0).unique())
    all_dates = pd.date_range(dates.min(), dates.max(), freq=period)
    grid_keys = pd.MultiIndex.from_product(
        [all_dates, range(slots_per_period)], names=[DELIVERY_DATE_COL, SLOT_COL]
    )
    grid = keyed.reindex(grid_keys)
    grid_X = grid[list(feature_cols)].to_numpy(dtype=float)
    grid_y = grid[target_col].to_numpy(dtype=float)
    grid_slots = np.tile(np.arange(slots_per_period), len(all_dates))

    first_rows = (
        all_dates.get_indexer(pd.DatetimeIndex(origin_dates)) * slots_per_period
    )
    offsets = np.arange(-encoder_length, 0)
    positions = first_rows[:, None] + offsets[None, :]
    inside = positions >= 0
    safe = np.where(inside, positions, 0)

    encoder = np.where(inside[..., None], grid_X[safe], np.nan)
    encoder_y = np.where(inside, grid_y[safe], np.nan)

    # Targets not yet known at the origin (a load-weighted period target whose
    # load is published after the cutoff) are masked before filling.
    periods_back = -(offsets // slots_per_period)  # 1 for the last period
    known_lag = fresh_lag(layout.resolution, grid_slots[safe], target_lag)
    encoder_y = np.where(periods_back[None, :] >= known_lag, encoder_y, np.nan)

    decoder = (
        np.stack([X.to_numpy(dtype=float) for X in X_steps], axis=1)
        if X_steps
        else np.empty((len(origin_dates), 0, len(feature_cols)))
    )
    return SequenceSamples(
        encoder=_fill_along_time(encoder),
        encoder_y=_fill_along_time(encoder_y),
        decoder=decoder,
        y=np.asarray(Y, dtype=float),
        feature_names=list(feature_cols),
    )
