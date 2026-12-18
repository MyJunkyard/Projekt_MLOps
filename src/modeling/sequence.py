"""modeling/sequence.py — The sequence-model contract (LSTM, TFT).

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
  the ``(origin, step)`` rows of ``modeling.horizon``.
- **targets** — the H target values.

Missing encoder values (data gaps, the start of the data, masked targets) are
forward-filled within the sample, then back-filled; a column with no value at
all is left to the wrapper's scaling (zero = mean).

Consecutive origins share most of their encoder rows (daily origins, a
168-hour encoder: each row belongs to 7 samples), so the samples keep the rows
**once** and cut the windows on demand (:meth:`SequenceSamples.batch`).
Training reads them batch by batch; ``encoder`` / ``encoder_y`` materialise
every window and are meant for small sample sets (serving, evaluation).

The pipeline recognises sequence models by capability probe
(``docs/contracts.md``: duck typing only as a capability probe):
``requires_context`` and ``native_horizon`` class flags. They run under
``temporal.strategy: native``. This module imports no torch so the training
package stays importable without the ``[deep]`` extra.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd

from src.common.clock import DAYS_PER_PERIOD, SLOTS_PER_DAY, fresh_lag
from src.common.columns import DELIVERY_DATE_COL, SLOT_COL
from src.common.schema import FeatureSchema

if TYPE_CHECKING:
    from src.modeling.bundle import HorizonBundle
    from src.modeling.horizon import StepLayout


#: Samples filled at once in :meth:`SequenceSamples.batch` (bounds the
#: fill's temporaries).
_CHUNK = 64

#: Transform of encoder windows: ``(encoder, encoder_y, samples)`` →
#: ``(encoder, encoder_y)``, where ``samples`` are the windows' sample
#: positions. It may modify its input arrays.
EncoderTransform = Callable[
    [np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]
]


@dataclass(frozen=True)
class SequenceSamples:
    """One sample per forecast origin, its encoder rows stored once.

    Sample ``i``'s encoder is ``rows[starts[i] : starts[i] + L]`` with the
    targets ``rows_y`` at the same positions, the targets outside
    ``known_mask`` hidden, and missing values filled along time
    (:meth:`batch`). Rows outside the data are NaN rows of ``rows``.

    Attributes:
        rows: ``(T, F)`` feature rows the encoders are cut from.
        rows_y: ``(T,)`` their targets.
        starts: ``(n,)`` position in ``rows`` of each sample's first encoder row.
        known_mask: ``(L,)`` encoder positions whose target is known at the
            origin (the same for every sample).
        decoder: ``(n, H, F)`` features of each step, as known at the origin.
        y: ``(n, H)`` targets of the steps.
        feature_names: The ``F`` feature names.
        fill_missing: Fill missing encoder values along time in :meth:`batch`
            (off for :meth:`from_windows`, whose windows are final).
        encoder_transform: Applied to the windows in :meth:`batch`, after the
            fill (:meth:`with_transform`); ``None`` returns them raw.
    """

    rows: np.ndarray
    rows_y: np.ndarray
    starts: np.ndarray
    known_mask: np.ndarray
    decoder: np.ndarray
    y: np.ndarray
    feature_names: list[str]
    fill_missing: bool = True
    encoder_transform: EncoderTransform | None = None

    @classmethod
    def from_windows(
        cls,
        encoder: np.ndarray,
        encoder_y: np.ndarray,
        decoder: np.ndarray,
        y: np.ndarray,
        feature_names: Sequence[str],
    ) -> SequenceSamples:
        """Samples from finished ``(n, L, F)`` / ``(n, L)`` encoder windows.

        The windows are used exactly as they are (each sample keeps its own
        rows; no mask, no fill).

        Args:
            encoder: ``(n, L, F)`` encoder features.
            encoder_y: ``(n, L)`` encoder targets.
            decoder: ``(n, H, F)`` step features.
            y: ``(n, H)`` step targets.
            feature_names: The ``F`` feature names.

        Returns:
            The samples; :meth:`batch` returns the given windows.
        """
        n, length = encoder_y.shape
        return cls(
            rows=np.asarray(encoder, dtype=float).reshape(n * length, -1),
            rows_y=np.asarray(encoder_y, dtype=float).reshape(n * length),
            starts=np.arange(n) * length,
            known_mask=np.ones(length, dtype=bool),
            decoder=np.asarray(decoder, dtype=float),
            y=np.asarray(y, dtype=float),
            feature_names=list(feature_names),
            fill_missing=False,
        )

    def with_transform(
        self, encoder_transform: EncoderTransform, decoder: np.ndarray, y: np.ndarray
    ) -> SequenceSamples:
        """The same samples, transformed; the encoder rows are not copied.

        Args:
            encoder_transform: Applied to every batch of encoder windows.
            decoder: The transformed ``(n, H, F)`` decoder.
            y: The transformed ``(n, H)`` targets.

        Returns:
            Samples sharing ``rows`` / ``rows_y`` with these.

        Raises:
            ValueError: If these samples are already transformed.
        """
        if self.encoder_transform is not None:
            raise ValueError("the samples are already transformed")
        return replace(self, encoder_transform=encoder_transform, decoder=decoder, y=y)

    def __len__(self) -> int:
        return int(self.starts.shape[0])

    @property
    def encoder_length(self) -> int:
        """Encoder length ``L``."""
        return int(self.known_mask.shape[0])

    @property
    def horizon(self) -> int:
        """Number of steps H."""
        return int(self.decoder.shape[1])

    def batch(
        self, index: np.ndarray | Sequence[int] | slice | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The windows of some samples, masked, filled along time, transformed.

        Args:
            index: Sample positions (default: every sample).

        Returns:
            ``(encoder (b, L, F), encoder_y (b, L), decoder (b, H, F),
            y (b, H))``; the encoder arrays are new, ``decoder`` and ``y``
            may be views.
        """
        samples = np.arange(len(self))
        if index is not None:
            samples = samples[index]
        selected = self.starts[samples]
        steps = np.arange(self.encoder_length)
        encoder = np.empty((len(selected), self.encoder_length, self.rows.shape[1]))
        encoder_y = np.empty((len(selected), self.encoder_length))
        # In chunks, so the fill's temporaries stay small for a large index.
        for lo in range(0, len(selected), _CHUNK):
            positions = selected[lo : lo + _CHUNK, None] + steps
            window = self.rows[positions]
            window_y = np.where(self.known_mask, self.rows_y[positions], np.nan)
            if self.fill_missing:
                window, window_y = _fill_along_time(window), _fill_along_time(window_y)
            if self.encoder_transform is not None:
                window, window_y = self.encoder_transform(
                    window, window_y, samples[lo : lo + _CHUNK]
                )
            encoder[lo : lo + _CHUNK] = window
            encoder_y[lo : lo + _CHUNK] = window_y
        decoder = self.decoder if index is None else self.decoder[index]
        y = self.y if index is None else self.y[index]
        return encoder, encoder_y, decoder, y

    @property
    def encoder(self) -> np.ndarray:
        """``(n, L, F)`` encoder features of every sample (materialised)."""
        return self.batch()[0]

    @property
    def encoder_y(self) -> np.ndarray:
        """``(n, L)`` encoder targets of every sample (materialised)."""
        return self.batch()[1]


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
    """Forward-, then back-fill NaN along axis 1 of ``(n, L[, F])``.

    The same result as ``DataFrame.ffill().bfill()`` per sample; values with
    no finite neighbour on either side stay NaN.
    """
    nan = np.isnan(values)
    if not nan.any():
        return values
    length = values.shape[1]
    steps = np.arange(length, dtype=np.int32).reshape(
        (1, length) + (1,) * (values.ndim - 2)
    )
    last = np.maximum.accumulate(np.where(nan, 0, steps), axis=1)
    values = np.take_along_axis(values, last, axis=1)
    nan = np.isnan(values)
    if nan.any():
        nxt = np.minimum.accumulate(
            np.where(nan, length - 1, steps)[:, ::-1], axis=1
        )[:, ::-1]
        values = np.take_along_axis(values, nxt, axis=1)
    return values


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

    # Each sample's first encoder row on the grid; positions before the data
    # (or of an origin missing from it) become NaN rows.
    first_rows = (
        all_dates.get_indexer(pd.DatetimeIndex(origin_dates)) * slots_per_period
    )
    starts = first_rows - encoder_length
    low = int(starts.min()) if len(starts) else 0
    high = int(first_rows.max()) if len(first_rows) else 0
    rows = np.full((max(high - low, 0), len(feature_cols)), np.nan)
    rows_y = np.full(max(high - low, 0), np.nan)
    begin, end = max(low, 0), min(high, len(grid_X))
    if end > begin:
        rows[begin - low : end - low] = grid_X[begin:end]
        rows_y[begin - low : end - low] = grid_y[begin:end]

    # Targets not yet known at the origin (a load-weighted period target whose
    # load is published after the cutoff) are hidden. Every window ends with
    # the last slot of the period before its origin, so the positions' slots
    # and lags are the same for every sample.
    offsets = np.arange(-encoder_length, 0)
    periods_back = -(offsets // slots_per_period)  # 1 for the last period
    known_lag = fresh_lag(
        layout.resolution, offsets % slots_per_period, target_lag
    )

    decoder = (
        np.stack([X.to_numpy(dtype=float) for X in X_steps], axis=1)
        if X_steps
        else np.empty((len(origin_dates), 0, len(feature_cols)))
    )
    return SequenceSamples(
        rows=rows,
        rows_y=rows_y,
        starts=starts - low,
        known_mask=np.asarray(periods_back >= known_lag),
        decoder=decoder,
        y=np.asarray(Y, dtype=float),
        feature_names=list(feature_cols),
    )
