"""training/sequence.py — The sequence-model contract (LSTM, TFT).

Sequence models differ from tabular regressors in three ways the pipeline
must accommodate:

1. They need **time structure** (timestamps, to build a time index across
   the gaps left by NaN-row drops) and **feature roles** (known-future vs
   observed-only inputs, from the schema groups).
2. They need **history at predict time**: the rows before the evaluation
   window feed the encoder. A bare ``predict(X)`` (pyfunc, serving) has none,
   so it fails loudly instead of returning a silent garbage forecast.
3. Some (the TFT) are **natively multi-horizon**: one forward pass emits all
   H steps (``temporal.strategy: native``).

The pipeline recognises them by capability probe (``docs/contracts.md``:
duck typing only as a capability probe): ``requires_context`` and
``native_horizon`` class flags. This module imports no torch so the training
package stays importable without the ``[deep]`` extra.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
import pandas as pd

from src.common.schema import FeatureSchema

#: Schema groups whose values are known for the future at forecast time:
#: calendar fields are deterministic, weather is assumed available as a
#: forecast (in training the archive actuals stand in for it), ``horizon``
#: is the step id.
#: TODO: Stage 5 - feed forecast weather at serving (docs/bugfix_tft_plan.md).
#: Every other group (target lags/rolling, availability-lagged externals,
#: derivatives, raw externals, resample/imputation flags) is observed-only.
KNOWN_FUTURE_GROUPS: frozenset[str] = frozenset({"calendar", "weather", "horizon"})

PredictMode = Literal["step1", "all"]


@runtime_checkable
class SequenceForecaster(Protocol):
    """Interface of the sequence wrappers (``training.wrappers``).

    Attributes:
        requires_context: Always ``True`` — predict needs history.
        native_horizon: ``True`` when one forward pass emits all H steps.
    """

    requires_context: bool
    native_horizon: bool

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series | np.ndarray,
        *,
        timestamps: pd.Series,
        feature_groups: Mapping[str, str],
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | np.ndarray | None = None,
        val_timestamps: pd.Series | None = None,
    ) -> Any:
        """Fit on contiguous-in-time rows (gaps allowed), validate on val."""
        ...

    def predict(
        self,
        X: pd.DataFrame,
        *,
        timestamps: pd.Series | None = None,
        history: pd.DataFrame | None = None,
        y: pd.Series | np.ndarray | None = None,
        mode: PredictMode = "step1",
    ) -> np.ndarray:
        """Predict the eval rows given the preceding history.

        ``mode="step1"`` returns ``(n,)`` — the one-step forecast for every
        eval row (finite for every row). ``mode="all"`` returns ``(n, H)`` —
        row i holds steps 1..H from origin i (NaN where unavailable).
        """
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


def feature_groups(
    schema: FeatureSchema, feature_cols: Sequence[str]
) -> dict[str, str]:
    """``{column: schema group}`` for the model's input columns."""
    return {name: schema.columns[name].group for name in feature_cols}


def history_before(
    clean: pd.DataFrame,
    eval_mask: np.ndarray,
    feature_cols: Sequence[str],
    target_col: str,
    n_rows: int | None = None,
) -> pd.DataFrame:
    """The rows preceding the evaluation window (encoder history).

    Args:
        clean: The per-selection clean frame (all splits, time-ordered).
        eval_mask: Boolean mask of the evaluation rows over ``clean``.
        feature_cols: Model input columns.
        target_col: Target column (history carries actuals).
        n_rows: Keep only the last ``n_rows`` history rows (``None`` = all).

    Returns:
        ``timestamp`` + features + target of the rows strictly before the
        first evaluation timestamp.
    """
    columns = ["timestamp", *feature_cols, target_col]
    eval_ts = clean.loc[np.asarray(eval_mask), "timestamp"]
    if eval_ts.empty:
        return clean.iloc[0:0][columns]
    before = clean[clean["timestamp"] < eval_ts.min()][columns]
    if n_rows is not None:
        before = before.tail(n_rows)
    return before.reset_index(drop=True)


def predict_sequence(
    model: Any,
    clean: pd.DataFrame,
    eval_mask: np.ndarray,
    feature_cols: Sequence[str],
    target_col: str,
    mode: PredictMode = "step1",
) -> np.ndarray:
    """Predict a context-requiring model on one split of the clean frame.

    History = every clean row before the split; the eval rows' own actuals
    are passed too, because the encoder of origin ``t + k`` legitimately sees
    actuals up to ``t + k - 1`` (rolling-origin evaluation).

    Args:
        model: A :class:`SequenceForecaster`.
        clean: The clean frame.
        eval_mask: Boolean mask of the split's rows over ``clean``.
        feature_cols: Model input columns.
        target_col: Target column.
        mode: ``"step1"`` → ``(n,)``; ``"all"`` → ``(n, H)``.

    Returns:
        The predictions, one row per eval row.
    """
    eval_rows = clean.loc[np.asarray(eval_mask)]
    history = history_before(clean, eval_mask, feature_cols, target_col)
    return np.asarray(
        model.predict(
            eval_rows[list(feature_cols)],
            timestamps=eval_rows["timestamp"],
            history=history,
            y=eval_rows[target_col].to_numpy(),
            mode=mode,
        ),
        dtype=float,
    )
