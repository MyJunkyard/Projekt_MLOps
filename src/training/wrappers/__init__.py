"""training/wrappers/ — model wrappers (LSTM, TFT, CatBoost categoricals).

The sequence wrappers (``LSTMRegressor``, ``TFTRegressor``) implement the
``training.sequence.SequenceForecaster`` contract (``fit`` with timestamps /
feature availability / val split, ``predict`` with history) and expose
``training_history_`` for the loss-curve artifact.
``CatBoostCategoricalRegressor`` is a tabular model that takes its
categorical columns by name.

Imports are **lazy** (PEP 562 ``__getattr__``): importing this package — or
one wrapper — never imports the others, and nothing here imports torch or
catboost until a wrapper class is actually requested, so the training package
stays importable without the ``[deep]`` or ``[models]`` extra.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # static analysers see the names; runtime stays lazy
    from src.training.wrappers.catboost_categorical import (
        CatBoostCategoricalRegressor,
    )
    from src.training.wrappers.lstm import LSTMRegressor
    from src.training.wrappers.tft import TFTRegressor

__all__ = ["CatBoostCategoricalRegressor", "LSTMRegressor", "TFTRegressor"]

_MODULES = {
    "CatBoostCategoricalRegressor": "src.training.wrappers.catboost_categorical",
    "LSTMRegressor": "src.training.wrappers.lstm",
    "TFTRegressor": "src.training.wrappers.tft",
}


def __getattr__(name: str) -> Any:
    """Import a wrapper class on first access."""
    if name in _MODULES:
        return getattr(importlib.import_module(_MODULES[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
