"""training/wrappers/ — sequence-model wrappers (LSTM, TFT).

Both implement the ``training.sequence.SequenceForecaster`` contract
(``fit`` with timestamps / feature availability / val split, ``predict`` with
history) and expose ``training_history_`` for the loss-curve artifact.

Imports are **lazy** (PEP 562 ``__getattr__``): importing this package — or
``TFTRegressor`` — never imports the other wrapper, and nothing here imports
torch until a wrapper class is actually requested, so the training package
stays importable without the ``[deep]`` extra.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # static analysers see the names; runtime stays lazy
    from src.training.wrappers.lstm import LSTMRegressor
    from src.training.wrappers.tft import TFTRegressor

__all__ = ["LSTMRegressor", "TFTRegressor"]

_MODULES = {
    "LSTMRegressor": "src.training.wrappers.lstm",
    "TFTRegressor": "src.training.wrappers.tft",
}


def __getattr__(name: str) -> Any:
    """Import a wrapper class on first access."""
    if name in _MODULES:
        return getattr(importlib.import_module(_MODULES[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
