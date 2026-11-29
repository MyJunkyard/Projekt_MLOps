"""
training/wrappers/ — sklearn-like model wrappers for non-XGBoost architectures.

Wrappers expose ``fit(X, y)`` / ``predict(X)`` so ``training.loader.load_model``
stays model-agnostic. Iterative wrappers additionally expose
``training_history_`` (list of {"iteration", "loss"}) for the loss-curve
artifact logged by ``training.registry.log_to_mlflow``.
"""

from src.training.wrappers.lstm import LSTMRegressor
from src.training.wrappers.tft import TFTRegressor

__all__ = ["LSTMRegressor", "TFTRegressor"]
