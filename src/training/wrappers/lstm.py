"""
training/wrappers/lstm.py — LSTMRegressor wrapper.

sklearn-like ``fit(X, y)`` / ``predict(X)`` over PyTorch + Lightning. Builds
fixed-length sequences internally from ``sequence_length`` so the training loop
sees the same 2-D `ndarray` the superset loader produces. Exposes
``training_history_`` (per-epoch loss) for the loss-curve artifact.

All hyperparameters flow through ``model.params``; no wrapper-specific config keys.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import numpy.typing as npt
import pytorch_lightning as pl
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

MODULE_LOGGER_NAME = "src.training.wrappers.lstm"
logger = logging.getLogger(MODULE_LOGGER_NAME)


class _LSTMModule(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int,
                 dropout: float) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class _LitLSTM(pl.LightningModule):
    def __init__(self, module: nn.Module, learning_rate: float) -> None:
        super().__init__()
        self.module = module
        self.learning_rate = learning_rate
        self.history: list[dict[str, float]] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.module(x)

    def training_step(self, batch, batch_idx) -> torch.Tensor:
        x, y = batch


class LSTMRegressor:
    """LSTM regressor with a scikit-learn-like ``fit`` / ``predict`` interface.

    Sequences are built from the last ``sequence_length`` rows of each sample;
    a 2-D input of shape (n_samples, n_features) is treated as a univariate
    target series padded with feature context — see ``_to_sequences``.
    """

    def __init__(
        self,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
        sequence_length: int = 168,
        batch_size: int = 32,
        learning_rate: float = 0.001,
        max_epochs: int = 10,
    ) -> None:
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.sequence_length = sequence_length
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.max_epochs = max_epochs
        self.module: _LitLSTM | None = None
        self.n_features_in_: int | None = None
        self.training_history_: list[dict[str, float]] = []

    # -- fit / predict ---------------------------------------------------

    def fit(self, X: npt.ArrayLike, y: npt.ArrayLike) -> "LSTMRegressor":
        """Fit on a 2-D array (n_samples, n_features) like sklearn.

        Each row becomes one training sequence of length ``sequence_length``
        ending at that row; the target is the row's own target value. Rows
        before the first full sequence are dropped.
        """
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32).ravel()
        self.n_features_in_ = X.shape[1]

        X_seq, y_seq = self._to_sequences(X, y)
        if X_seq.shape[0] == 0:
            raise ValueError(
                f"LSTMRegressor: not enough rows for sequence_length={self.sequence_length} "
                f"(got {X.shape[0]} rows)"
            )

        dataset = TensorDataset(
            torch.from_numpy(X_seq), torch.from_numpy(y_seq)
        )
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)

        self.module = _LitLSTM(
            _LSTMModule(
                input_size=self.n_features_in_,
                hidden_size=self.hidden_size,
                num_layers=self.num_layers,
                dropout=self.dropout,
            ),
            learning_rate=self.learning_rate,
        )
        trainer = pl.Trainer(
            max_epochs=self.max_epochs,
            enable_checkpointing=False,
            enable_model_summary=False,
            enable_progress_bar=False,
            logger=False,
        )
        trainer.fit(self.module, loader)
        self.training_history_ = list(self.module.history)
        logger.info(
            "LSTMRegressor fit: %s epochs, %s sequences",
            len(self.training_history_), X_seq.shape[0],
        )
        return self

    def predict(self, X: npt.ArrayLike) -> np.ndarray:
        """Predict for a 2-D array; returns shape (n_samples,)."""
        if self.module is None:
            raise RuntimeError("LSTMRegressor must be fit before predict")
        self.module.eval()
        X = np.asarray(X, dtype=np.float32)
        X_seq, _ = self._to_sequences(X, np.zeros(X.shape[0]))
        with torch.no_grad():
            preds = self.module(torch.from_numpy(X_seq)).numpy()
        # Align back to the input frame: rows without a full sequence → nan.
        out = np.full(X.shape[0], np.nan, dtype=np.float32)
        out[self.sequence_length - 1:] = preds.ravel()
        return out

    # -- internals -------------------------------------------------------

    def _to_sequences(
        self, X: np.ndarray, y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Slide a window of ``sequence_length`` over rows."""
        n = X.shape[0]
        if n < self.sequence_length:
            return (
                np.empty((0, self.sequence_length, self.n_features_in_ or X.shape[1]), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
            )
        starts = np.arange(n - self.sequence_length + 1)
        X_seq = np.stack([X[s : s + self.sequence_length] for s in starts])
        y_seq = y[self.sequence_length - 1:]
        return X_seq.astype(np.float32), y_seq.astype(np.float32)
        y_hat = self(x)
        loss = nn.functional.mse_loss(y_hat, y)
        self.log("train_loss", loss)
        return loss

    def on_train_epoch_end(self) -> None:
        metrics = self.trainer.logged_metrics
        loss = metrics.get("train_loss")
        if loss is not None:
            self.history.append(
                {"iteration": len(self.history) + 1, "loss": float(loss)}
            )

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.learning_rate)