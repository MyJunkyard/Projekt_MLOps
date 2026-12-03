"""training/wrappers/lstm.py — ``LSTMRegressor`` (EXP-020), a sequence model.

A many-to-one LSTM: the window of the last ``sequence_length`` feature rows
ending at ``t`` predicts the target at ``t`` (the features of row ``t`` are
already lagged, so the window only holds information known at forecast
time). Implements the ``training.sequence.SequenceForecaster`` contract
(``requires_context = True``, ``native_horizon = False``): it runs under
``temporal.strategy: single_step`` and needs the preceding rows as history
at predict time.

Behaviour:

- the Lightning module uses ``lightning.pytorch`` (what the ``[deep]`` extra
  installs);
- the preceding rows (``history``) warm the windows up, so every row gets a
  finite prediction (sklearn metrics and JSON serving reject NaN);
- windows live on a regular time grid, so they never silently span rows
  dropped by the NaN policy (short gaps forward-filled, the rest zero =
  mean);
- features and target are scaled; training tracks a validation loss with
  early stopping.

Requires the ``[deep]`` extra; imported lazily by ``training.wrappers``.
"""

from __future__ import annotations

import copy
import io
import logging
from collections.abc import Mapping
from typing import Any

import lightning.pytorch as pl
import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
from lightning.pytorch.callbacks import Callback, EarlyStopping
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

MODULE_LOGGER_NAME = "src.training.wrappers.lstm"
logger = logging.getLogger(MODULE_LOGGER_NAME)

_HISTORY_MISSING = (
    "LSTMRegressor.predict needs the preceding rows as `history` (a sequence "
    "model's window reaches into the past). The pipeline passes it via "
    "training.sequence.predict_sequence; serving cannot (planned for Stage 5)."
)


class _LSTMNet(nn.Module):
    """LSTM over the window, linear head on the last hidden state."""

    def __init__(
        self, input_size: int, hidden_size: int, num_layers: int, dropout: float
    ) -> None:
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
    """Lightning module: MSE on scaled targets, Adam."""

    def __init__(self, net: nn.Module, learning_rate: float) -> None:
        super().__init__()
        self.net = net
        self.learning_rate = learning_rate
        self.loss_fn = nn.MSELoss()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def training_step(self, batch, batch_idx) -> torch.Tensor:
        x, y = batch
        loss = self.loss_fn(self(x), y)
        self.log("train_loss", loss, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx) -> torch.Tensor:
        x, y = batch
        loss = self.loss_fn(self(x), y)
        self.log("val_loss", loss, on_step=False, on_epoch=True)
        return loss

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.learning_rate)


class _HistoryCallback(Callback):
    """Per-epoch losses + the best (lowest val_loss) weights."""

    def __init__(self) -> None:
        self.history: list[dict[str, float]] = []
        self.best_loss = float("inf")
        self.best_state: dict[str, torch.Tensor] | None = None

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        metrics = trainer.callback_metrics
        entry: dict[str, float] = {"iteration": len(self.history) + 1}
        for key in ("train_loss", "val_loss"):
            if key in metrics:
                entry["loss" if key == "train_loss" else key] = float(metrics[key])
        self.history.append(entry)
        monitored = entry.get("val_loss", entry.get("loss", float("inf")))
        if monitored < self.best_loss:
            self.best_loss = monitored
            self.best_state = copy.deepcopy(pl_module.state_dict())


def _to_numpy(values: Any) -> np.ndarray:
    return np.asarray(values, dtype=np.float32)


class LSTMRegressor:
    """LSTM sequence regressor with a ``SequenceForecaster`` interface.

    Args:
        hidden_size: LSTM hidden units.
        num_layers: Stacked LSTM layers.
        dropout: Dropout between LSTM layers (ignored for one layer).
        sequence_length: Window length in native steps.
        batch_size: Training batch size.
        learning_rate: Adam learning rate.
        max_epochs: Maximum training epochs.
        early_stopping_patience: Epochs without val-loss improvement before
            stopping (only with a validation split).
        max_fill_steps: Gaps up to this many steps are forward-filled on the
            time grid; longer gaps stay empty (zero = mean after scaling).
        random_state: Seed for weights and batching.
    """

    requires_context = True
    native_horizon = False

    def __init__(
        self,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
        sequence_length: int = 168,
        batch_size: int = 32,
        learning_rate: float = 0.001,
        max_epochs: int = 10,
        early_stopping_patience: int = 5,
        max_fill_steps: int = 2,
        random_state: int = 42,
    ) -> None:
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.sequence_length = sequence_length
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.max_epochs = max_epochs
        self.early_stopping_patience = early_stopping_patience
        self.max_fill_steps = max_fill_steps
        self.random_state = random_state
        self.n_features_in_: int | None = None
        self.training_history_: list[dict[str, float]] = []
        self._net: _LSTMNet | None = None
        self._state_bytes: bytes | None = None

    # -- sklearn-style params ------------------------------------------------

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Constructor parameters (sklearn convention)."""
        return {
            name: getattr(self, name)
            for name in (
                "hidden_size", "num_layers", "dropout", "sequence_length",
                "batch_size", "learning_rate", "max_epochs",
                "early_stopping_patience", "max_fill_steps", "random_state",
            )
        }

    def set_params(self, **params: Any) -> LSTMRegressor:
        """Set constructor parameters (sklearn convention)."""
        for name, value in params.items():
            setattr(self, name, value)
        return self

    # -- time grid -------------------------------------------------------------

    def _time_index(self, timestamps: pd.Series | None, n_rows: int) -> np.ndarray:
        """Integer step index of each row (consecutive when no timestamps)."""
        if timestamps is None:
            return np.arange(n_rows)
        ts = pd.Series(pd.to_datetime(timestamps)).reset_index(drop=True)
        return ((ts - self.ts0_) / self.step_).round().astype(int).to_numpy()

    def _grid(self, X: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, int]:
        """Scaled features on a regular grid; returns ``(grid, first_idx)``."""
        first = int(idx.min())
        frame = pd.DataFrame(
            (X - self.x_mean_) / self.x_std_, index=idx - first
        )
        frame = frame[~frame.index.duplicated(keep="last")]
        frame = frame.reindex(range(int(idx.max()) - first + 1))
        frame = frame.ffill(limit=self.max_fill_steps).fillna(0.0)
        return frame.to_numpy(dtype=np.float32), first

    def _windows(self, grid: np.ndarray, ends: np.ndarray) -> np.ndarray:
        """``(len(ends), seq_len, n_features)`` windows ending at ``ends``.

        Positions before the grid start are zero (the scaled mean).
        """
        seq = self.sequence_length
        padded = np.vstack(
            [np.zeros((seq - 1, grid.shape[1]), dtype=np.float32), grid]
        )
        return np.stack([padded[end : end + seq] for end in ends])

    # -- fit / predict -----------------------------------------------------------

    def fit(
        self,
        X: npt.ArrayLike,
        y: npt.ArrayLike,
        *,
        timestamps: pd.Series | None = None,
        feature_availability: Mapping[str, str] | None = None,
        X_val: npt.ArrayLike | None = None,
        y_val: npt.ArrayLike | None = None,
        val_timestamps: pd.Series | None = None,
    ) -> LSTMRegressor:
        """Fit on (possibly gapped) rows; early-stop on the val split.

        Args:
            X: Training features, time-ordered.
            y: Training target.
            timestamps: Row timestamps (``None`` = consecutive steps).
            feature_availability: Unused (the LSTM treats all inputs alike).
            X_val: Validation features (enables val loss + early stopping).
            y_val: Validation target.
            val_timestamps: Validation timestamps.

        Returns:
            ``self``.

        Raises:
            ValueError: If there are fewer rows than ``sequence_length``.
        """
        X_arr, y_arr = _to_numpy(X), _to_numpy(y).ravel()
        if len(X_arr) < self.sequence_length:
            raise ValueError(
                f"LSTMRegressor: not enough rows for sequence_length="
                f"{self.sequence_length} (got {len(X_arr)} rows)"
            )
        pl.seed_everything(self.random_state, workers=True, verbose=False)
        self.n_features_in_ = X_arr.shape[1]
        if timestamps is not None:
            ts = pd.Series(pd.to_datetime(timestamps)).reset_index(drop=True)
            diffs = ts.diff().dropna()
            self.step_ = diffs.median() if len(diffs) else pd.Timedelta(hours=1)
            self.ts0_ = ts.iloc[0]
        else:
            self.step_, self.ts0_ = None, None
        self.x_mean_ = X_arr.mean(axis=0)
        self.x_std_ = np.where(X_arr.std(axis=0) > 0, X_arr.std(axis=0), 1.0)
        self.y_mean_ = float(y_arr.mean())
        self.y_std_ = float(y_arr.std()) or 1.0

        train_loader = self._loader(X_arr, y_arr, timestamps, None, shuffle=True)
        val_loader = None
        if X_val is not None and y_val is not None and len(_to_numpy(y_val)):
            val_loader = self._loader(
                np.vstack([X_arr, _to_numpy(X_val)]),
                np.concatenate([y_arr, _to_numpy(y_val).ravel()]),
                None if timestamps is None
                else pd.concat([pd.Series(timestamps), pd.Series(val_timestamps)]),
                eval_from=len(X_arr),
                shuffle=False,
            )

        self._net = _LSTMNet(
            self.n_features_in_, self.hidden_size, self.num_layers, self.dropout
        )
        lit = _LitLSTM(self._net, self.learning_rate)
        history = _HistoryCallback()
        callbacks: list[Callback] = [history]
        if val_loader is not None:
            callbacks.append(
                EarlyStopping(monitor="val_loss", patience=self.early_stopping_patience)
            )
        trainer = pl.Trainer(
            accelerator="cpu",
            max_epochs=self.max_epochs,
            callbacks=callbacks,
            enable_checkpointing=False,
            logger=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            num_sanity_val_steps=0,
        )
        trainer.fit(lit, train_loader, val_loader)
        if history.best_state is not None:
            lit.load_state_dict(history.best_state)
        self.training_history_ = history.history
        logger.info(
            "LSTMRegressor fit: %d epoch(s), best loss %.4f",
            len(history.history),
            history.best_loss,
        )
        return self

    def _loader(
        self,
        X: np.ndarray,
        y: np.ndarray,
        timestamps: pd.Series | None,
        eval_from: int | None,
        shuffle: bool,
    ) -> DataLoader:
        """Windows ending at each row (from ``eval_from`` on) with their target."""
        idx = self._time_index(timestamps, len(X))
        grid, first = self._grid(X, idx)
        rows = np.arange(len(X)) if eval_from is None else np.arange(eval_from, len(X))
        ends = idx[rows] - first
        xs = torch.from_numpy(self._windows(grid, ends))
        scaled_y = ((y[rows] - self.y_mean_) / self.y_std_).astype(np.float32)
        ys = torch.from_numpy(scaled_y)
        return DataLoader(
            TensorDataset(xs, ys), batch_size=self.batch_size, shuffle=shuffle
        )

    def predict(
        self,
        X: npt.ArrayLike,
        *,
        timestamps: pd.Series | None = None,
        history: pd.DataFrame | None = None,
        y: npt.ArrayLike | None = None,
        mode: str = "step1",
    ) -> np.ndarray:
        """One finite prediction per row, windows warmed up by ``history``.

        Args:
            X: Evaluation features (time-ordered).
            timestamps: Their timestamps (``None`` = consecutive after history).
            history: Preceding rows (``timestamp`` + the feature columns, any
                extra columns ignored). An empty frame is allowed; ``None``
                raises — see the module docstring.
            y: Unused (the LSTM reads features only).
            mode: Only ``"step1"`` (the LSTM is single-step).

        Returns:
            ``(n_samples,)`` predictions.

        Raises:
            RuntimeError: Before ``fit``.
            ValueError: Without ``history`` or with ``mode != "step1"``.
        """
        if self.n_features_in_ is None:
            raise RuntimeError("LSTMRegressor must be fit before predict")
        if history is None:
            raise ValueError(_HISTORY_MISSING)
        if mode != "step1":
            raise ValueError("LSTMRegressor is single-step: use mode='step1'")
        X_arr = _to_numpy(X)
        feature_cols = list(X.columns) if isinstance(X, pd.DataFrame) else None
        hist_X = (
            _to_numpy(history[feature_cols])
            if feature_cols is not None and len(history)
            else np.empty((0, X_arr.shape[1]), dtype=np.float32)
        )
        all_X = np.vstack([hist_X, X_arr])
        all_ts = None
        if timestamps is not None and self.step_ is not None:
            hist_ts = (
                history["timestamp"] if len(history) else pd.Series([], dtype=object)
            )
            all_ts = pd.concat(
                [pd.Series(hist_ts), pd.Series(timestamps)], ignore_index=True
            )
        idx = self._time_index(all_ts, len(all_X))
        grid, first = self._grid(all_X, idx)
        ends = idx[len(hist_X):] - first
        net = self._ensure_net()
        net.eval()
        with torch.no_grad():
            scaled = net(torch.from_numpy(self._windows(grid, ends))).numpy()
        return scaled.astype(float) * self.y_std_ + self.y_mean_

    # -- pickling --------------------------------------------------------------

    def _ensure_net(self) -> _LSTMNet:
        if self._net is None:
            self._net = _LSTMNet(
                int(self.n_features_in_ or 0), self.hidden_size,
                self.num_layers, self.dropout,
            )
            if self._state_bytes is not None:
                self._net.load_state_dict(torch.load(io.BytesIO(self._state_bytes)))
        return self._net

    def __getstate__(self) -> dict[str, Any]:
        """Pickle weights as bytes; never the trainer or loaders."""
        state = self.__dict__.copy()
        if self._net is not None:
            buffer = io.BytesIO()
            torch.save(self._net.state_dict(), buffer)
            state["_state_bytes"] = buffer.getvalue()
        state["_net"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore the pickled state; the network is rebuilt lazily."""
        self.__dict__.update(state)
