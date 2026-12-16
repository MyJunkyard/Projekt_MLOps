"""training/wrappers/lstm.py — ``LSTMRegressor`` (EXP-020), a sequence model.

A natively multi-horizon encoder–head network on the per-origin samples of
``modeling.sequence``:

- an LSTM reads the ``sequence_length`` superset rows before the origin
  (their features and their targets, all known at the origin);
- a shared head maps the LSTM's last hidden state together with each step's
  own features (known at the origin: calendar of the target hour, the
  origin's latest values) to that step's forecast, so one forward pass emits
  all H steps (``temporal.strategy: native``).

Features and target are standardised with the training statistics (missing
values become the mean). The statistics are accumulated over chunks of samples
and the float32 tensors are filled chunk by chunk, so the float64 encoder
windows of the whole training set never exist at once. The loss is the
squared (default) or the absolute error of the scaled target; training tracks
a validation loss with early stopping and restores the best epoch's weights.
Implements the ``modeling.sequence.SequenceForecaster`` contract.

Requires the ``[deep]`` extra; imported lazily by ``training.wrappers``.
"""

from __future__ import annotations

import copy
import io
import logging
from typing import Any

import lightning.pytorch as pl
import numpy as np
import torch
from lightning.pytorch.callbacks import Callback, EarlyStopping
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.modeling.sequence import SequenceSamples

MODULE_LOGGER_NAME = "src.training.wrappers.lstm"
logger = logging.getLogger(MODULE_LOGGER_NAME)


#: Relative std below which a training feature counts as constant.
_CONSTANT_STD = 1e-9

#: Samples whose float64 windows exist at once (statistics, tensors).
_CHUNK = 256

#: Training losses by parameter value.
_LOSSES: dict[str, type[nn.Module]] = {"mse": nn.MSELoss, "mae": nn.L1Loss}


class _LSTMNet(nn.Module):
    """LSTM over the encoder; shared head over (hidden state, step features)."""

    def __init__(
        self,
        n_features: int,
        hidden_size: int,
        num_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features + 1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size + n_features, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, encoder: torch.Tensor, decoder: torch.Tensor) -> torch.Tensor:
        """``encoder (B, L, F+1)``, ``decoder (B, H, F)`` → ``(B, H)``."""
        _, (hidden, _) = self.lstm(encoder)
        last = hidden[-1].unsqueeze(1).expand(-1, decoder.shape[1], -1)
        return self.head(torch.cat([last, decoder], dim=-1)).squeeze(-1)


class _LitLSTM(pl.LightningModule):
    """Lightning module: a :data:`_LOSSES` loss on scaled targets, Adam."""

    def __init__(self, net: nn.Module, learning_rate: float, loss: str) -> None:
        super().__init__()
        self.net = net
        self.learning_rate = learning_rate
        self.loss_fn = _LOSSES[loss]()

    def forward(self, encoder: torch.Tensor, decoder: torch.Tensor) -> torch.Tensor:
        return self.net(encoder, decoder)

    def training_step(self, batch, batch_idx) -> torch.Tensor:
        encoder, decoder, y = batch
        loss = self.loss_fn(self(encoder, decoder), y)
        self.log("train_loss", loss, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx) -> torch.Tensor:
        encoder, decoder, y = batch
        loss = self.loss_fn(self(encoder, decoder), y)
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


class LSTMRegressor:
    """LSTM encoder + step head with a ``SequenceForecaster`` interface.

    Args:
        hidden_size: LSTM hidden units.
        num_layers: Stacked LSTM layers.
        dropout: Dropout between LSTM layers (ignored for one layer).
        sequence_length: Encoder length in superset rows (hours at hourly
            resolution).
        batch_size: Training batch size.
        learning_rate: Adam learning rate.
        max_epochs: Maximum training epochs.
        early_stopping_patience: Epochs without val-loss improvement before
            stopping (only with a validation split).
        loss: ``"mse"`` (the forecast is the conditional mean) or ``"mae"``
            (the conditional median).
        random_state: Seed for weights and batching.

    Raises:
        ValueError: If ``loss`` is unknown.
    """

    requires_context = True
    native_horizon = True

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
        loss: str = "mse",
        random_state: int = 42,
    ) -> None:
        if loss not in _LOSSES:
            raise ValueError(f"loss must be one of {sorted(_LOSSES)}, got {loss!r}")
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.sequence_length = sequence_length
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.max_epochs = max_epochs
        self.early_stopping_patience = early_stopping_patience
        self.loss = loss
        self.random_state = random_state
        self.n_features_in_: int | None = None
        self.horizon_: int | None = None
        self.feature_names_: list[str] = []
        self.training_history_: list[dict[str, float]] = []
        self._net: _LSTMNet | None = None
        self._state_bytes: bytes | None = None

    @property
    def encoder_length(self) -> int:
        """Encoder length the samples are built with."""
        return int(self.sequence_length)

    # -- sklearn-style params ------------------------------------------------

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Constructor parameters (sklearn convention)."""
        return {
            name: getattr(self, name)
            for name in (
                "hidden_size", "num_layers", "dropout", "sequence_length",
                "batch_size", "learning_rate", "max_epochs",
                "early_stopping_patience", "loss", "random_state",
            )
        }

    def set_params(self, **params: Any) -> LSTMRegressor:
        """Set constructor parameters (sklearn convention)."""
        for name, value in params.items():
            setattr(self, name, value)
        return self

    # -- scaling -------------------------------------------------------------

    @staticmethod
    def _chunks(samples: SequenceSamples) -> list[slice]:
        """Consecutive sample slices of at most :data:`_CHUNK` samples."""
        return [slice(lo, lo + _CHUNK) for lo in range(0, len(samples), _CHUNK)]

    def _feature_stats(self, samples: SequenceSamples) -> tuple[np.ndarray, np.ndarray]:
        """Per-feature mean and std over every encoder and decoder row.

        The values of ``nanmean`` / ``nanstd`` (ddof 0) of the stacked rows,
        accumulated chunk by chunk in two passes; a feature without any value
        gets 0 for both.
        """
        n_features = len(samples.feature_names)

        def row_blocks():
            for part in self._chunks(samples):
                yield samples.batch(part)[0].reshape(-1, n_features)
            yield samples.decoder.reshape(-1, n_features)

        total = np.zeros(n_features)
        count = np.zeros(n_features)
        for rows in row_blocks():
            valid = ~np.isnan(rows)
            total += np.where(valid, rows, 0.0).sum(axis=0)
            count += valid.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = total / count
        squares = np.zeros(n_features)
        for rows in row_blocks():
            deviation = rows - mean
            squares += np.nansum(deviation * deviation, axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            std = np.sqrt(squares / count)
        return np.nan_to_num(mean), np.nan_to_num(std)

    def _tensors(
        self, samples: SequenceSamples, with_target: bool
    ) -> tuple[torch.Tensor, ...]:
        """Scaled ``(encoder, decoder[, y])`` tensors; NaN becomes the mean.

        Computed in float64 per chunk of samples and stored as float32.
        """
        n, length, horizon = len(samples), samples.encoder_length, samples.horizon
        n_features = len(samples.feature_names)
        encoder = np.empty((n, length, n_features + 1), dtype=np.float32)
        decoder = np.empty((n, horizon, n_features), dtype=np.float32)
        for part in self._chunks(samples):
            enc, enc_y, dec, _ = samples.batch(part)
            enc_X = (enc - self.x_mean_) / self.x_std_
            enc_y = (enc_y - self.y_mean_) / self.y_std_
            encoder[part] = np.nan_to_num(
                np.concatenate([enc_X, enc_y[..., None]], axis=-1)
            )
            decoder[part] = np.nan_to_num((dec - self.x_mean_) / self.x_std_)
        arrays = [encoder, decoder]
        if with_target:
            arrays.append(((samples.y - self.y_mean_) / self.y_std_).astype(np.float32))
        return tuple(torch.from_numpy(a) for a in arrays)

    # -- fit / predict -------------------------------------------------------

    def fit(
        self, train: SequenceSamples, val: SequenceSamples | None = None
    ) -> LSTMRegressor:
        """Fit on the train samples; early-stop on the val samples.

        Args:
            train: Training samples (one per origin).
            val: Validation samples (enables val loss + early stopping).

        Returns:
            ``self``.

        Raises:
            ValueError: If there are no training samples, or their encoder
                length differs from ``sequence_length``.
        """
        if len(train) == 0:
            raise ValueError("LSTMRegressor: no training samples")
        if train.encoder_length != self.sequence_length:
            raise ValueError(
                f"LSTMRegressor: samples have encoder length "
                f"{train.encoder_length}, expected {self.sequence_length}"
            )
        pl.seed_everything(self.random_state, workers=True, verbose=False)
        self.feature_names_ = list(train.feature_names)
        self.n_features_in_ = len(self.feature_names_)
        self.horizon_ = train.horizon
        self.x_mean_, std = self._feature_stats(train)
        # A feature constant in training up to float noise keeps scale 1: a
        # std near 0 would turn rounding differences into large inputs.
        constant = std <= _CONSTANT_STD * np.maximum(1.0, np.abs(self.x_mean_))
        self.x_std_ = np.where(constant, 1.0, std)
        self.y_mean_ = float(np.nanmean(train.y))
        self.y_std_ = float(np.nanstd(train.y)) or 1.0

        train_loader = DataLoader(
            TensorDataset(*self._tensors(train, with_target=True)),
            batch_size=self.batch_size,
            shuffle=True,
        )
        val_loader = None
        if val is not None and len(val):
            val_loader = DataLoader(
                TensorDataset(*self._tensors(val, with_target=True)),
                batch_size=self.batch_size,
                shuffle=False,
            )

        self._net = _LSTMNet(
            self.n_features_in_, self.hidden_size, self.num_layers, self.dropout
        )
        lit = _LitLSTM(self._net, self.learning_rate, self.loss)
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
            "LSTMRegressor fit: %d epoch(s), H=%d, best loss %.4f",
            len(history.history),
            self.horizon_,
            history.best_loss,
        )
        return self

    def predict(self, samples: SequenceSamples) -> np.ndarray:
        """``(n, H)`` forecasts, one row per sample.

        Raises:
            RuntimeError: Before ``fit``.
            TypeError: If called with a feature matrix instead of samples
                (the model needs the history before each origin).
        """
        if self.n_features_in_ is None:
            raise RuntimeError("LSTMRegressor must be fit before predict")
        if not isinstance(samples, SequenceSamples):
            raise TypeError(
                "LSTMRegressor.predict needs SequenceSamples (the history "
                "before each origin); use POST /forecast"
            )
        encoder, decoder = self._tensors(samples, with_target=False)
        net = self._ensure_net()
        net.eval()
        with torch.no_grad():
            scaled = net(encoder, decoder).numpy()
        return scaled.astype(float) * self.y_std_ + self.y_mean_

    def prepare(self) -> None:
        """Rebuild the network from the pickled weights before the first predict.

        Serving calls it once at load, so a broken model fails there and not
        at the first request.

        Raises:
            RuntimeError: Before ``fit``.
        """
        if self.n_features_in_ is None:
            raise RuntimeError("LSTMRegressor must be fit before prepare")
        self._ensure_net().eval()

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
        """Restore the pickled state; the network is rebuilt lazily.

        A state without ``loss`` belongs to a model trained on the default.
        """
        self.__dict__.update({"loss": "mse", **state})
