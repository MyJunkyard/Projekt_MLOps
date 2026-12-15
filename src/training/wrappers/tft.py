"""training/wrappers/tft.py — ``TFTRegressor`` (EXP-021), a sequence model.

A Temporal Fusion Transformer (``pytorch-forecasting``) behind the pipeline's
sequence contract (``training.sequence``).

The wrapper:

- turns the per-origin ``SequenceSamples`` into a ``TimeSeriesDataSet`` with
  **one series per origin** of exactly ``encoder + H`` rows, so every series
  yields one window: the encoder rows (the superset rows before the origin,
  with their targets) and the H decoder steps;
- feeds every feature as a **known** real — in the encoder each row's own
  values, in the decoder the step's values as known at the origin — and the
  target as the only unknown real, so no decoder input is later than the
  origin;
- trains ``TemporalFusionTransformer.from_dataset`` (variable selection,
  LSTM encoder/decoder, interpretable multi-head attention, quantile loss)
  with a CPU ``lightning`` trainer, early stopping on the validation samples
  and the best epoch's weights restored;
- is **natively multi-horizon**: the decoder emits all H steps of an origin
  (``temporal.strategy: native``);
- pickles as weights + hyperparameters + dataset parameters (no trainer /
  dataloaders), so ``mlflow.sklearn.log_model`` (cloudpickle) works;
- exposes ``feature_importances_`` from the variable-selection weights.

Served by ``POST /forecast`` and ``python -m src forecast``
(``src.serving.forecast``); :meth:`TFTRegressor.prepare` rebuilds the network
at load.

Requires the ``[deep]`` extra; imported lazily by ``training.wrappers``.
"""

from __future__ import annotations

import copy
import io
import itertools
import logging
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from src.training.sequence import SequenceSamples

MODULE_LOGGER_NAME = "src.training.wrappers.tft"
logger = logging.getLogger(MODULE_LOGGER_NAME)

_TARGET = "target__"
_GROUP = "series__"
_TIME_IDX = "time_idx"

_SAMPLES_NEEDED = (
    "TFTRegressor.predict needs SequenceSamples (the history before each "
    "origin); use POST /forecast"
)

_PARAM_NAMES = (
    "max_encoder_length",
    "max_prediction_length",
    "hidden_size",
    "lstm_layers",
    "attention_head_size",
    "dropout",
    "hidden_continuous_size",
    "learning_rate",
    "batch_size",
    "max_epochs",
    "early_stopping_patience",
    "gradient_clip_val",
    "loss",
    "quantiles",
    "target_normalizer",
    "limit_train_batches",
    "num_workers",
    "random_state",
)


#: Samples whose float64 windows exist at once (fill values, long frame).
_CHUNK = 256


def _chunks(n: int) -> list[slice]:
    """Consecutive sample slices of at most :data:`_CHUNK` samples."""
    return [slice(lo, min(lo + _CHUNK, n)) for lo in range(0, n, _CHUNK)]


def _import_deep() -> tuple[Any, Any, Any]:
    """Import pytorch-forecasting + lightning, with an actionable error."""
    try:
        import lightning.pytorch as pl
        import pytorch_forecasting as pf
        import torch
    except ImportError as exc:  # pragma: no cover - exercised without extra
        raise ImportError(
            "TFTRegressor requires the `deep` extra: "
            'pip install -e ".[dev,deep]"'
        ) from exc
    return pl, pf, torch


class TFTRegressor:
    """Temporal Fusion Transformer with a ``SequenceForecaster`` interface.

    All hyperparameters come from ``model.params``.

    Args:
        max_encoder_length: Encoder length in superset rows (hours at hourly
            resolution).
        max_prediction_length: Decoder length H; ``None`` = taken from the
            training samples.
        hidden_size: Main hidden size of the TFT.
        lstm_layers: LSTM layers in the encoder/decoder.
        attention_head_size: Attention heads.
        dropout: Dropout rate.
        hidden_continuous_size: Hidden size for continuous-variable processing.
        learning_rate: Adam learning rate.
        batch_size: Training batch size.
        max_epochs: Maximum training epochs.
        early_stopping_patience: Epochs without val-loss improvement.
        gradient_clip_val: Gradient clipping value.
        loss: ``"quantile"`` (QuantileLoss, median used as point forecast)
            or ``"mae"``.
        quantiles: Quantiles for the quantile loss (must contain 0.5).
        target_normalizer: ``"encoder"`` (per window) or ``"global"`` (one
            standardisation over all training targets).
        limit_train_batches: Lightning ``limit_train_batches`` (smoke runs).
        num_workers: DataLoader workers (keep 0 on Windows).
        random_state: Seed.
    """

    requires_context = True
    native_horizon = True

    def __init__(
        self,
        max_encoder_length: int = 168,
        max_prediction_length: int | None = None,
        hidden_size: int = 32,
        lstm_layers: int = 1,
        attention_head_size: int = 4,
        dropout: float = 0.1,
        hidden_continuous_size: int = 16,
        learning_rate: float = 1e-3,
        batch_size: int = 64,
        max_epochs: int = 30,
        early_stopping_patience: int = 5,
        gradient_clip_val: float = 0.1,
        loss: str = "quantile",
        quantiles: Sequence[float] = (0.1, 0.5, 0.9),
        target_normalizer: str = "encoder",
        limit_train_batches: int | float | None = None,
        num_workers: int = 0,
        random_state: int = 42,
    ) -> None:
        if loss not in ("quantile", "mae"):
            raise ValueError(f"loss must be 'quantile' or 'mae', got {loss!r}")
        if target_normalizer not in ("encoder", "global"):
            raise ValueError(
                "target_normalizer must be 'encoder' or 'global', "
                f"got {target_normalizer!r}"
            )
        if loss == "quantile" and 0.5 not in tuple(quantiles):
            raise ValueError("quantiles must contain 0.5 (the point forecast)")
        self.max_encoder_length = max_encoder_length
        self.max_prediction_length = max_prediction_length
        self.hidden_size = hidden_size
        self.lstm_layers = lstm_layers
        self.attention_head_size = attention_head_size
        self.dropout = dropout
        self.hidden_continuous_size = hidden_continuous_size
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.early_stopping_patience = early_stopping_patience
        self.gradient_clip_val = gradient_clip_val
        self.loss = loss
        self.quantiles = tuple(quantiles)
        self.target_normalizer = target_normalizer
        self.limit_train_batches = limit_train_batches
        self.num_workers = num_workers
        self.random_state = random_state

        self.training_history_: list[dict[str, float]] = []
        self.feature_names_: list[str] = []
        self.feature_importances_: np.ndarray = np.array([])
        self.dataset_parameters_: dict[str, Any] | None = None
        self.x_fill_: np.ndarray | None = None
        self._net: Any = None
        self._net_hparams: dict[str, Any] | None = None
        self._state_bytes: bytes | None = None

    # -- sklearn-style params ------------------------------------------------

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Constructor parameters (sklearn convention)."""
        return {name: getattr(self, name) for name in _PARAM_NAMES}

    def set_params(self, **params: Any) -> TFTRegressor:
        """Set constructor parameters (sklearn convention)."""
        for name, value in params.items():
            if name not in _PARAM_NAMES:
                raise ValueError(f"unknown TFTRegressor parameter {name!r}")
            setattr(self, name, value)
        return self

    @property
    def horizon(self) -> int:
        """Decoder length H."""
        return int(self.max_prediction_length or 1)

    @property
    def encoder_length(self) -> int:
        """Encoder length the samples are built with."""
        return int(self.max_encoder_length)

    # -- frames ------------------------------------------------------------------

    def _long_frame(
        self,
        samples: SequenceSamples,
        prefix: str,
        with_target: bool,
        dtype: type[np.floating] = np.float64,
    ) -> pd.DataFrame:
        """One series per sample: ``encoder + H`` rows, ``time_idx`` 0..

        Filled chunk by chunk into one preallocated feature array, so the
        windows of all samples never exist twice.

        Args:
            samples: The samples.
            prefix: Group-id prefix (``t``rain, ``v``al, ``p``redict).
            with_target: Use the step targets (else zeros).
            dtype: Feature dtype (``fit`` uses float32 for the large training
                frame; predictions keep float64).
        """
        n, length = len(samples), samples.encoder_length + samples.horizon
        n_features = len(samples.feature_names)
        fill = self.x_fill_ if self.x_fill_ is not None else 0.0
        X = np.empty((n * length, n_features), dtype=dtype)
        targets = np.empty((n, length))
        for part in _chunks(n):
            enc, enc_y, dec, dec_y = samples.batch(part)
            block = np.concatenate([enc, dec], axis=1)
            block = np.where(np.isnan(block), fill, block)
            X[part.start * length : part.stop * length] = block.reshape(-1, n_features)
            targets[part, : samples.encoder_length] = enc_y
            targets[part, samples.encoder_length :] = dec_y if with_target else 0.0
        y = targets.reshape(-1)
        frame = pd.DataFrame(X, columns=self.feature_names_, copy=False)
        frame[_TARGET] = np.nan_to_num(y, nan=float(np.nanmean(y)) if n else 0.0)
        frame[_GROUP] = np.repeat([f"{prefix}{i}" for i in range(n)], length)
        frame[_TIME_IDX] = np.tile(np.arange(length), n)
        return frame

    def _fill_values(self, samples: SequenceSamples) -> np.ndarray:
        """Per-feature ``nanmean`` over every encoder and decoder row (0 if none).

        Accumulated chunk by chunk.
        """
        n_features = len(samples.feature_names)
        total = np.zeros(n_features)
        count = np.zeros(n_features)
        blocks = (samples.batch(part)[0] for part in _chunks(len(samples)))
        for block in itertools.chain(blocks, [samples.decoder]):
            rows = block.reshape(-1, n_features)
            valid = ~np.isnan(rows)
            total += np.where(valid, rows, 0.0).sum(axis=0)
            count += valid.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.nan_to_num(total / count)

    def _dataset_kwargs(self, pf: Any) -> dict[str, Any]:
        normalizer = (
            pf.data.EncoderNormalizer()
            if self.target_normalizer == "encoder"
            else pf.data.TorchNormalizer()
        )
        return {
            "time_idx": _TIME_IDX,
            "target": _TARGET,
            "group_ids": [_GROUP],
            "max_encoder_length": self.max_encoder_length,
            "min_encoder_length": self.max_encoder_length,
            "max_prediction_length": self.horizon,
            "min_prediction_length": self.horizon,
            "time_varying_known_reals": [*self.feature_names_, _TIME_IDX],
            "time_varying_unknown_reals": [_TARGET],
            "target_normalizer": normalizer,
            "add_relative_time_idx": True,
            "add_target_scales": True,
        }

    # -- fit -----------------------------------------------------------------------

    def fit(
        self, train: SequenceSamples, val: SequenceSamples | None = None
    ) -> TFTRegressor:
        """Train the TFT; early-stop on the validation samples.

        Args:
            train: Training samples (one per origin).
            val: Validation samples.

        Returns:
            ``self``.

        Raises:
            ValueError: If there are no training samples, or their encoder
                length differs from ``max_encoder_length``.
        """
        pl, pf, torch = _import_deep()
        if len(train) == 0:
            raise ValueError("TFTRegressor: no training samples")
        if train.encoder_length != self.max_encoder_length:
            raise ValueError(
                f"TFTRegressor: samples have encoder length "
                f"{train.encoder_length}, expected {self.max_encoder_length}"
            )
        pl.seed_everything(self.random_state, workers=True, verbose=False)
        self.feature_names_ = list(train.feature_names)
        self.max_prediction_length = train.horizon
        self.x_fill_ = self._fill_values(train)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            train_ds = pf.TimeSeriesDataSet(
                self._long_frame(train, "t", with_target=True, dtype=np.float32),
                **self._dataset_kwargs(pf),
            )
        self.dataset_parameters_ = train_ds.get_parameters()

        val_loader = None
        if val is not None and len(val):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                val_ds = pf.TimeSeriesDataSet.from_dataset(
                    train_ds,
                    self._long_frame(val, "v", with_target=True, dtype=np.float32),
                    stop_randomization=True,
                    predict=True,
                )
            val_loader = val_ds.to_dataloader(
                train=False, batch_size=self.batch_size, num_workers=self.num_workers
            )
        train_loader = train_ds.to_dataloader(
            train=True, batch_size=self.batch_size, num_workers=self.num_workers
        )

        loss = self._make_loss(pf)
        net = pf.TemporalFusionTransformer.from_dataset(
            train_ds,
            hidden_size=self.hidden_size,
            lstm_layers=self.lstm_layers,
            attention_head_size=self.attention_head_size,
            dropout=self.dropout,
            hidden_continuous_size=self.hidden_continuous_size,
            learning_rate=self.learning_rate,
            loss=loss,
            log_interval=-1,
            reduce_on_plateau_patience=max(1, self.early_stopping_patience // 2),
        )
        history = _make_history_callback(pl)
        callbacks = [history]
        if val_loader is not None:
            callbacks.append(
                pl.callbacks.EarlyStopping(
                    monitor="val_loss", patience=self.early_stopping_patience
                )
            )
        trainer = pl.Trainer(
            accelerator="cpu",
            max_epochs=self.max_epochs,
            gradient_clip_val=self.gradient_clip_val,
            callbacks=callbacks,
            enable_checkpointing=False,
            logger=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            num_sanity_val_steps=0,
            limit_train_batches=self.limit_train_batches or 1.0,
        )
        trainer.fit(net, train_dataloaders=train_loader, val_dataloaders=val_loader)
        if history.best_state is not None:
            net.load_state_dict(history.best_state)
        self.training_history_ = history.history
        self._net = net
        self._net_hparams = dict(net.hparams)
        self.feature_importances_ = self._variable_importances(net, val_loader)
        logger.info(
            "TFTRegressor fit: %d epoch(s), H=%d, encoder %d, %d inputs",
            len(history.history),
            self.horizon,
            self.max_encoder_length,
            len(self.feature_names_),
        )
        return self

    def _make_loss(self, pf: Any) -> Any:
        """The training loss (QuantileLoss with the median, or MAE)."""
        if self.loss == "quantile":
            return pf.metrics.QuantileLoss(quantiles=list(self.quantiles))
        return pf.metrics.MAE()

    def _variable_importances(self, net: Any, loader: Any) -> np.ndarray:
        """Encoder + decoder variable-selection weights per input feature."""
        if loader is None:
            return np.array([])
        try:
            raw = net.predict(
                loader,
                mode="raw",
                trainer_kwargs=_quiet_trainer_kwargs(),
            )
            # v1.x returns the raw network Output directly for mode="raw"
            # (a Prediction wrapper only when return_* flags are set).
            raw_output = getattr(raw, "output", raw)
            interpretation = net.interpret_output(raw_output, reduction="sum")
            weights: dict[str, float] = {}
            for names, key in (
                (net.encoder_variables, "encoder_variables"),
                (net.decoder_variables, "decoder_variables"),
            ):
                for name, value in zip(
                    names, interpretation[key].tolist(), strict=False
                ):
                    weights[name] = weights.get(name, 0.0) + float(value)
            values = np.array([weights.get(n, 0.0) for n in self.feature_names_])
            total = values.sum()
            return values / total if total > 0 else values
        except Exception as exc:  # noqa: BLE001 - interpretation is optional
            logger.warning("TFT variable importances unavailable: %s", exc)
            return np.array([])

    # -- predict -------------------------------------------------------------------

    def predict(self, samples: SequenceSamples) -> np.ndarray:
        """``(n, H)`` forecasts, one row per sample.

        Raises:
            RuntimeError: Before ``fit``.
            TypeError: If called with a feature matrix instead of samples.
        """
        if self.dataset_parameters_ is None:
            raise RuntimeError("TFTRegressor must be fit before predict")
        if not isinstance(samples, SequenceSamples):
            raise TypeError(_SAMPLES_NEEDED)
        if len(samples) == 0:
            return np.empty((0, self.horizon))
        _, pf, _ = _import_deep()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            dataset = pf.TimeSeriesDataSet.from_parameters(
                self.dataset_parameters_,
                self._long_frame(samples, "p", with_target=False),
                stop_randomization=True,
                predict=True,
            )
        net = self._ensure_net()
        out = net.predict(
            dataset.to_dataloader(
                train=False, batch_size=self.batch_size, num_workers=self.num_workers
            ),
            mode="prediction",
            return_index=True,
            trainer_kwargs=_quiet_trainer_kwargs(),
        )
        preds = out.output.detach().cpu().numpy()
        order = out.index[_GROUP].str[1:].astype(int).to_numpy()
        result = np.full((len(samples), self.horizon), np.nan)
        result[order] = preds
        return result

    def prepare(self) -> None:
        """Rebuild the network before the first predict and quiet Lightning.

        Serving calls it once at load, so a missing extra or a broken model
        fails there and not at the first request. Lightning's per-trainer
        banners (accelerator, tips) are lowered to warnings, since every
        predict builds a trainer.

        Raises:
            RuntimeError: Before ``fit``.
            ImportError: Without the ``deep`` extra.
        """
        if self.dataset_parameters_ is None:
            raise RuntimeError("TFTRegressor must be fit before prepare")
        self._ensure_net()
        logging.getLogger("lightning.pytorch.utilities.rank_zero").setLevel(
            logging.WARNING
        )

    # -- pickling ------------------------------------------------------------------

    def _ensure_net(self) -> Any:
        """The trained network, rebuilt from hparams + weights after unpickle."""
        if self._net is None:
            _, pf, torch = _import_deep()
            if self._net_hparams is None or self._state_bytes is None:
                raise RuntimeError("TFTRegressor has no trained weights")
            # The loss is not part of the saved hyperparameters (the TFT
            # excludes it); without it the default 7-quantile loss would be
            # rebuilt and the median index would point at the wrong output.
            hparams = {**self._net_hparams, "loss": self._make_loss(pf)}
            net = pf.TemporalFusionTransformer(**hparams)
            net.load_state_dict(torch.load(io.BytesIO(self._state_bytes)))
            net.eval()
            self._net = net
        return self._net

    def __getstate__(self) -> dict[str, Any]:
        """Weights as bytes + hparams + dataset parameters; no trainer."""
        state = self.__dict__.copy()
        if self._net is not None:
            _, _, torch = _import_deep()
            buffer = io.BytesIO()
            torch.save(self._net.state_dict(), buffer)
            state["_state_bytes"] = buffer.getvalue()
        state["_net"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore the pickled state; the network is rebuilt lazily."""
        self.__dict__.update(state)


def _quiet_trainer_kwargs() -> dict[str, Any]:
    return {
        "accelerator": "cpu",
        "logger": False,
        "enable_checkpointing": False,
        "enable_progress_bar": False,
        "enable_model_summary": False,
    }


def _make_history_callback(pl: Any) -> Any:
    """Per-epoch train/val loss + the best weights (lowest val_loss)."""

    class _History(pl.Callback):
        def __init__(self) -> None:
            self.history: list[dict[str, float]] = []
            self.best_loss = float("inf")
            self.best_state: dict[str, Any] | None = None

        def on_train_epoch_end(self, trainer, pl_module) -> None:
            metrics = trainer.callback_metrics
            entry: dict[str, float] = {"iteration": len(self.history) + 1}
            for key, name in (
                ("train_loss_epoch", "loss"),
                ("train_loss", "loss"),
                ("val_loss", "val_loss"),
            ):
                if key in metrics and name not in entry:
                    entry[name] = float(metrics[key])
            self.history.append(entry)
            monitored = entry.get("val_loss", entry.get("loss", float("inf")))
            if monitored < self.best_loss:
                self.best_loss = monitored
                self.best_state = copy.deepcopy(pl_module.state_dict())

    return _History()
