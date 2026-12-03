"""training/wrappers/tft.py — ``TFTRegressor`` (EXP-021), a sequence model.

A Temporal Fusion Transformer (``pytorch-forecasting``) behind the pipeline's
sequence contract.

The wrapper:

- builds a ``TimeSeriesDataSet`` with an integer ``time_idx`` derived from
  the timestamps (gaps allowed — ``allow_missing_timesteps``), one series id,
  the target as an observed real, **known-future** reals from the columns whose
  availability is ``known_future``/``forecastable`` (calendar, weather) and
  **observed-only** reals from everything else
  (``common.families.is_known_future``);
- trains ``TemporalFusionTransformer.from_dataset`` (variable selection,
  LSTM encoder/decoder, interpretable multi-head attention, quantile loss)
  with a CPU ``lightning`` trainer, early stopping on the validation split and
  the best epoch's weights restored;
- is **natively multi-horizon**: the decoder emits ``max_prediction_length``
  (= ``temporal.horizon``) steps per origin (``temporal.strategy: native``);
  under ``single_step`` the pipeline uses step 1;
- predicts with the preceding rows as encoder history (``predict`` without
  ``history`` raises);
- pickles as weights + hyperparameters + dataset parameters (no trainer /
  dataloaders), so ``mlflow.sklearn.log_model`` (cloudpickle) works;
- exposes ``feature_importances_`` from the variable-selection weights.

TODO: Stage 5 - serve the TFT (docs/bugfix_tft_plan.md, "What TFT needs").

Requires the ``[deep]`` extra; imported lazily by ``training.wrappers``.
"""

from __future__ import annotations

import copy
import io
import logging
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from src.common.families import is_known_future

MODULE_LOGGER_NAME = "src.training.wrappers.tft"
logger = logging.getLogger(MODULE_LOGGER_NAME)

_TARGET = "target__"
_GROUP = "series__"
_TIME_IDX = "time_idx"

_HISTORY_MISSING = (
    "TFTRegressor.predict needs the preceding rows as `history` and the "
    "evaluation rows' timestamps: its encoder reads the last "
    "max_encoder_length steps of features and actual prices. The pipeline "
    "passes them via training.sequence.predict_sequence; /predict cannot "
    "(planned for Stage 5 — docs/bugfix_tft_plan.md, 'What TFT needs')."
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
        max_encoder_length: Encoder (history) length in native steps.
        max_prediction_length: Decoder length H; ``None`` = set by the
            pipeline from ``temporal.horizon`` (1 when fitted directly).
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
        target_normalizer: ``"encoder"`` (per-window) or ``"global"``.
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
        self.feature_availability_: dict[str, str] = {}
        self.feature_importances_: np.ndarray = np.array([])
        self.dataset_parameters_: dict[str, Any] | None = None
        self.target_name_: str | None = None
        self.step_: pd.Timedelta | None = None
        self.ts0_: pd.Timestamp | None = None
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

    # -- frames ------------------------------------------------------------------

    def _long_frame(
        self, X: pd.DataFrame, y: Any, timestamps: pd.Series
    ) -> pd.DataFrame:
        """Feature frame + target + series id + integer ``time_idx``."""
        frame = pd.DataFrame(
            np.asarray(X[self.feature_names_], dtype=float),
            columns=self.feature_names_,
        )
        frame[_TARGET] = np.asarray(y, dtype=float)
        frame[_GROUP] = "PL"
        ts = pd.Series(pd.to_datetime(timestamps)).reset_index(drop=True)
        frame[_TIME_IDX] = ((ts - self.ts0_) / self.step_).round().astype(int)
        return frame.drop_duplicates(_TIME_IDX, keep="last").reset_index(drop=True)

    def _dataset_kwargs(self, pf: Any) -> dict[str, Any]:
        known = [c for c in self.feature_names_
                 if is_known_future(self.feature_availability_.get(c))]
        observed = [c for c in self.feature_names_ if c not in known]
        normalizer = (
            pf.data.EncoderNormalizer()
            if self.target_normalizer == "encoder"
            else pf.data.GroupNormalizer(groups=[_GROUP])
        )
        return {
            "time_idx": _TIME_IDX,
            "target": _TARGET,
            "group_ids": [_GROUP],
            "max_encoder_length": self.max_encoder_length,
            "min_encoder_length": max(1, self.max_encoder_length // 2),
            "max_prediction_length": self.horizon,
            "time_varying_known_reals": [*known, _TIME_IDX],
            "time_varying_unknown_reals": [_TARGET, *observed],
            "target_normalizer": normalizer,
            "add_relative_time_idx": True,
            "add_target_scales": True,
            "add_encoder_length": True,
            "allow_missing_timesteps": True,
        }

    # -- fit -----------------------------------------------------------------------

    def fit(
        self,
        X: pd.DataFrame,
        y: Any,
        *,
        timestamps: pd.Series,
        feature_availability: Mapping[str, str],
        X_val: pd.DataFrame | None = None,
        y_val: Any = None,
        val_timestamps: pd.Series | None = None,
    ) -> TFTRegressor:
        """Train the TFT; early-stop on the validation split.

        Args:
            X: Training features (time-ordered, gaps allowed).
            y: Training target.
            timestamps: Training timestamps.
            feature_availability: ``{column: availability}`` — decides
                known-future vs observed-only inputs.
            X_val: Validation features (continuing after the train rows).
            y_val: Validation target.
            val_timestamps: Validation timestamps.

        Returns:
            ``self``.

        Raises:
            ValueError: Too little data for one encoder + decoder window.
        """
        pl, pf, torch = _import_deep()
        pl.seed_everything(self.random_state, workers=True, verbose=False)

        self.feature_names_ = list(X.columns)
        self.feature_availability_ = dict(feature_availability)
        self.target_name_ = getattr(y, "name", None)
        ts = pd.Series(pd.to_datetime(timestamps)).reset_index(drop=True)
        diffs = ts.diff().dropna()
        self.step_ = diffs.median() if len(diffs) else pd.Timedelta(hours=1)
        self.ts0_ = ts.iloc[0]

        train_frame = self._long_frame(X, y, ts)
        if len(train_frame) < self.max_encoder_length // 2 + self.horizon:
            raise ValueError(
                f"TFTRegressor: {len(train_frame)} training rows cannot hold one "
                f"encoder ({self.max_encoder_length // 2}+) + decoder "
                f"({self.horizon}) window"
            )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            train_ds = pf.TimeSeriesDataSet(train_frame, **self._dataset_kwargs(pf))
        self.dataset_parameters_ = train_ds.get_parameters()

        val_loader = None
        if X_val is not None and y_val is not None and len(X_val):
            val_frame = self._long_frame(X_val, y_val, val_timestamps)
            combined = pd.concat([train_frame, val_frame], ignore_index=True)
            val_ds = pf.TimeSeriesDataSet.from_dataset(
                train_ds,
                combined.drop_duplicates(_TIME_IDX, keep="last"),
                stop_randomization=True,
                predict=False,
                min_prediction_idx=int(val_frame[_TIME_IDX].min()),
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
            "TFTRegressor fit: %d epoch(s), H=%d, %d known / %d observed inputs",
            len(history.history),
            self.horizon,
            len(self._dataset_kwargs(pf)["time_varying_known_reals"]) - 1,
            len(self._dataset_kwargs(pf)["time_varying_unknown_reals"]) - 1,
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

    def predict(
        self,
        X: pd.DataFrame,
        *,
        timestamps: pd.Series | None = None,
        history: pd.DataFrame | None = None,
        y: Any = None,
        mode: str = "step1",
    ) -> np.ndarray:
        """Forecast every evaluation row from the history before it.

        Args:
            X: Evaluation features (time-ordered).
            timestamps: Their timestamps (required).
            history: Preceding rows: ``timestamp``, the feature columns and
                the target (column named like the training target).
                Required; may be empty only if the evaluation rows hold
                enough encoder history themselves.
            y: Actual targets of the evaluation rows (rolling-origin
                evaluation: origin ``t + k`` encodes actuals up to
                ``t + k - 1``). Required.
            mode: ``"step1"`` → ``(n,)``; ``"all"`` → ``(n, H)`` (row i =
                steps 1..H from origin i, NaN beyond the available rows).

        Returns:
            The predictions.

        Raises:
            RuntimeError: Before ``fit``.
            ValueError: Missing history / timestamps / actuals, or an
                evaluation row without a forecast window (``step1``).
        """
        if self.dataset_parameters_ is None:
            raise RuntimeError("TFTRegressor must be fit before predict")
        if history is None or timestamps is None or y is None:
            raise ValueError(_HISTORY_MISSING)
        if mode not in ("step1", "all"):
            raise ValueError(f"mode must be 'step1' or 'all', got {mode!r}")
        _, pf, _ = _import_deep()

        eval_frame = self._long_frame(X, y, timestamps)
        frames = [eval_frame]
        if len(history):
            target_col = self.target_name_ if self.target_name_ in history else next(
                c for c in history.columns
                if c != "timestamp" and c not in self.feature_names_
            )
            frames.insert(
                0,
                self._long_frame(
                    history[self.feature_names_],
                    history[target_col],
                    history["timestamp"],
                ),
            )
        frame = pd.concat(frames, ignore_index=True).drop_duplicates(
            _TIME_IDX, keep="last"
        )
        first_eval = int(eval_frame[_TIME_IDX].min())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            dataset = pf.TimeSeriesDataSet.from_parameters(
                self.dataset_parameters_,
                frame,
                stop_randomization=True,
                predict=False,
                min_prediction_idx=first_eval,
                min_prediction_length=1,
            )
        net = self._ensure_net()
        out = net.predict(
            dataset.to_dataloader(
                train=False, batch_size=self.batch_size, num_workers=self.num_workers
            ),
            mode="prediction",
            return_index=True,
            return_decoder_lengths=True,
            trainer_kwargs=_quiet_trainer_kwargs(),
        )
        preds = out.output.detach().cpu().numpy()
        lengths = out.decoder_lengths.detach().cpu().numpy()
        starts = out.index[_TIME_IDX].to_numpy()

        # One window per decoder start: keep the longest.
        best: dict[int, int] = {}
        for i, (start, length) in enumerate(zip(starts, lengths, strict=True)):
            if int(start) not in best or length > lengths[best[int(start)]]:
                best[int(start)] = i
        eval_idx = set(eval_frame[_TIME_IDX].to_numpy().tolist())
        row_idx = (
            ((pd.Series(pd.to_datetime(timestamps)).reset_index(drop=True) - self.ts0_)
             / self.step_)
            .round()
            .astype(int)
            .to_numpy()
        )
        result = np.full((len(row_idx), self.horizon), np.nan)
        for row, t in enumerate(row_idx):
            if t in best and t in eval_idx:
                i = best[t]
                result[row, : lengths[i]] = preds[i, : lengths[i]]
        if mode == "all":
            return result
        missing = int(np.isnan(result[:, 0]).sum())
        if missing:
            raise ValueError(
                f"TFTRegressor: {missing} evaluation row(s) have no forecast "
                "window (too little encoder history before them)"
            )
        return result[:, 0]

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
