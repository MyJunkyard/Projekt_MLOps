"""training/target_transform.py — fit on a normalised price.

``model.target_transform`` applies the variance-stabilising transformation
of electricity price forecasting (Uniejewski, Weron & Ziel 2018): with the
rolling median ``m`` and MAD ``s``
of the price known at the origin (the ``target.scale`` columns), the model is
fitted on ``asinh((y − m) / s)`` and its predictions are mapped back with
``m + s · sinh(ẑ)``. The price inputs are normalised with the same
statistics, so the model learns price moves relative to the current level
and the output follows the level even beyond the training range:

- **level** inputs (``target.recent``, ``target.seasonal``, rolling means of
  ``target.rolling``): ``asinh((x − m) / s)``;
- **spread** inputs (rolling stds of ``target.rolling``,
  ``target.derivative``): ``x / s``;
- every other input, including the ``target.scale`` columns, is unchanged.

``s`` is floored at ``scale_floor`` (flat periods). :class:`TargetTransformedModel`
wraps the fitted model so that ``predict`` takes and returns raw values:
evaluation and serving need no change.

**Sequence models** (``temporal.strategy: native``,
:class:`SequenceTargetTransformedModel`): every superset row carries the
``m``/``s`` of its own delivery day's origin. The encoder rows (history) are
normalised with their own day's statistics, the decoder rows and the targets
with the origin's (``m_D``, ``s_D``), so the forecast is mapped back with
statistics known at the origin. The ``target.scale`` columns stay raw inputs:
the model still sees the absolute level and spread.

**Cloudpickle caveat:** pickled by reference — its module path is part of
the pickle (same as ``training.ensemble``).
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from src.common.schema import FeatureSchema
from src.config.models import PipelineConfig
from src.training.sequence import SequenceSamples

MODULE_LOGGER_NAME = "src.training.target_transform"
logger = logging.getLogger(MODULE_LOGGER_NAME)

#: Families whose columns are price levels.
_LEVEL_FAMILIES = frozenset({"target.recent", "target.seasonal"})
#: Families whose columns are price differences.
_SPREAD_FAMILIES = frozenset({"target.derivative"})

#: Statistic of a ``{source}_rolling_{stat}_{w}h`` column
#: (``features.naming.make_rolling_name``; not imported: training reads the
#: superset through ``common`` only).
_ROLLING_STAT_RE = re.compile(r"_rolling_([a-z]+)_\d+h$")


def scale_column_names(target_col: str, window_hours: int) -> tuple[str, str]:
    """Names of the ``target.scale`` median and MAD columns for a window."""
    return (
        f"{target_col}_rolling_median_{window_hours}h",
        f"{target_col}_rolling_mad_{window_hours}h",
    )


def classify_price_columns(
    feature_names: Sequence[str], schema: FeatureSchema
) -> tuple[list[str], list[str]]:
    """Split the price-history inputs into level and spread columns.

    Args:
        feature_names: The model's input columns.
        schema: Schema covering those columns (columns it lacks, e.g.
            ``horizon_step``, are left alone).

    Returns:
        ``(level_columns, spread_columns)`` in ``feature_names`` order.
    """
    level: list[str] = []
    spread: list[str] = []
    for name in feature_names:
        spec = schema.columns.get(name)
        if spec is None:
            continue
        if spec.family in _LEVEL_FAMILIES:
            level.append(name)
        elif spec.family in _SPREAD_FAMILIES:
            spread.append(name)
        elif spec.family == "target.rolling":
            match = _ROLLING_STAT_RE.search(name)
            stat = match.group(1) if match else ""
            (level if stat == "mean" else spread).append(name)
    return level, spread


@dataclass(frozen=True)
class PriceScaler:
    """Normalisation of the price target and price inputs by origin statistics.

    Attributes:
        level_col: Column with the rolling median ``m``.
        scale_col: Column with the rolling MAD ``s``.
        level_cols: Inputs transformed as ``asinh((x − m) / s)``.
        spread_cols: Inputs transformed as ``x / s``.
        floor: Lower bound of ``s``.
    """

    level_col: str
    scale_col: str
    level_cols: tuple[str, ...]
    spread_cols: tuple[str, ...]
    floor: float

    def _stats(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        if not isinstance(X, pd.DataFrame):
            raise TypeError(
                "PriceScaler needs a DataFrame with named columns, got "
                f"{type(X).__name__}"
            )
        needed = (self.level_col, self.scale_col)
        missing = [c for c in needed if c not in X.columns]
        if missing:
            raise KeyError(f"normalisation columns {missing} missing from the input")
        level = X[self.level_col].to_numpy(dtype=float)
        scale = np.maximum(X[self.scale_col].to_numpy(dtype=float), self.floor)
        return level, scale

    def sequence_stats(
        self, values: np.ndarray, feature_names: Sequence[str]
    ) -> tuple[np.ndarray, np.ndarray]:
        """``(m, s)`` of every row of a ``(..., F)`` sequence feature array.

        Raises:
            KeyError: If the statistics are not among ``feature_names``.
        """
        names = list(feature_names)
        missing = [c for c in (self.level_col, self.scale_col) if c not in names]
        if missing:
            raise KeyError(
                f"normalisation columns {missing} missing from the sequence features"
            )
        level = values[..., names.index(self.level_col)].astype(float)
        scale = np.maximum(values[..., names.index(self.scale_col)], self.floor)
        return level, scale.astype(float)

    def _normalise_array(
        self,
        values: np.ndarray,
        feature_names: Sequence[str],
        level: np.ndarray,
        scale: np.ndarray,
    ) -> np.ndarray:
        """``transform_features`` on a ``(..., F)`` array with given ``m``/``s``."""
        names = list(feature_names)
        out = values.astype(float, copy=True)
        for col in self.level_cols:
            if col in names:
                i = names.index(col)
                out[..., i] = np.arcsinh((out[..., i] - level) / scale)
        for col in self.spread_cols:
            if col in names:
                i = names.index(col)
                out[..., i] = out[..., i] / scale
        return out

    def transform_sequence_samples(
        self, samples: SequenceSamples
    ) -> tuple[SequenceSamples, np.ndarray, np.ndarray]:
        """Normalise sequence samples (encoder by row, decoder by origin).

        Encoder rows without statistics (the start of the data) use the
        origin's. The decoder and targets are normalised here; the encoder
        windows are normalised batch by batch when read
        (:meth:`SequenceSamples.batch`), so the encoder rows are not copied.

        Args:
            samples: Raw samples.

        Returns:
            ``(normalised samples, m, s)`` with the ``(n, H)`` decoder
            statistics that :meth:`inverse_target` needs.

        Raises:
            KeyError: If the statistics are not sequence features.
        """
        names = list(samples.feature_names)
        dec_level, dec_scale = self.sequence_stats(samples.decoder, names)
        normalised = samples.with_transform(
            _EncoderPriceTransform(
                self, tuple(names), dec_level[:, :1], dec_scale[:, :1]
            ),
            decoder=self._normalise_array(samples.decoder, names, dec_level, dec_scale),
            y=np.arcsinh((samples.y - dec_level) / dec_scale),
        )
        return normalised, dec_level, dec_scale

    def normalise_encoder(
        self,
        encoder: np.ndarray,
        encoder_y: np.ndarray,
        feature_names: Sequence[str],
        origin_level: np.ndarray,
        origin_scale: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Normalise encoder windows by each row's own statistics.

        Args:
            encoder: ``(b, L, F)`` raw encoder features (modified: missing
                statistics are filled in).
            encoder_y: ``(b, L)`` raw encoder targets.
            feature_names: The ``F`` feature names.
            origin_level: ``(b, 1)`` origin ``m``, for rows without statistics.
            origin_scale: ``(b, 1)`` origin ``s``, likewise.

        Returns:
            ``(encoder, encoder_y)`` normalised.
        """
        names = list(feature_names)
        fallback = ((self.level_col, origin_level), (self.scale_col, origin_scale))
        for col, origin in fallback:
            i = names.index(col)
            column = encoder[..., i]
            encoder[..., i] = np.where(np.isnan(column), origin, column)
        enc_level, enc_scale = self.sequence_stats(encoder, names)
        return (
            self._normalise_array(encoder, names, enc_level, enc_scale),
            np.arcsinh((encoder_y - enc_level) / enc_scale),
        )

    def transform_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """A copy of ``X`` with the price inputs normalised."""
        level, scale = self._stats(X)
        out = X.copy()
        for col in self.level_cols:
            out[col] = np.arcsinh((out[col].to_numpy(dtype=float) - level) / scale)
        for col in self.spread_cols:
            out[col] = out[col].to_numpy(dtype=float) / scale
        return out

    def transform_target(self, y: npt.ArrayLike, X: pd.DataFrame) -> np.ndarray:
        """The normalised target ``asinh((y − m) / s)``."""
        level, scale = self._stats(X)
        return np.arcsinh((np.asarray(y, dtype=float) - level) / scale)

    def inverse_target(self, z: npt.ArrayLike, X: pd.DataFrame) -> np.ndarray:
        """Map normalised values back to prices: ``m + s · sinh(z)``."""
        level, scale = self._stats(X)
        return level + scale * np.sinh(np.asarray(z, dtype=float))


def build_price_scaler(
    cfg: PipelineConfig, feature_names: Sequence[str], schema: FeatureSchema
) -> PriceScaler | None:
    """The scaler for ``model.target_transform``, or ``None`` when it is off.

    Args:
        cfg: Pipeline config.
        feature_names: The model's input columns.
        schema: Schema of those columns.

    Returns:
        The :class:`PriceScaler`, or ``None``.

    Raises:
        ValueError: If the ``target.scale`` columns are not model inputs.
    """
    transform = cfg.model.target_transform
    if transform is None:
        return None
    level_col, scale_col = scale_column_names(
        cfg.data.target_col, transform.window_hours
    )
    missing = [c for c in (level_col, scale_col) if c not in feature_names]
    if missing:
        logger.error("target_transform statistics %s are not selected", missing)
        raise ValueError(
            f"model.target_transform needs {missing} as model inputs — add the "
            "family target.scale to features.select"
        )
    level_cols, spread_cols = classify_price_columns(feature_names, schema)
    logger.info(
        "Target transform %s: %d level and %d spread price inputs normalised",
        transform.kind,
        len(level_cols),
        len(spread_cols),
    )
    return PriceScaler(
        level_col=level_col,
        scale_col=scale_col,
        level_cols=tuple(level_cols),
        spread_cols=tuple(spread_cols),
        floor=transform.scale_floor,
    )


class TargetTransformedModel:
    """A model fitted on normalised prices that predicts raw prices.

    Args:
        model: The fitted model (trained on :meth:`PriceScaler.transform_features`
            inputs and :meth:`PriceScaler.transform_target` targets).
        scaler: The scaler used for fitting.
    """

    def __init__(self, model: Any, scaler: PriceScaler) -> None:
        self.model = model
        self.scaler = scaler

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Raw-price predictions for raw inputs."""
        z = np.asarray(
            self.model.predict(self.scaler.transform_features(X)), dtype=float
        )
        return self.scaler.inverse_target(z, X)

    @property
    def feature_importances_(self) -> np.ndarray:
        """The wrapped model's feature importances."""
        return np.asarray(self.model.feature_importances_)


@dataclass(frozen=True)
class _EncoderPriceTransform:
    """Encoder transform of :meth:`PriceScaler.transform_sequence_samples`.

    A picklable callable (DataLoader workers): normalises a batch of encoder
    windows with the origin statistics of their samples.
    """

    scaler: PriceScaler
    feature_names: tuple[str, ...]
    origin_level: np.ndarray
    origin_scale: np.ndarray

    def __call__(
        self, encoder: np.ndarray, encoder_y: np.ndarray, samples: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        return self.scaler.normalise_encoder(
            encoder,
            encoder_y,
            self.feature_names,
            self.origin_level[samples],
            self.origin_scale[samples],
        )


class SequenceTargetTransformedModel:
    """A sequence model fitted on normalised samples that predicts raw prices.

    ``fit`` and ``predict`` take raw :class:`SequenceSamples`; the wrapped
    model only ever sees :meth:`PriceScaler.transform_sequence_samples`.

    Args:
        model: An unfitted sequence wrapper (``training.wrappers``).
        scaler: The scaler of the model's input columns.
    """

    requires_context = True
    native_horizon = True

    def __init__(self, model: Any, scaler: PriceScaler) -> None:
        self.model = model
        self.scaler = scaler

    @property
    def encoder_length(self) -> int:
        """Encoder length of the wrapped model."""
        return int(self.model.encoder_length)

    def fit(
        self, train: SequenceSamples, val: SequenceSamples | None = None
    ) -> SequenceTargetTransformedModel:
        """Fit the wrapped model on the normalised samples."""
        train_z, _, _ = self.scaler.transform_sequence_samples(train)
        val_z = None if val is None else self.scaler.transform_sequence_samples(val)[0]
        self.model.fit(train_z, val_z)
        return self

    def predict(self, samples: SequenceSamples) -> np.ndarray:
        """``(n, H)`` raw-price forecasts for raw samples."""
        normalised, level, scale = self.scaler.transform_sequence_samples(samples)
        z = np.asarray(self.model.predict(normalised), dtype=float)
        return level + scale * np.sinh(z)

    def prepare(self) -> None:
        """Prepare the wrapped model for serving (``prepare`` of the wrapper)."""
        self.model.prepare()

    @property
    def training_history_(self) -> Any:
        """The wrapped model's per-epoch history (normalised loss)."""
        return getattr(self.model, "training_history_", None)

    @property
    def feature_importances_(self) -> np.ndarray:
        """The wrapped model's feature importances."""
        return np.asarray(self.model.feature_importances_)
