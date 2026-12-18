"""Tests for the sequence-model wrappers (``src.training.wrappers``).

The wrappers need the optional ``[deep]`` extra (torch, lightning,
pytorch-forecasting). Tests that train are marked ``deep`` and guarded with
``pytest.importorskip``; CI installs every extra, so they run there.
Training runs are tiny (1-2 epochs, small hidden sizes) on per-origin
samples of the day-ahead ``sample_superset_frame`` fixture.
"""

import subprocess
import sys

import cloudpickle
import numpy as np
import pytest

from src.config.models import PipelineConfig
from src.modeling.bundle import build_horizon_bundle
from src.modeling.sequence import SequenceSamples, build_sequence_samples

FEATURES = [
    "hour",
    "day_of_week",
    "warsaw__temperature_2m_recent_0h",
    "load_mw_recent_0h",
    "price_eur_mwh_seasonal_fresh",
    "price_eur_mwh_seasonal_week",
]
TARGET = "price_eur_mwh"
ENCODER = 48


@pytest.fixture
def samples(sample_superset_frame):
    """Train / val / test samples (H = 24, encoder 48 hours)."""
    frame, schema = sample_superset_frame
    cfg = PipelineConfig.model_validate(
        {
            "data": {
                "target_col": TARGET,
                "train_end": "2024-01-14",
                "val_end": "2024-01-20",
            },
            "temporal": {"strategy": "native", "horizon": 24},
            "model": {"type": "sklearn.dummy.DummyRegressor"},
        }
    )
    bundle = build_horizon_bundle(frame, FEATURES, schema.subset(FEATURES), cfg)
    return tuple(build_sequence_samples(bundle, s, ENCODER, TARGET) for s in (0, 1, 2))


class TestLazyWrapperImport:
    """Importing the package never imports torch."""

    def test_package_import_is_torch_free(self):
        """Positive: ``import src.training.wrappers`` loads no torch module."""
        code = (
            "import sys, src.training.wrappers as w; "
            "print('torch' in sys.modules, 'lightning' in sys.modules)"
        )
        out = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        )
        assert out.stdout.split() == ["False", "False"]

    def test_unknown_attribute_raises(self):
        """Negative: only the two wrappers are exported."""
        import src.training.wrappers as wrappers

        with pytest.raises(AttributeError):
            _ = wrappers.NotAWrapper


@pytest.mark.deep
class TestLSTMRegressor:
    """``LSTMRegressor`` — natively multi-horizon encoder + step head."""

    @pytest.fixture(autouse=True)
    def _require_deep_extra(self) -> None:
        pytest.importorskip("torch")
        pytest.importorskip("lightning")

    @staticmethod
    def _model(**overrides):
        from src.training.wrappers.lstm import LSTMRegressor

        params = {
            "hidden_size": 8,
            "num_layers": 1,
            "sequence_length": ENCODER,
            "max_epochs": 2,
            "batch_size": 64,
        }
        params.update(overrides)
        return LSTMRegressor(**params)

    def test_flags(self):
        """Positive: needs context, natively multi-horizon."""
        model = self._model()
        assert model.requires_context is True and model.native_horizon is True
        assert model.encoder_length == ENCODER

    def test_predict_before_fit_raises(self, samples):
        """Negative: predict needs a fitted model."""
        with pytest.raises(RuntimeError, match="must be fit before predict"):
            self._model().predict(samples[2])

    def test_encoder_length_mismatch_raises(self, samples):
        """Negative: samples built for another encoder length are refused."""
        with pytest.raises(ValueError, match="encoder length"):
            self._model(sequence_length=12).fit(samples[0])

    def test_unknown_loss_raises(self):
        """Negative: only mse and mae are offered."""
        with pytest.raises(ValueError, match="loss must be one of"):
            self._model(loss="huber")

    def test_loss_changes_the_fit(self, samples):
        """Positive: same seed, another loss, other weights."""
        train, val, test = samples
        squared = self._model().fit(train, val).predict(test)
        absolute = self._model(loss="mae").fit(train, val).predict(test)
        assert self._model(loss="mae").get_params()["loss"] == "mae"
        assert not np.allclose(squared, absolute)

    def test_state_without_loss_is_squared_error(self):
        """Positive: a pickled state that names no loss restores as mse."""
        state = self._model(loss="mae").__getstate__()
        del state["loss"]
        restored = self._model()
        restored.__setstate__(state)
        assert restored.get_params()["loss"] == "mse"

    @pytest.mark.parametrize("loss", ["mse", "mae"])
    def test_fit_predict_all_steps(self, samples, loss):
        """Positive: one finite row of H forecasts per origin."""
        train, val, test = samples
        model = self._model(loss=loss).fit(train, val)
        preds = model.predict(test)
        assert preds.shape == (len(test), 24)
        assert np.isfinite(preds).all()
        entry = model.training_history_[0]
        assert {"iteration", "loss", "val_loss"} <= set(entry)

    def test_feature_matrix_refused(self, samples):
        """Negative: a bare feature matrix (serving) has no history."""
        model = self._model(max_epochs=1).fit(samples[0])
        with pytest.raises(TypeError, match="SequenceSamples"):
            model.predict(np.zeros((3, len(FEATURES))))

    def test_cloudpickle_round_trip(self, samples):
        """Positive: weights survive pickling; trainer is not pickled."""
        model = self._model(max_epochs=1).fit(samples[0])
        before = model.predict(samples[2])
        restored = cloudpickle.loads(cloudpickle.dumps(model))
        np.testing.assert_allclose(before, restored.predict(samples[2]), rtol=1e-5)

    def test_prepare_rebuilds_the_network(self, samples):
        """Positive: after unpickling, prepare builds the net in eval mode."""
        model = self._model(max_epochs=1).fit(samples[0])
        before = model.predict(samples[2])
        restored = cloudpickle.loads(cloudpickle.dumps(model))
        assert restored._net is None
        restored.prepare()
        assert restored._net is not None and not restored._net.training
        np.testing.assert_allclose(before, restored.predict(samples[2]), rtol=1e-5)

    def test_prepare_before_fit_raises(self):
        """Negative: nothing to rebuild."""
        with pytest.raises(RuntimeError, match="fit"):
            self._model().prepare()

    def test_constant_feature_keeps_unit_scale(self, samples):
        """Negative: float noise on a constant feature must not be amplified."""
        train = samples[0]
        encoder, decoder = train.encoder.copy(), train.decoder.copy()
        encoder[..., 0] = 5.0 + 1e-15 * np.arange(encoder[..., 0].size).reshape(
            encoder[..., 0].shape
        )
        decoder[..., 0] = 5.0
        model = self._model(max_epochs=1).fit(
            SequenceSamples.from_windows(
                encoder, train.encoder_y, decoder, train.y, train.feature_names
            )
        )
        assert model.x_std_[0] == 1.0


def _gappy(samples):
    """The same samples with missing feature and target values in the rows."""
    from dataclasses import replace

    rng = np.random.default_rng(11)
    rows = samples.rows.copy()
    rows[rng.random(rows.shape) < 0.15] = np.nan
    rows[:, 2] = np.nan  # a feature without any encoder value
    rows_y = samples.rows_y.copy()
    rows_y[rng.random(rows_y.shape) < 0.1] = np.nan
    return replace(samples, rows=rows, rows_y=rows_y)


@pytest.mark.deep
class TestLSTMChunkedScaling:
    """Chunked statistics and tensors equal the previous whole-set versions."""

    @pytest.fixture(autouse=True)
    def _small_chunks(self, monkeypatch):
        pytest.importorskip("torch")
        pytest.importorskip("lightning")
        import src.training.wrappers.lstm as lstm

        monkeypatch.setattr(lstm, "_CHUNK", 3)  # several chunks per split

    @staticmethod
    def _fitted_scaling(train):
        from src.training.wrappers.lstm import LSTMRegressor

        model = LSTMRegressor(sequence_length=ENCODER)
        model.x_mean_, std = model._feature_stats(train)
        model.x_std_ = np.where(std == 0, 1.0, std)
        model.y_mean_ = float(np.nanmean(train.y))
        model.y_std_ = float(np.nanstd(train.y)) or 1.0
        return model, std

    @pytest.mark.parametrize("gaps", [False, True])
    def test_stats_equal_stacked(self, samples, gaps):
        """Positive: nanmean / nanstd of all stacked encoder + decoder rows."""
        import warnings

        train = _gappy(samples[0]) if gaps else samples[0]
        model, std = self._fitted_scaling(train)
        names = len(train.feature_names)
        stacked = np.concatenate(
            [train.encoder.reshape(-1, names), train.decoder.reshape(-1, names)]
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ref_mean = np.nan_to_num(np.nanmean(stacked, axis=0))
            ref_std = np.nan_to_num(np.nanstd(stacked, axis=0))
        np.testing.assert_allclose(model.x_mean_, ref_mean, rtol=1e-12, atol=1e-12)
        # A constant feature has std 0 up to float noise; both versions fall
        # below the wrapper's constant-feature threshold (scale 1).
        np.testing.assert_allclose(std, ref_std, rtol=1e-12, atol=1e-9)

    @pytest.mark.parametrize("gaps", [False, True])
    def test_tensors_equal_whole_set(self, samples, gaps):
        """Positive: the previous whole-set scaling, value for value."""
        train = _gappy(samples[0]) if gaps else samples[0]
        model, _ = self._fitted_scaling(train)
        enc_X = (train.encoder - model.x_mean_) / model.x_std_
        enc_y = (train.encoder_y - model.y_mean_) / model.y_std_
        ref = [
            np.nan_to_num(np.concatenate([enc_X, enc_y[..., None]], axis=-1)),
            np.nan_to_num((train.decoder - model.x_mean_) / model.x_std_),
            (train.y - model.y_mean_) / model.y_std_,
        ]
        tensors = model._tensors(train, with_target=True)
        for tensor, expected in zip(tensors, ref, strict=True):
            np.testing.assert_array_equal(tensor.numpy(), expected.astype(np.float32))
        assert tensors[0].dtype == tensors[1].dtype == tensors[2].dtype


@pytest.mark.deep
class TestTFTRegressor:
    """``TFTRegressor`` — natively multi-horizon Temporal Fusion Transformer."""

    @pytest.fixture(autouse=True)
    def _require_deep_extra(self) -> None:
        pytest.importorskip("torch")
        pytest.importorskip("lightning")
        pytest.importorskip("pytorch_forecasting")

    @staticmethod
    def _model(**overrides):
        from src.training.wrappers.tft import TFTRegressor

        params = {
            "max_encoder_length": ENCODER,
            "hidden_size": 4,
            "attention_head_size": 1,
            "hidden_continuous_size": 4,
            "max_epochs": 1,
            "batch_size": 64,
            "limit_train_batches": 2,
        }
        params.update(overrides)
        return TFTRegressor(**params)

    @pytest.fixture
    def fitted(self, samples):
        return self._model().fit(samples[0], samples[1]), samples

    def test_flags_and_params(self):
        """Positive: sequence + native flags; sklearn-style params."""
        model = self._model()
        assert model.requires_context is True and model.native_horizon is True
        assert model.get_params()["hidden_size"] == 4
        assert model.encoder_length == ENCODER

    @pytest.mark.parametrize(
        "bad", [{"loss": "mse"}, {"target_normalizer": "x"}, {"quantiles": (0.1, 0.9)}]
    )
    def test_invalid_params_rejected(self, bad):
        """Negative: unsupported loss / normalizer / quantiles without 0.5."""
        with pytest.raises(ValueError):
            self._model(**bad)

    def test_unknown_param_rejected(self):
        """Negative: set_params typo."""
        with pytest.raises(ValueError, match="unknown"):
            self._model().set_params(n_epochs=3)

    def test_all_steps_per_origin(self, fitted):
        """Positive: (n, H) finite forecasts, H taken from the samples."""
        model, (_, _, test) = fitted
        assert model.horizon == 24
        out = model.predict(test)
        assert out.shape == (len(test), 24)
        assert np.isfinite(out).all()

    def test_every_feature_is_a_known_input(self, fitted):
        """Positive: decoder inputs are values known at the origin; only the
        price is an unknown (encoder-only) input."""
        model, _ = fitted
        params = model.dataset_parameters_
        assert set(FEATURES) <= set(params["time_varying_known_reals"])
        assert params["time_varying_unknown_reals"] == ["target__"]

    def test_history_and_importances(self, fitted):
        """Positive: loss curve with val loss; importances per feature."""
        model, _ = fitted
        assert model.training_history_[0]["iteration"] == 1
        assert "val_loss" in model.training_history_[0]
        assert model.feature_importances_.shape == (len(FEATURES),)

    def test_feature_matrix_refused(self, fitted):
        """Negative: no history -> explanatory error (serving cannot pass it)."""
        model, _ = fitted
        with pytest.raises(TypeError, match="SequenceSamples"):
            model.predict(np.zeros((3, len(FEATURES))))

    def test_cloudpickle_round_trip(self, fitted):
        """Positive: rebuilt network gives identical forecasts."""
        model, (_, _, test) = fitted
        before = model.predict(test)
        restored = cloudpickle.loads(cloudpickle.dumps(model))
        assert restored._net is None
        np.testing.assert_allclose(before, restored.predict(test), rtol=1e-5)

    def test_prepare_rebuilds_the_network(self, fitted):
        """Positive: prepare builds the net once; Lightning banners are quiet."""
        import logging

        model, (_, _, test) = fitted
        before = model.predict(test)
        restored = cloudpickle.loads(cloudpickle.dumps(model))
        restored.prepare()
        net = restored._net
        assert net is not None
        banner = logging.getLogger("lightning.pytorch.utilities.rank_zero")
        assert banner.getEffectiveLevel() >= logging.WARNING
        np.testing.assert_allclose(before, restored.predict(test), rtol=1e-5)
        assert restored._net is net

    def test_prepare_before_fit_raises(self):
        """Negative: nothing to rebuild."""
        with pytest.raises(RuntimeError, match="fit"):
            self._model().prepare()


@pytest.mark.deep
class TestTFTChunkedFrame:
    """Chunked fill values and long frame equal the previous whole-set versions."""

    @pytest.fixture(autouse=True)
    def _small_chunks(self, monkeypatch):
        pytest.importorskip("torch")
        pytest.importorskip("pytorch_forecasting")
        import src.training.wrappers.tft as tft

        monkeypatch.setattr(tft, "_CHUNK", 3)  # several chunks per split

    @staticmethod
    def _model(train):
        from src.training.wrappers.tft import TFTRegressor

        model = TFTRegressor(max_encoder_length=ENCODER)
        model.feature_names_ = list(train.feature_names)
        model.x_fill_ = model._fill_values(train)
        return model

    @staticmethod
    def _reference_frame(model, samples, prefix, with_target):
        """The previous ``_long_frame`` (whole-set concatenation, float64)."""
        import pandas as pd

        from src.training.wrappers.tft import _GROUP, _TARGET, _TIME_IDX

        n, length = len(samples), samples.encoder_length + samples.horizon
        X = np.concatenate([samples.encoder, samples.decoder], axis=1)
        X = np.where(np.isnan(X), model.x_fill_, X).reshape(n * length, -1)
        dec_y = samples.y if with_target else np.zeros((n, samples.horizon))
        y = np.concatenate([samples.encoder_y, dec_y], axis=1).reshape(-1)
        frame = pd.DataFrame(X, columns=model.feature_names_)
        frame[_TARGET] = np.nan_to_num(y, nan=float(np.nanmean(y)))
        frame[_GROUP] = np.repeat([f"{prefix}{i}" for i in range(n)], length)
        frame[_TIME_IDX] = np.tile(np.arange(length), n)
        return frame

    @pytest.mark.parametrize("gaps", [False, True])
    def test_fill_values_equal_stacked(self, samples, gaps):
        """Positive: nanmean of all stacked encoder + decoder rows (0 if none)."""
        import warnings

        train = _gappy(samples[0]) if gaps else samples[0]
        names = len(train.feature_names)
        stacked = np.concatenate(
            [train.encoder.reshape(-1, names), train.decoder.reshape(-1, names)]
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            expected = np.nan_to_num(np.nanmean(stacked, axis=0))
        np.testing.assert_allclose(
            self._model(train).x_fill_, expected, rtol=1e-12, atol=1e-12
        )

    @pytest.mark.parametrize("gaps", [False, True])
    @pytest.mark.parametrize("with_target", [True, False])
    def test_frame_equals_whole_set(self, samples, gaps, with_target):
        """Positive: float64 frame value for value; float32 frame its rounding."""
        import pandas as pd

        train = _gappy(samples[0]) if gaps else samples[0]
        model = self._model(train)
        reference = self._reference_frame(model, train, "t", with_target)
        frame = model._long_frame(train, "t", with_target=with_target)
        pd.testing.assert_frame_equal(frame, reference)
        small = model._long_frame(
            train, "t", with_target=with_target, dtype=np.float32
        )
        names = model.feature_names_
        assert (small[names].dtypes == np.float32).all()
        np.testing.assert_array_equal(
            small[names].to_numpy(), reference[names].to_numpy().astype(np.float32)
        )
        pd.testing.assert_frame_equal(
            small.drop(columns=names), reference.drop(columns=names)
        )
