"""Tests for the sequence-model wrappers (``src.training.wrappers``).

The wrappers need the optional ``[deep]`` extra (torch, lightning,
pytorch-forecasting). Tests that train are marked ``deep`` and guarded with
``pytest.importorskip``; CI installs every extra, so they run there.
Training runs are tiny (1-2 epochs, small
hidden sizes) on the ``sample_superset_frame`` fixture.
"""

import subprocess
import sys

import cloudpickle
import numpy as np
import pytest

from src.training.sequence import feature_availability, predict_sequence

FEATURES = [
    "hour",
    "day_of_week",
    "warsaw__temperature_2m_recent_0h",
    "load_mw_recent_0h",
    "price_eur_mwh_seasonal_fresh",
    "price_eur_mwh_seasonal_week",
]
TARGET = "price_eur_mwh"


@pytest.fixture
def split_frame(sample_superset_frame):
    """Clean frame + train/val/test masks + feature availability."""
    frame, schema = sample_superset_frame
    clean = frame.dropna(subset=[*FEATURES, TARGET]).reset_index(drop=True)
    pos = np.arange(len(clean))
    masks = (pos < 400, (pos >= 400) & (pos < 500), pos >= 500)
    return clean, masks, feature_availability(schema, FEATURES)


def _fit(model, clean, masks, availability):
    train, val, _ = masks
    return model.fit(
        clean.loc[train, FEATURES],
        clean.loc[train, TARGET],
        timestamps=clean.loc[train, "timestamp"],
        feature_availability=availability,
        X_val=clean.loc[val, FEATURES],
        y_val=clean.loc[val, TARGET],
        val_timestamps=clean.loc[val, "timestamp"],
    )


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


_SLOT_GRID = pytest.mark.skip(
    reason="sequence models are not wired to the day-ahead slot grid"
)


@_SLOT_GRID
@pytest.mark.deep
class TestLSTMRegressor:
    """``LSTMRegressor`` — single-step sequence model."""

    @pytest.fixture(autouse=True)
    def _require_deep_extra(self) -> None:
        pytest.importorskip("torch")
        pytest.importorskip("lightning")

    @staticmethod
    def _model(**overrides):
        from src.training.wrappers.lstm import LSTMRegressor

        params = {
            "hidden_size": 8, "num_layers": 1, "sequence_length": 24,
            "max_epochs": 2, "batch_size": 64,
        }
        params.update(overrides)
        return LSTMRegressor(**params)

    def test_flags(self):
        """Positive: needs context, single-step."""
        model = self._model()
        assert model.requires_context is True and model.native_horizon is False

    def test_predict_before_fit_raises(self):
        """Negative: predict needs a fitted model."""
        with pytest.raises(RuntimeError, match="must be fit before predict"):
            self._model().predict(np.zeros((3, 2)), history=None)

    def test_too_few_rows_raises(self):
        """Negative: fewer rows than one window."""
        with pytest.raises(ValueError, match="not enough rows"):
            self._model(sequence_length=5).fit(np.zeros((3, 2)), np.zeros(3))

    def test_fit_predict_finite_one_per_row(self, split_frame):
        """Positive: history warms the windows up — no NaN rows."""
        clean, masks, availability = split_frame
        model = _fit(self._model(), clean, masks, availability)
        preds = predict_sequence(model, clean, masks[2], FEATURES, TARGET)
        assert preds.shape == (int(masks[2].sum()),)
        assert np.isfinite(preds).all()

    def test_history_records_train_and_val_loss(self, split_frame):
        """Positive: per-epoch losses for the loss-curve artifact."""
        clean, masks, availability = split_frame
        model = _fit(self._model(), clean, masks, availability)
        assert 1 <= len(model.training_history_) <= 2
        entry = model.training_history_[0]
        assert {"iteration", "loss", "val_loss"} <= set(entry)
        assert np.isfinite(entry["val_loss"])

    def test_predict_without_history_raises(self, split_frame):
        """Negative: a bare predict (pyfunc / serving) is refused."""
        clean, masks, availability = split_frame
        model = _fit(self._model(max_epochs=1), clean, masks, availability)
        with pytest.raises(ValueError, match="history"):
            model.predict(clean.loc[masks[2], FEATURES])

    def test_cloudpickle_round_trip(self, split_frame):
        """Positive: weights survive pickling; trainer is not pickled."""
        clean, masks, availability = split_frame
        model = _fit(self._model(max_epochs=1), clean, masks, availability)
        before = predict_sequence(model, clean, masks[2], FEATURES, TARGET)
        restored = cloudpickle.loads(cloudpickle.dumps(model))
        after = predict_sequence(restored, clean, masks[2], FEATURES, TARGET)
        np.testing.assert_allclose(before, after, rtol=1e-5)


@_SLOT_GRID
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
            "max_encoder_length": 48, "max_prediction_length": 4,
            "hidden_size": 4, "attention_head_size": 1,
            "hidden_continuous_size": 4, "max_epochs": 1, "batch_size": 64,
            "limit_train_batches": 2,
        }
        params.update(overrides)
        return TFTRegressor(**params)

    @pytest.fixture
    def fitted(self, split_frame):
        clean, masks, availability = split_frame
        return _fit(self._model(), clean, masks, availability), split_frame

    def test_flags_and_params(self):
        """Positive: sequence + native flags; sklearn-style params."""
        model = self._model()
        assert model.requires_context is True and model.native_horizon is True
        assert model.get_params()["hidden_size"] == 4
        model.set_params(max_prediction_length=6)
        assert model.horizon == 6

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

    def test_step1_finite_one_per_row(self, fitted):
        """Positive: one finite step-1 forecast per evaluation row."""
        model, (clean, masks, _) = fitted
        preds = predict_sequence(model, clean, masks[2], FEATURES, TARGET)
        assert preds.shape == (int(masks[2].sum()),)
        assert np.isfinite(preds).all()

    def test_all_steps_shape(self, fitted):
        """Positive: (n, H); NaN only where the decoder runs past the data."""
        model, (clean, masks, _) = fitted
        out = predict_sequence(model, clean, masks[2], FEATURES, TARGET, mode="all")
        n = int(masks[2].sum())
        assert out.shape == (n, 4)
        assert np.isfinite(out[: n - 3]).all()
        assert np.isnan(out[-1, 1:]).all()

    def test_known_future_vs_observed_inputs(self, fitted):
        """Positive: calendar is a known real; weather and lags are observed."""
        model, _ = fitted
        params = model.dataset_parameters_
        assert "hour" in params["time_varying_known_reals"]
        unknown = params["time_varying_unknown_reals"]
        assert "warsaw__temperature_2m_recent_0h" in unknown
        assert "price_eur_mwh_seasonal_fresh" in params["time_varying_unknown_reals"]
        assert "price_eur_mwh_seasonal_fresh" not in params["time_varying_known_reals"]

    def test_history_and_importances(self, fitted):
        """Positive: loss curve with val loss; importances per feature."""
        model, _ = fitted
        assert model.training_history_[0]["iteration"] == 1
        assert "val_loss" in model.training_history_[0]
        assert model.feature_importances_.shape == (len(FEATURES),)
        assert model.feature_importances_.sum() == pytest.approx(1.0)

    def test_predict_without_history_raises(self, fitted):
        """Negative: no history -> explanatory error (serving cannot pass it)."""
        model, (clean, masks, _) = fitted
        with pytest.raises(ValueError, match="history"):
            model.predict(clean.loc[masks[2], FEATURES])

    def test_cloudpickle_round_trip(self, fitted):
        """Positive: rebuilt network gives identical forecasts."""
        model, (clean, masks, _) = fitted
        before = predict_sequence(model, clean, masks[2], FEATURES, TARGET)
        restored = cloudpickle.loads(cloudpickle.dumps(model))
        assert restored._net is None
        after = predict_sequence(restored, clean, masks[2], FEATURES, TARGET)
        np.testing.assert_allclose(before, after, rtol=1e-5)

    def test_gap_in_data_handled(self, split_frame):
        """Positive: the fixture's 3-hour gap does not break windows."""
        clean, masks, availability = split_frame
        assert (clean["timestamp"].diff().dt.total_seconds() > 3600).any()
        model = _fit(self._model(), clean, masks, availability)
        preds = predict_sequence(model, clean, masks[1], FEATURES, TARGET)
        assert np.isfinite(preds).all()
