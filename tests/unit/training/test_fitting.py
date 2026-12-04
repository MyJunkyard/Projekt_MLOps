"""``training.fitting.fit_model`` — per-family early stopping.

Each model family takes its own early-stopping path; an unknown family with
early stopping configured fails loudly.
"""

import numpy as np
import pytest
from sklearn.linear_model import Ridge

from src.training.fitting import (
    SequenceInputs,
    fit_model,
    model_family,
    normalise_learning_curve,
)
from src.training.loader import FitOptions


def _data(n=120, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    y = X @ np.array([1.0, -2.0, 0.5]) + rng.normal(0, 0.1, n)
    return X[:80], y[:80], X[80:], y[80:]


class TestXgbNativeEarlyStopping:
    """xgboost keeps the native early-stopping path."""

    def test_fitted_state_and_curve(self):
        """Positive: booster attached, best iteration + contract curve."""
        import xgboost as xgb

        X_tr, y_tr, X_va, y_va = _data()
        model = xgb.XGBRegressor(n_estimators=200, learning_rate=0.3)
        result = fit_model(
            model, X_tr, y_tr, X_va, y_va,
            FitOptions(early_stopping_rounds=5, eval_metric="mae"),
            feature_names=["a", "b", "c"],
        )
        assert result.best_iteration is not None
        assert result.best_score is not None
        curve = result.learning_curve["val_0"]
        assert curve[0] == {"iteration": 1, "mae": pytest.approx(curve[0]["mae"])}
        assert set(curve[0]) == {"iteration", "mae"}
        assert model.predict(X_va).shape == (40,)


@pytest.mark.models
class TestLightGBMEarlyStopping:
    def test_callbacks_record_curve(self):
        lgb = pytest.importorskip("lightgbm")
        X_tr, y_tr, X_va, y_va = _data()
        model = lgb.LGBMRegressor(n_estimators=200, verbose=-1)
        result = fit_model(
            model, X_tr, y_tr, X_va, y_va,
            FitOptions(early_stopping_rounds=5, eval_metric="mae"),
        )
        assert result.learning_curve and "mae" in result.learning_curve["val_0"][0]
        assert result.best_iteration >= 1


@pytest.mark.models
class TestCatBoostEarlyStopping:
    def test_eval_set_early_stopping(self):
        cb = pytest.importorskip("catboost")
        X_tr, y_tr, X_va, y_va = _data()
        model = cb.CatBoostRegressor(iterations=200, verbose=False)
        result = fit_model(
            model, X_tr, y_tr, X_va, y_va,
            FitOptions(early_stopping_rounds=5, eval_metric="mae"),
        )
        assert model.get_params()["eval_metric"] == "MAE"
        assert result.learning_curve is not None

    def test_no_training_files_written(self, tmp_path):
        """Positive: a plain CatBoost fit leaves no catboost_info/ behind.

        ``tmp_path`` is the working directory (autouse ``_isolated_cwd``).
        """
        cb = pytest.importorskip("catboost")
        X_tr, y_tr, X_va, y_va = _data()
        model = cb.CatBoostRegressor(iterations=20, verbose=False)
        fit_model(model, X_tr, y_tr, X_va, y_va, FitOptions(early_stopping_rounds=5))
        fit_model(model, X_tr, y_tr, X_va, y_va, FitOptions())
        assert not (tmp_path / "catboost_info").exists()


class TestUnsupportedEarlyStoppingRaises:
    def test_sklearn_model_with_es_raises(self):
        """Negative: no silent xgb.train on a Ridge."""
        X_tr, y_tr, X_va, y_va = _data()
        with pytest.raises(ValueError, match="no supported early-stopping"):
            fit_model(
                Ridge(), X_tr, y_tr, X_va, y_va, FitOptions(early_stopping_rounds=5)
            )

    def test_sklearn_model_without_es_fits(self):
        """Positive: plain fit, no curve."""
        X_tr, y_tr, X_va, y_va = _data()
        result = fit_model(Ridge(), X_tr, y_tr, X_va, y_va, FitOptions())
        assert result.learning_curve is None
        assert result.model.predict(X_va).shape == (40,)


class TestSequenceDispatch:
    class _Seq:
        requires_context = True

        def fit(self, X, y, **kwargs):
            self.kwargs = kwargs
            self.training_history_ = [{"iteration": 1, "loss": 0.1}]

    def test_sequence_model_gets_val_and_context(self, caplog):
        """Positive: timestamps / availability / val passed; ES rounds ignored."""
        import pandas as pd

        X_tr, y_tr, X_va, y_va = _data()
        ts = pd.Series(pd.date_range("2024", periods=80, freq="h", tz="UTC"))
        inputs = SequenceInputs(ts, ts[:40], {"a": "observed"})
        model = self._Seq()
        result = fit_model(
            model, X_tr, y_tr, X_va, y_va,
            FitOptions(early_stopping_rounds=5), sequence_inputs=inputs,
        )
        assert model.kwargs["feature_availability"] == {"a": "observed"}
        assert model.kwargs["X_val"] is X_va
        assert result.training_history == [{"iteration": 1, "loss": 0.1}]
        assert "ignored" in caplog.text

    def test_sequence_model_without_inputs_raises(self):
        """Negative: context is mandatory."""
        X_tr, y_tr, X_va, y_va = _data()
        with pytest.raises(ValueError, match="sequence_inputs"):
            fit_model(self._Seq(), X_tr, y_tr, X_va, y_va, FitOptions())


class TestLearningCurveShape:
    def test_contract_shape(self):
        assert normalise_learning_curve([0.5, 0.4], "rmse") == {
            "val_0": [{"iteration": 1, "rmse": 0.5}, {"iteration": 2, "rmse": 0.4}]
        }

    def test_missing_metric_named_loss(self):
        assert normalise_learning_curve([1.0], None)["val_0"][0] == {
            "iteration": 1, "loss": 1.0
        }

    def test_model_family(self):
        assert model_family(Ridge()) == "sklearn"
