"""``CatBoostCategoricalRegressor`` — CatBoost with categoricals given by name.

Needs the ``[models]`` extra (``pytest.importorskip``); CI installs every
extra, so these run there.
"""

import pickle

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("catboost")

from src.training.fitting import fit_model, model_family  # noqa: E402
from src.training.loader import FitOptions  # noqa: E402
from src.training.wrappers import CatBoostCategoricalRegressor  # noqa: E402

pytestmark = pytest.mark.models

NAMES = ["hour", "day_of_week", "temperature"]


def _data(n=240, seed=0):
    """Float matrix like the loader's: hour/day_of_week stored as floats."""
    rng = np.random.default_rng(seed)
    hour = np.arange(n) % 24
    day = (np.arange(n) // 24) % 7
    temp = rng.normal(10.0, 5.0, n)
    X = np.column_stack([hour, day, temp]).astype(float)
    y = 50.0 + 10.0 * (hour >= 17) - 5.0 * (day >= 5) + 0.3 * temp
    return X, y


def _model(**params):
    return CatBoostCategoricalRegressor(
        cat_features=["hour", "day_of_week"],
        iterations=50,
        verbose=False,
        random_seed=0,
        **params,
    )


class TestFitPredict:
    def test_named_columns_become_native_categoricals(self):
        X, y = _data()
        model = _model().fit(X, y, feature_names=NAMES)
        assert model.cat_feature_indices_ == [0, 1]
        assert list(model.model_.get_cat_feature_indices()) == [0, 1]

    def test_plain_array_and_named_frame_predict_the_same(self):
        """Positive: serving's named frame (any column order) = loader's array."""
        X, y = _data()
        model = _model().fit(X, y, feature_names=NAMES)
        frame = pd.DataFrame(X, columns=NAMES)[["temperature", "hour", "day_of_week"]]
        np.testing.assert_array_equal(model.predict(X), model.predict(frame))

    def test_pickle_round_trip(self):
        """Positive: MLflow pickles the model; the reload predicts identically."""
        X, y = _data()
        model = _model().fit(X, y, feature_names=NAMES)
        restored = pickle.loads(pickle.dumps(model))
        np.testing.assert_array_equal(model.predict(X), restored.predict(X))
        assert restored.cat_feature_indices_ == [0, 1]

    def test_no_training_files_written(self, tmp_path):
        """Positive: no catboost_info/ litter in the working directory.

        ``tmp_path`` is the working directory (autouse ``_isolated_cwd``).
        """
        X, y = _data()
        _model().fit(X, y, feature_names=NAMES)
        assert not (tmp_path / "catboost_info").exists()

    def test_feature_importances_in_fit_order(self):
        X, y = _data()
        model = _model().fit(X, y, feature_names=NAMES)
        assert model.feature_importances_.shape == (3,)


class TestRejections:
    def test_unknown_categorical_name_raises(self):
        X, y = _data()
        model = CatBoostCategoricalRegressor(cat_features=["month"], iterations=5)
        with pytest.raises(ValueError, match="month"):
            model.fit(X, y, feature_names=NAMES)

    def test_array_without_names_raises(self):
        X, y = _data()
        with pytest.raises(ValueError, match="feature_names"):
            _model().fit(X, y)

    def test_nan_in_categorical_raises(self):
        X, y = _data()
        X[3, 0] = np.nan
        with pytest.raises(ValueError, match="NaN"):
            _model().fit(X, y, feature_names=NAMES)

    def test_fractional_categorical_raises(self):
        """Negative: a non-whole value is never silently truncated."""
        X, y = _data()
        X[3, 1] = 2.5
        with pytest.raises(ValueError, match="non-whole"):
            _model().fit(X, y, feature_names=NAMES)

    def test_wrong_width_at_predict_raises(self):
        X, y = _data()
        model = _model().fit(X, y, feature_names=NAMES)
        with pytest.raises(ValueError, match="3 feature columns"):
            model.predict(X[:, :2])


class TestFitDispatch:
    def test_family_is_catboost(self):
        assert model_family(_model()) == "catboost"

    def test_early_stopping_path_with_names(self):
        """Positive: fit_model passes names and uses CatBoost early stopping."""
        X, y = _data()
        model = _model()
        result = fit_model(
            model,
            X[:180],
            y[:180],
            X[180:],
            y[180:],
            FitOptions(early_stopping_rounds=5, eval_metric="mae"),
            feature_names=NAMES,
        )
        assert model.get_params()["eval_metric"] == "MAE"
        assert result.learning_curve is not None
        assert result.best_iteration is not None
        assert model.predict(X[180:]).shape == (60,)

    def test_plain_fit_path_with_names(self):
        X, y = _data()
        model = _model()
        fit_model(model, X, y, X, y, FitOptions(), feature_names=NAMES)
        assert model.feature_names_in_ == NAMES

    def test_missing_names_in_fit_model_raises(self):
        X, y = _data()
        with pytest.raises(ValueError, match="needs feature_names"):
            fit_model(_model(), X, y, X, y, FitOptions())
