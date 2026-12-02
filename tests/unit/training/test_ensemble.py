"""``DirectEnsemble`` — the registrable ``direct`` strategy model."""

import cloudpickle
import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from src.training.ensemble import DirectEnsemble


def _ensemble(h=3):
    X = np.arange(20, dtype=float).reshape(-1, 1)
    models = [LinearRegression().fit(X, X[:, 0] * k) for k in range(1, h + 1)]
    return DirectEnsemble(models, [10, 11, None][:h]), X


class TestDirectEnsemble:
    def test_predict_shape_and_steps(self):
        """Positive: (n, H); column h-1 is model h."""
        ens, X = _ensemble()
        out = ens.predict(X)
        assert out.shape == (20, 3)
        np.testing.assert_allclose(out[:, 2], X[:, 0] * 3, atol=1e-9)
        np.testing.assert_allclose(ens.predict_step(X, 2), out[:, 1])

    def test_predict_step_out_of_range(self):
        """Negative: h outside 1..H."""
        ens, X = _ensemble()
        with pytest.raises(ValueError, match="1..3"):
            ens.predict_step(X, 4)

    def test_feature_importances_mean(self):
        """Positive: mean over members exposing importances."""

        class _Imp:
            def __init__(self, imp):
                self.feature_importances_ = np.array(imp)

        ens = DirectEnsemble([_Imp([1.0, 0.0]), _Imp([0.0, 1.0])])
        np.testing.assert_allclose(ens.feature_importances_, [0.5, 0.5])
        assert DirectEnsemble([LinearRegression()]).feature_importances_.size == 0

    def test_cloudpickle_round_trip(self):
        """Positive: logged via mlflow.sklearn (cloudpickle) and reloadable."""
        ens, X = _ensemble()
        restored = cloudpickle.loads(cloudpickle.dumps(ens))
        np.testing.assert_allclose(restored.predict(X), ens.predict(X))
        assert restored.best_iterations_ == [10, 11, None]

    def test_empty_rejected(self):
        """Negative: an ensemble needs members."""
        with pytest.raises(ValueError):
            DirectEnsemble([])
