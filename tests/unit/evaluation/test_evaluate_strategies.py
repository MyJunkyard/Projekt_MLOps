"""Strategy-aware evaluation.

``evaluate`` scores a direct/shared/native champion the way it was trained.
These tests pin the run-param lookup and the
multi-step scoring path on the realistic ``sample_superset_frame``.
"""

from unittest import mock

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from src.common.selection import drop_selected_nan_rows
from src.config.models import PipelineConfig
from src.evaluation.main import _score_multi_step
from src.evaluation.reporting import get_run_temporal
from src.training.ensemble import DirectEnsemble

FEATURES = ["hour", "warsaw__temperature_2m", "lag_1h", "lag_24h"]


def _cfg():
    return PipelineConfig.model_validate(
        {
            "data": {
                "target_col": "price_eur_mwh",
                "train_end": "2024-01-10",
                "val_end": "2024-01-17",
            },
            "model": {"type": "sklearn.linear_model.LinearRegression"},
            "evaluation": {"metrics": ["mae", "rmse"]},
        }
    )


class TestStrategyFromRunParams:
    """``get_run_temporal`` scores a run the way it was trained."""

    @mock.patch("src.evaluation.reporting.mlflow.MlflowClient")
    def test_run_params_win(self, client):
        """Positive: the run's strategy/horizon override the config."""
        client.return_value.get_run.return_value.data.params = {
            "temporal.strategy": "direct",
            "temporal.horizon": "6",
        }
        assert get_run_temporal(_cfg(), "run-1") == ("direct", 6)

    @mock.patch("src.evaluation.reporting.mlflow.MlflowClient")
    def test_unreachable_falls_back_to_config(self, client):
        """Negative: lookup failure -> config values, no exception."""
        client.return_value.get_run.side_effect = ConnectionError("down")
        assert get_run_temporal(_cfg(), "run-1") == ("single_step", 24)

    def test_no_run_uses_config(self):
        """Positive: nothing to look up -> config."""
        assert get_run_temporal(_cfg(), None) == ("single_step", 24)


class _FakeNative:
    requires_context = True
    native_horizon = True
    max_prediction_length = 3

    def predict(self, X, *, timestamps=None, history=None, y=None, mode="step1"):
        assert history is not None and len(history) > 0  # context supplied
        base = np.asarray(X["lag_1h"], dtype=float)
        return np.repeat(base[:, None], 3, axis=1) if mode == "all" else base


class TestEvaluateMultiStep:
    """``_score_multi_step`` for each multi-step strategy."""

    @staticmethod
    def _inputs(sample_superset_frame):
        frame, schema = sample_superset_frame
        clean = drop_selected_nan_rows(frame, FEATURES, "price_eur_mwh")
        return frame, clean, schema

    def _check(self, out, horizon=3):
        metrics, preds, df_step1, y_pred1, y_train = out
        assert {"mae_h1", f"mae_h{horizon}", "mae_h_mean"} <= set(metrics)
        assert len(preds) == horizon * len(df_step1)
        assert len(y_pred1) == len(df_step1) > 0
        assert np.isfinite(y_train).all()

    def test_direct(self, sample_superset_frame):
        """Positive: DirectEnsemble predicts (n, H) on the valid origins."""
        frame, clean, schema = self._inputs(sample_superset_frame)
        X = clean[FEATURES]
        y = clean["price_eur_mwh"]
        ens = DirectEnsemble([LinearRegression().fit(X, y) for _ in range(3)])
        out = _score_multi_step(
            _cfg(), ens, frame, clean, FEATURES, schema, "direct", 3, 24
        )
        self._check(out)

    def test_shared_stacks_horizon_step(self, sample_superset_frame):
        """Positive: horizon_step is built at score time, in schema order."""
        frame, clean, schema = self._inputs(sample_superset_frame)
        cols = [*FEATURES, "horizon_step"]
        X = clean[FEATURES].assign(horizon_step=1)[cols]
        model = LinearRegression().fit(X, clean["price_eur_mwh"])
        out = _score_multi_step(
            _cfg(), model, frame, clean, cols, schema, "shared", 3, 24
        )
        self._check(out)

    def test_native_gets_history(self, sample_superset_frame):
        """Positive: the sequence model receives the pre-test history."""
        frame, clean, schema = self._inputs(sample_superset_frame)
        out = _score_multi_step(
            _cfg(), _FakeNative(), frame, clean, FEATURES, schema, "native", 3, 24
        )
        self._check(out)

    def test_unknown_strategy_raises(self, sample_superset_frame):
        """Negative: single_step is not a multi-step strategy."""
        frame, clean, schema = self._inputs(sample_superset_frame)
        with pytest.raises(ValueError, match="multi-step"):
            _score_multi_step(
                _cfg(), LinearRegression(), frame, clean, FEATURES, schema,
                "single_step", 3, 24,
            )


class TestSharedRunColumns:
    """``resolve_evaluate_columns`` for a shared run (schema has horizon_step)."""

    @mock.patch("src.evaluation.reporting.read_feature_schema")
    def test_horizon_step_kept_and_not_required_in_superset(
        self, mock_read, sample_superset_frame
    ):
        """Positive: the run's columns (incl. horizon_step) come back in order.

        The returned schema covers the superset columns only.
        """
        from src.evaluation.reporting import resolve_evaluate_columns
        from src.training.horizon import with_horizon_step

        _, schema = sample_superset_frame
        mock_read.return_value = with_horizon_step(schema.subset(FEATURES))
        cols, subset = resolve_evaluate_columns(_cfg(), schema, run_id="run-1")
        assert cols == [*FEATURES, "horizon_step"]
        assert subset.feature_names() == FEATURES

    @mock.patch("src.evaluation.reporting.read_feature_schema")
    def test_other_missing_column_still_fails(self, mock_read, sample_superset_frame):
        """Negative: only horizon_step is exempt from the superset check."""
        from src.common.schema import ColumnRole, ColumnSpec, FeatureSchema
        from src.evaluation.reporting import resolve_evaluate_columns

        _, schema = sample_superset_frame
        mock_read.return_value = FeatureSchema(
            columns={
                "gone": ColumnSpec(
                    name="gone", role=ColumnRole.FEATURE, family="target.recent"
                )
            }
        )
        with pytest.raises(ValueError, match="gone"):
            resolve_evaluate_columns(_cfg(), schema, run_id="run-1")
