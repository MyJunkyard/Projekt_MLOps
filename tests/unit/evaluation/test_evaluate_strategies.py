"""Strategy-aware evaluation.

``evaluate`` scores a direct/shared champion the way it was trained.
These tests pin the run-param lookup and the multi-step scoring path on the
day-ahead ``sample_superset_frame``.
"""

from datetime import date
from unittest import mock

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from src.config.models import PipelineConfig
from src.evaluation.main import _score_multi_step, score_run_predictions
from src.tracking.runs import get_run_split, get_run_temporal
from src.training.ensemble import DirectEnsemble

FEATURES = [
    "hour",
    "warsaw__temperature_2m_recent_0h",
    "price_eur_mwh_seasonal_fresh",
    "price_eur_mwh_seasonal_week",
]


def _cfg():
    return PipelineConfig.model_validate(
        {
            "data": {
                "target_col": "price_eur_mwh",
                "train_end": "2024-01-14",
                "val_end": "2024-01-20",
            },
            "model": {"type": "sklearn.linear_model.LinearRegression"},
            "evaluation": {"metrics": ["mae", "rmse"]},
        }
    )


class TestStrategyFromRunParams:
    """``get_run_temporal`` scores a run the way it was trained."""

    @mock.patch("src.tracking.runs.mlflow.MlflowClient")
    def test_run_params_win(self, client):
        """Positive: the run's strategy/horizon override the config."""
        client.return_value.get_run.return_value.data.params = {
            "temporal.strategy": "direct",
            "temporal.horizon": "48",
        }
        assert get_run_temporal(_cfg(), "run-1") == ("direct", 48)

    @mock.patch("src.tracking.runs.mlflow.MlflowClient")
    def test_unreachable_falls_back_to_config(self, client):
        """Negative: lookup failure -> config values, no exception."""
        client.return_value.get_run.side_effect = ConnectionError("down")
        assert get_run_temporal(_cfg(), "run-1") == ("single_step", 24)

    def test_no_run_uses_config(self):
        """Positive: nothing to look up -> config."""
        assert get_run_temporal(_cfg(), None) == ("single_step", 24)


def _fitted_rows(frame):
    rows = frame.dropna(subset=[*FEATURES, "price_eur_mwh"])
    return rows[FEATURES], rows["price_eur_mwh"]


class TestEvaluateMultiStep:
    """``_score_multi_step`` for each multi-step strategy."""

    @staticmethod
    def _check(out, horizon):
        metrics, preds, df_lead0, y_pred_lead0 = out
        assert {"mae_h1", f"mae_h{horizon}", "mae_h_mean"} <= set(metrics)
        n_origins = preds["origin_timestamp"].nunique()
        assert len(preds) == horizon * n_origins
        # The lead-0 view: the 24 hours of each origin's own delivery day.
        assert len(df_lead0) == len(y_pred_lead0) == 24 * n_origins > 0
        assert (df_lead0["delivery_date"] >= "2024-01-20").all()

    def test_direct(self, sample_superset_frame):
        """Positive: DirectEnsemble predicts each step from its own features."""
        frame, schema = sample_superset_frame
        X, y = _fitted_rows(frame)
        ens = DirectEnsemble([LinearRegression().fit(X, y) for _ in range(48)])
        out = _score_multi_step(
            _cfg(), ens, frame, FEATURES, schema, "direct", 48, 7
        )
        self._check(out, 48)

    def test_shared_stacks_horizon_step(self, sample_superset_frame):
        """Positive: horizon_step is built at score time, in schema order."""
        frame, schema = sample_superset_frame
        X, y = _fitted_rows(frame)
        cols = [*FEATURES, "horizon_step"]
        model = LinearRegression().fit(X.assign(horizon_step=1)[cols], y)
        out = _score_multi_step(
            _cfg(), model, frame, cols, schema, "shared", 24, 7
        )
        self._check(out, 24)
        assert np.isfinite(out[1]["y_pred"]).all()

    def test_native_gets_per_origin_samples(self, sample_superset_frame):
        """Positive: the sequence model receives the test origins' samples."""

        class _FakeNative:
            requires_context = True
            native_horizon = True
            encoder_length = 24

            def predict(self, samples):
                self.samples = samples
                return np.repeat(samples.encoder_y[:, -1:], samples.horizon, axis=1)

        frame, schema = sample_superset_frame
        model = _FakeNative()
        out = _score_multi_step(
            _cfg(), model, frame, FEATURES, schema, "native", 24, 7
        )
        self._check(out, 24)
        assert model.samples.encoder.shape[1] == 24

    def test_unknown_strategy_raises(self, sample_superset_frame):
        """Negative: single_step is not a multi-step strategy."""
        frame, schema = sample_superset_frame
        with pytest.raises(ValueError, match="multi-step"):
            _score_multi_step(
                _cfg(), LinearRegression(), frame, FEATURES, schema,
                "single_step", 24, 7,
            )


class TestSharedRunColumns:
    """``resolve_run_columns`` for a shared run (schema has horizon_step)."""

    @mock.patch("src.tracking.runs.connect")
    @mock.patch("src.tracking.runs.read_feature_schema")
    def test_horizon_step_kept_and_not_required_in_superset(
        self, mock_read, mock_connect, sample_superset_frame
    ):
        """Positive: the run's columns (incl. horizon_step) come back in order.

        The returned schema covers the superset columns only.
        """
        from src.modeling.horizon import with_horizon_step
        from src.tracking.runs import resolve_run_columns

        _, schema = sample_superset_frame
        mock_read.return_value = with_horizon_step(schema.subset(FEATURES))
        cols, subset = resolve_run_columns(_cfg(), schema, run_id="run-1")
        assert cols == [*FEATURES, "horizon_step"]
        assert subset.feature_names() == FEATURES

    @mock.patch("src.tracking.runs.connect")
    @mock.patch("src.tracking.runs.read_feature_schema")
    def test_other_missing_column_still_fails(
        self, mock_read, mock_connect, sample_superset_frame
    ):
        """Negative: only horizon_step is exempt from the superset check."""
        from src.common.schema import ColumnRole, ColumnSpec, FeatureSchema
        from src.tracking.runs import resolve_run_columns

        _, schema = sample_superset_frame
        mock_read.return_value = FeatureSchema(
            columns={
                "gone": ColumnSpec(
                    name="gone", role=ColumnRole.FEATURE, family="target.recent"
                )
            }
        )
        with pytest.raises(ValueError, match="gone"):
            resolve_run_columns(_cfg(), schema, run_id="run-1")


class TestSplitFromRunParams:
    """``get_run_split`` scores a run on the split it was trained with."""

    @mock.patch("src.tracking.runs.mlflow.MlflowClient")
    def test_run_params_win(self, client, sample_df):
        """Positive: the run's resolved rolling split overrides the config."""
        client.return_value.get_run.return_value.data.params = {
            "split_mode": "rolling",
            "train_end_resolved": "2023-12-30",
            "val_end_resolved": "2023-12-31",
            "test_end_resolved": "2024-01-01",
        }
        data = get_run_split(_cfg(), "run-1", sample_df)
        assert data.split.mode == "rolling"
        assert (data.train_end, data.val_end, data.test_end) == (
            date(2023, 12, 30),
            date(2023, 12, 31),
            date(2024, 1, 1),
        )

    @mock.patch("src.tracking.runs.mlflow.artifacts.load_text")
    @mock.patch("src.tracking.runs.mlflow.MlflowClient")
    def test_run_without_params_uses_logged_config(self, client, load, sample_df):
        """Positive: a run logged before the split params -> the fixed split
        of its logged config, not the current config's."""
        client.return_value.get_run.return_value.data.params = {}
        load.return_value = (
            "data:\n  train_end: 2023-12-31\n  val_end: '2024-01-05'\n"
            "  test_end: null\n"
        )
        data = get_run_split(_cfg(), "run-1", sample_df)
        load.assert_called_once_with("runs:/run-1/config/params.yaml")
        assert data.split.mode == "fixed"
        assert (data.train_end, data.val_end, data.test_end) == (
            date(2023, 12, 31),
            date(2024, 1, 5),
            None,
        )

    @pytest.mark.parametrize(
        "logged",
        [
            ConnectionError("down"),
            "data:\n  split:\n    mode: rolling\n",
            "data:\n  train_end: 2023-12-31\n",
            "data:\n  train_end: not-a-date\n  val_end: 2024-01-05\n",
        ],
    )
    @mock.patch("src.tracking.runs.mlflow.artifacts.load_text")
    @mock.patch("src.tracking.runs.mlflow.MlflowClient")
    def test_no_usable_logged_config_uses_config(
        self, client, load, logged, sample_df
    ):
        """Negative: no logged file, a rolling or incomplete or unreadable
        split -> the current config's split."""
        client.return_value.get_run.return_value.data.params = {}
        if isinstance(logged, Exception):
            load.side_effect = logged
        else:
            load.return_value = logged
        data = get_run_split(_cfg(), "run-1", sample_df)
        assert (data.train_end, data.val_end) == (date(2024, 1, 14), date(2024, 1, 20))

    def test_no_run_resolves_rolling_config(self, sample_df):
        """Positive: no run -> the config's rolling split, from the frame."""
        raw = _cfg().model_dump()
        raw["data"].update(
            train_end=None,
            val_end=None,
            split={"mode": "rolling", "val_days": 1, "test_days": 1},
        )
        data = get_run_split(PipelineConfig.model_validate(raw), None, sample_df)
        assert data.test_end == date(2024, 1, 2)
        assert data.train_end == date(2023, 12, 31)


class TestScoreRunPredictions:
    """``score_run_predictions``: a run's test predictions under cfg's split."""

    @staticmethod
    def _patch(monkeypatch, cols, strategy, model):
        import src.evaluation.main as evaluation_main

        monkeypatch.setattr(
            evaluation_main, "resolve_run_columns", lambda *a, **k: (cols, None)
        )
        monkeypatch.setattr(
            evaluation_main, "get_run_temporal", lambda *a: (strategy, 24)
        )
        monkeypatch.setattr(
            evaluation_main, "load_model_from_registry", lambda *a, **k: model
        )

    def test_single_step(self, monkeypatch, sample_superset_frame):
        """Positive: test rows only, with period keys and finite forecasts."""
        frame, schema = sample_superset_frame
        X, y = _fitted_rows(frame)
        self._patch(monkeypatch, FEATURES, "single_step", LinearRegression().fit(X, y))

        out = score_run_predictions(_cfg(), frame, schema, "run-1")

        assert {"timestamp", "y_true", "y_pred", "delivery_date", "slot"} <= set(
            out.columns
        )
        assert len(out) > 0
        assert (out["delivery_date"] >= "2024-01-20").all()
        assert np.isfinite(out["y_pred"]).all()

    def test_split_comes_from_cfg(self, monkeypatch, sample_superset_frame):
        """Positive: another window in cfg.data -> other test rows."""
        frame, schema = sample_superset_frame
        X, y = _fitted_rows(frame)
        self._patch(monkeypatch, FEATURES, "single_step", LinearRegression().fit(X, y))
        cfg = _cfg()
        cfg.data.train_end, cfg.data.val_end = date(2024, 1, 10), date(2024, 1, 15)
        cfg.data.test_end = date(2024, 1, 18)

        out = score_run_predictions(cfg, frame, schema, "run-1")

        days = set(pd.to_datetime(out["delivery_date"]).dt.day)
        assert days == {15, 16, 17}

    def test_shared_returns_long_format(self, monkeypatch, sample_superset_frame):
        """Positive: a multi-step run yields the long-format trajectories."""
        frame, schema = sample_superset_frame
        X, y = _fitted_rows(frame)
        cols = [*FEATURES, "horizon_step"]
        model = LinearRegression().fit(X.assign(horizon_step=1)[cols], y)
        self._patch(monkeypatch, cols, "shared", model)

        out = score_run_predictions(_cfg(), frame, schema, "run-1")

        assert {"origin_timestamp", "horizon_step"} <= set(out.columns)
        assert len(out) == 24 * out["origin_timestamp"].nunique() > 0
