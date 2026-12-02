"""Unit tests for ``training.baselines`` — rolling-origin naive forecasts."""

import numpy as np
import pandas as pd
import pytest

from src.training.baselines import (
    PersistenceModel,
    SeasonalNaiveModel,
    persistence_forecast,
    score_baseline,
    seasonal_naive_forecast,
)
from src.training.sequence import requires_context

HOUR = pd.Timedelta(hours=1)
DAY = pd.Timedelta(days=1)


def _series(n: int, freq: str = "h", start: str = "2024-01-01") -> pd.Series:
    """Target ``0, 1, 2, …`` indexed by UTC timestamp (value = position)."""
    idx = pd.date_range(start, periods=n, freq=freq, tz="UTC")
    return pd.Series(np.arange(n, dtype=float), index=idx)


class TestPersistence:
    def test_forecasts_previous_period_per_row(self):
        """Positive: each origin gets y(t-1), not one constant."""
        y = _series(48)
        origins = pd.Series(y.index[30:34])
        pred = persistence_forecast(origins, y, HOUR, horizon=1)
        np.testing.assert_allclose(pred[:, 0], [29.0, 30.0, 31.0, 32.0])

    def test_same_value_for_every_step(self):
        """Positive: multi-step persistence repeats y(t-1) over the H steps."""
        y = _series(48)
        origins = pd.Series(y.index[[30, 40]])
        pred = persistence_forecast(origins, y, HOUR, horizon=5)
        np.testing.assert_allclose(pred, [[29.0] * 5, [39.0] * 5])

    def test_gap_uses_last_observed_value(self):
        """Edge: a missing t-1 falls back to the last value before it."""
        y = _series(48).drop(pd.Timestamp("2024-01-02 05:00", tz="UTC"))
        origin = pd.Series([pd.Timestamp("2024-01-02 06:00", tz="UTC")])
        pred = persistence_forecast(origin, y, HOUR, horizon=1)
        assert pred[0, 0] == 28.0  # 04:00 on day 2

    def test_no_history_is_nan(self):
        """Negative: the first origin has nothing before it."""
        y = _series(10)
        pred = persistence_forecast(pd.Series(y.index[:1]), y, HOUR, horizon=1)
        assert np.isnan(pred[0, 0])


class TestSeasonalNaive:
    def test_forecasts_one_season_back_per_row(self):
        """Positive: h=1 is y(t - s) for every origin."""
        y = _series(400)
        origins = pd.Series(y.index[200:203])
        pred = seasonal_naive_forecast(origins, y, HOUR, 1, season_length=168)
        np.testing.assert_allclose(pred[:, 0], [32.0, 33.0, 34.0])

    def test_steps_within_one_season(self):
        """Positive: step h targets t+h-1 and looks back one season."""
        y = _series(400)
        origins = pd.Series(y.index[[200]])
        pred = seasonal_naive_forecast(origins, y, HOUR, 3, season_length=168)
        np.testing.assert_allclose(pred[0], [32.0, 33.0, 34.0])

    def test_horizon_longer_than_season_never_looks_ahead(self):
        """Edge: daily s=7, H=10 — step 8 uses t+7-14, all refs <= t-1."""
        y = _series(60, freq="D")
        origin_pos = 30
        origins = pd.Series(y.index[[origin_pos]])
        pred = seasonal_naive_forecast(origins, y, DAY, 10, season_length=7)
        expected = []
        for h in range(1, 11):
            k = -(-h // 7)
            ref = origin_pos + (h - 1) - 7 * k
            assert ref <= origin_pos - 1
            expected.append(float(ref))
        np.testing.assert_allclose(pred[0], expected)
        assert pred[0, 7] == origin_pos + 7 - 14

    def test_rejects_non_positive_season(self):
        """Negative: a season shorter than one step is meaningless."""
        y = _series(10)
        with pytest.raises(ValueError, match="season_length"):
            seasonal_naive_forecast(pd.Series(y.index[5:]), y, HOUR, 1, 0)


class TestNoLeakage:
    @pytest.mark.parametrize(
        "model", [PersistenceModel(), SeasonalNaiveModel(season_length=24)]
    )
    def test_future_values_do_not_change_forecasts(self, model):
        """Contract: corrupting y at and after each origin changes nothing."""
        y = _series(200)
        origins = pd.Series(y.index[100:120])
        clean = model.predict_origins(origins, y, horizon=6)
        for origin in origins:
            corrupted = y.copy()
            corrupted[corrupted.index >= origin] = 1e9
            row = model.predict_origins(pd.Series([origin]), corrupted, horizon=6)
            np.testing.assert_allclose(row[0], clean[origins.eq(origin).to_numpy()][0])


class TestModels:
    def test_predict_without_history_raises(self):
        """Negative: predict(X) cannot forecast without timestamps/history."""
        with pytest.raises(TypeError, match="predict_origins"):
            PersistenceModel().predict(np.zeros((3, 1)))

    def test_requires_context_and_no_importances(self):
        """Contract: history-driven, no features."""
        for model in (PersistenceModel(), SeasonalNaiveModel()):
            assert requires_context(model)
            assert len(model.feature_importances_) == 0
            assert model.fit(None, None) is model

    def test_step_is_honoured(self):
        """Positive: a daily step looks one day back."""
        y = _series(20, freq="D")
        model = PersistenceModel(step=DAY)
        pred = model.predict_origins(pd.Series(y.index[[10]]), y)
        assert pred[0, 0] == 9.0


class TestScoreBaseline:
    def test_single_step_metric_keys(self):
        """Positive: H=1 gives plain metric keys and exact per-row MAE."""
        y = _series(100)
        origins = pd.Series(y.index[50:60])
        Y_pred, metrics = score_baseline(
            PersistenceModel(), origins, y, y.iloc[50:60].to_numpy(),
            metrics_list=["mae", "rmse"],
        )
        assert set(metrics) == {"mae", "rmse"}
        assert metrics["mae"] == pytest.approx(1.0)  # y_t - y_{t-1} == 1
        assert Y_pred.shape == (10, 1)

    def test_multi_step_metric_keys(self):
        """Positive: H>1 gives the per-step keys of the primary model."""
        y = _series(200)
        origins = pd.Series(y.index[100:110])
        Y_true = np.column_stack([y.iloc[100 + h : 110 + h] for h in range(3)])
        _, metrics = score_baseline(
            SeasonalNaiveModel(season_length=24), origins, y, Y_true,
            metrics_list=["mae"],
        )
        assert set(metrics) == {"mae_h1", "mae_h2", "mae_h3", "mae_h_mean"}
        assert metrics["mae_h_mean"] == pytest.approx(24.0)

    def test_naive_period_forwarded_to_rmae(self):
        """Positive: rmae needs naive_period and gets it."""
        y = _series(100)
        origins = pd.Series(y.index[50:70])
        _, metrics = score_baseline(
            PersistenceModel(), origins, y, y.iloc[50:70].to_numpy(),
            metrics_list=["rmae"], naive_period=2,
        )
        assert metrics["rmae"] == pytest.approx(0.5)

    def test_missing_history_raises(self):
        """Negative: origins without enough history fail loudly."""
        y = _series(30)
        origins = pd.Series(y.index[:5])
        with pytest.raises(ValueError, match="no target history"):
            score_baseline(
                SeasonalNaiveModel(season_length=24), origins, y,
                y.iloc[:5].to_numpy(),
            )

    def test_metrics_list_is_keyword_only(self):
        """Negative: metrics_list must be passed by keyword."""
        y = _series(30)
        with pytest.raises(TypeError):
            score_baseline(  # type: ignore[misc]
                PersistenceModel(), pd.Series(y.index[5:]), y,
                y.iloc[5:].to_numpy(), ["mae"],
            )
