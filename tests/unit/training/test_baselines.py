"""Unit tests for training/baselines.py — naive day-ahead benchmarks."""

import numpy as np
import pandas as pd
import pytest

from src.training.baselines import (
    PersistenceModel,
    SeasonalNaiveModel,
    score_baseline,
    target_lookup,
)

TARGET = "price_eur_mwh"


def _history(days=21, slots=24) -> pd.Series:
    """Period target: value = 100 * day index + slot."""
    dates = pd.date_range("2024-01-01", periods=days, freq="D")
    rows = pd.DataFrame(
        [(d, s) for d in dates for s in range(slots)], columns=["delivery_date", "slot"]
    )
    rows[TARGET] = 100.0 * (rows["delivery_date"] - dates[0]).dt.days + rows["slot"]
    return target_lookup(rows, TARGET)


def _grid(origin="2024-01-15", lead=(0, 1), slots=(3, 3)):
    o = np.datetime64(origin)
    dates = np.array([[o + np.timedelta64(int(j), "D") for j in lead]])
    return dates, np.array(slots), np.array(lead)


class TestPersistence:
    def test_previous_day_same_slot_for_every_lead(self):
        """Positive: every lead forecasts y(D-1, slot) of the origin day D."""
        dates, slots, lead = _grid()
        out = PersistenceModel().predict_grid(dates, slots, lead, _history())
        assert out.tolist() == [[1303.0, 1303.0]]

    def test_load_weighted_daily_target_is_two_days_back(self):
        """No-leakage: the weighted D-1 value needs D-1's unpublished load."""
        dates, _, lead = _grid(slots=(0, 0))
        model = PersistenceModel("daily", publication_lag_hours=1)
        out = model.predict_grid(dates, np.zeros(2, int), lead, _history(slots=1))
        assert out.tolist() == [[1200.0, 1200.0]]

    def test_missing_reference_is_nan(self):
        dates, slots, lead = _grid(origin="2024-01-01")
        out = PersistenceModel().predict_grid(dates, slots, lead, _history())
        assert np.isnan(out).all()


class TestSeasonalNaive:
    def test_same_weekday_one_week_back(self):
        dates, slots, lead = _grid(lead=(0, 6), slots=(5, 5))
        out = SeasonalNaiveModel(7).predict_grid(dates, slots, lead, _history())
        assert out.tolist() == [[705.0, 1305.0]]

    def test_never_looks_past_the_origin(self):
        """Negative: lead 7 cannot use T-7 = O; it goes two weeks back."""
        dates, slots, lead = _grid(origin="2024-01-15", lead=(7,), slots=(0,))
        out = SeasonalNaiveModel(7).predict_grid(dates, slots, lead, _history(25))
        assert out.tolist() == [[700.0]]  # 2024-01-08

    def test_rejects_non_positive_season(self):
        with pytest.raises(ValueError, match="season_length"):
            SeasonalNaiveModel(0)


class TestNoLeakage:
    @pytest.mark.parametrize("model", [PersistenceModel(), SeasonalNaiveModel(7)])
    def test_values_on_or_after_the_origin_day_change_nothing(self, model):
        history = _history()
        dates, slots, lead = _grid(lead=(0, 1, 2), slots=(1, 1, 1))
        before = model.predict_grid(dates, slots, lead, history)
        corrupted = history.copy()
        days = corrupted.index.get_level_values(0)
        corrupted[days >= pd.Timestamp("2024-01-15")] = 1e9
        after = model.predict_grid(dates, slots, lead, corrupted)
        np.testing.assert_array_equal(before, after)


class TestModels:
    def test_predict_without_history_raises(self):
        with pytest.raises(TypeError, match="predict_grid"):
            PersistenceModel().predict(np.zeros((1, 1)))

    def test_requires_context_and_no_importances(self):
        model = SeasonalNaiveModel(7)
        assert model.requires_context
        assert model.feature_importances_.size == 0


class TestScoreBaseline:
    def test_single_step_metric_keys(self):
        dates, slots, lead = _grid(lead=(0,), slots=(3,))
        _, metrics = score_baseline(
            PersistenceModel(), dates, slots, lead, _history(), np.array([1403.0]),
            metrics_list=["mae"],
        )
        assert metrics == {"mae": pytest.approx(100.0)}

    def test_multi_step_metric_keys(self):
        dates, slots, lead = _grid()
        _, metrics = score_baseline(
            PersistenceModel(), dates, slots, lead, _history(),
            np.array([[1403.0, 1503.0]]), metrics_list=["mae"],
        )
        assert set(metrics) == {"mae_h1", "mae_h2", "mae_h_mean"}

    def test_missing_reference_raises(self):
        dates, slots, lead = _grid(origin="2024-01-01")
        with pytest.raises(ValueError, match="no known reference"):
            score_baseline(
                PersistenceModel(), dates, slots, lead, _history(),
                np.zeros((1, 2)),
            )
