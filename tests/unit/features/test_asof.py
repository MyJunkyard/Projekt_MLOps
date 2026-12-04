"""Unit tests for ``features/asof.py`` — values known at the forecast origin."""

import numpy as np
import pandas as pd
import pytest

from src.config.models import SeasonalConfig
from src.features.asof import (
    derivative_features,
    hourly_series,
    period_lookup,
    recent_features,
    rolling_features,
    sample_at,
    seasonal_features,
)


def _series(n: int = 48, start: str = "2024-01-01") -> pd.Series:
    """Hourly UTC series whose value is the hour index."""
    index = pd.date_range(start, periods=n, freq="h", tz="UTC")
    return pd.Series(np.arange(n, dtype=float), index=index)


def _rows(days: int, slots: int = 24, start: str = "2024-01-01") -> pd.DataFrame:
    """Period frame: value = 100 * day index + slot."""
    dates = pd.date_range(start, periods=days, freq="D")
    rows = pd.DataFrame(
        [(d, s) for d in dates for s in range(slots)],
        columns=["delivery_date", "slot"],
    )
    day_index = (rows["delivery_date"] - dates[0]).dt.days
    rows["x"] = (100 * day_index + rows["slot"]).astype(float)
    return rows


class TestHourlySeries:
    def test_gaps_become_nan_on_a_full_grid(self):
        """Negative: a missing hour is NaN, never the next hour's value."""
        frame = pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=5, freq="h", tz="UTC"),
                "v": [0.0, 1.0, 2.0, 3.0, 4.0],
            }
        ).drop(index=2)
        series = hourly_series(frame, "v")
        assert len(series) == 5
        assert np.isnan(series.iloc[2])
        assert series.iloc[3] == 3.0

    def test_sample_at_absent_time_is_nan(self):
        series = _series(3)
        times = pd.DatetimeIndex(["2024-01-01 01:00", "2025-01-01"], tz="UTC")
        values = sample_at(series, times)
        assert values[0] == 1.0 and np.isnan(values[1])


class TestRecentFeatures:
    def test_value_k_hours_before_anchor(self):
        series = _series()
        anchors = pd.DatetimeIndex(["2024-01-01 10:00"], tz="UTC")
        out = recent_features("x", series, anchors, [0, 3])
        assert out["x_recent_0h"][0][0] == 10.0
        assert out["x_recent_3h"][0][0] == 7.0
        assert out["x_recent_0h"][1] == "origin"


class TestRollingFeatures:
    def test_window_ends_at_the_anchor_inclusive(self):
        series = _series()
        anchors = pd.DatetimeIndex(["2024-01-01 10:00"], tz="UTC")
        out = rolling_features("x", series, anchors, [4], stats=("mean", "std"))
        assert out["x_rolling_mean_4h"][0][0] == pytest.approx(8.5)  # 7..10
        expected_std = np.std([7, 8, 9, 10], ddof=1)
        assert out["x_rolling_std_4h"][0][0] == pytest.approx(expected_std)

    def test_incomplete_window_is_nan(self):
        """Negative: a window reaching before the data is not shortened."""
        series = _series()
        anchors = pd.DatetimeIndex(["2024-01-01 02:00"], tz="UTC")
        out = rolling_features("x", series, anchors, [24])
        assert np.isnan(out["x_rolling_mean_24h"][0][0])

    def test_later_values_never_enter(self):
        """Negative: changing values after the anchor changes nothing."""
        series = _series()
        anchors = pd.DatetimeIndex(["2024-01-01 10:00"], tz="UTC")
        changed = series.copy()
        changed[changed.index > anchors[0]] = 1e6
        a = rolling_features("x", series, anchors, [4])["x_rolling_mean_4h"][0]
        b = rolling_features("x", changed, anchors, [4])["x_rolling_mean_4h"][0]
        assert a[0] == b[0]


class TestDerivativeFeatures:
    def test_slope_at_anchor(self):
        series = _series()
        anchors = pd.DatetimeIndex(["2024-01-01 10:00"], tz="UTC")
        out = derivative_features("x", series, anchors, [1], [3])
        assert out["x_diff_1_w3"][0][0] == pytest.approx(1.0)
        assert out["x_diff_1_w3"][1] == "origin"


class TestPeriodLookup:
    def test_same_slot_k_days_earlier(self):
        rows = _rows(days=3)
        values = period_lookup(rows, "x", 1, "hourly")
        day2 = rows["delivery_date"] == rows["delivery_date"].iloc[-1]
        assert values[day2.to_numpy()].tolist() == [100.0 + s for s in range(24)]
        assert np.isnan(values[:24]).all()

    def test_per_row_lags(self):
        rows = _rows(days=3)
        lags = np.where(rows["slot"] <= 10, 1, 2)
        values = period_lookup(rows, "x", lags, "hourly")
        last = rows.index[-24:]
        assert values[last[0]] == 100.0  # slot 0 from day 1
        assert values[last[-1]] == 23.0  # slot 23 from day 0

    def test_weekly_steps_are_weeks(self):
        rows = _rows(days=3, slots=1, start="2024-01-01")
        rows["delivery_date"] = pd.date_range("2024-01-01", periods=3, freq="7D")
        values = period_lookup(rows, "x", 1, "weekly")
        assert np.isnan(values[0]) and values[1] == 0.0 and values[2] == 100.0


class TestSeasonalFeatures:
    def test_price_fresh_is_previous_day_same_slot(self):
        rows = _rows(days=8)
        out = seasonal_features("x", rows, "x", SeasonalConfig(), "hourly", None)
        last = rows.index[-24:]
        assert out["x_seasonal_fresh"][0][last].tolist() == [
            600.0 + s for s in range(24)
        ]
        assert out["x_seasonal_fresh"][1] == "origin"
        assert out["x_seasonal_week"][0][last].tolist() == [float(s) for s in range(24)]
        assert out["x_seasonal_week"][1] == "weekly"

    def test_actual_fresh_depends_on_the_cutoff_slot(self):
        """Positive: with a 1h delay, slots 0..10 of D-1 are known, 11.. are not."""
        rows = _rows(days=3)
        settings = SeasonalConfig(weekly=False)
        out = seasonal_features("x", rows, "x", settings, "hourly", 1)
        fresh = out["x_seasonal_fresh"][0][rows.index[-24:]]
        assert fresh[10] == 110.0  # D-1, slot 10
        assert fresh[11] == 11.0  # D-2, slot 11

    def test_daily_actual_fresh_is_two_days_back(self):
        rows = _rows(days=4, slots=1)
        settings = SeasonalConfig(weekly=False)
        out = seasonal_features("x", rows, "x", settings, "daily", 1)
        assert out["x_seasonal_fresh"][0][-1] == 100.0
        price = seasonal_features("x", rows, "x", settings, "daily", None)
        assert price["x_seasonal_fresh"][0][-1] == 200.0

    def test_weekly_resolution_has_no_week_feature(self):
        rows = _rows(days=3, slots=1)
        out = seasonal_features("x", rows, "x", SeasonalConfig(), "weekly", None)
        assert "x_seasonal_week" not in out
        assert "x_seasonal_fresh" in out

    def test_extra_periods(self):
        rows = _rows(days=4, slots=1)
        settings = SeasonalConfig(fresh=False, weekly=False, extra_periods=[2, 3])
        out = seasonal_features("x", rows, "x", settings, "daily", None)
        assert set(out) == {"x_seasonal_lag_2d", "x_seasonal_lag_3d"}
        assert out["x_seasonal_lag_3d"][0][-1] == 0.0
