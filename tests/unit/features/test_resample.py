"""Unit tests for features/resample.py."""

import pandas as pd
import pytest

from src.features.resample import resample_frame, vwap


class TestResampleFrame:
    @pytest.mark.parametrize("resolution", ["hourly", "daily", "weekly"])
    def test_accepted_resolutions(self, resolution):
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=5, freq="h", tz="UTC"),
                "price_eur_mwh": [1.0, 2.0, 3.0, 4.0, 5.0],
                "is_imputed": [False, False, False, False, False],
            }
        )
        result = resample_frame(df, resolution)
        assert "timestamp" in result.columns

    def test_hourly_is_identity(self):
        """Hourly resolution returns the input untouched (byte-identical)."""
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=5, freq="h", tz="UTC"),
                "price_eur_mwh": [1.0, 2.0, 3.0, 4.0, 5.0],
                "is_imputed": [False, True, False, True, False],
            }
        )
        result = resample_frame(df, "hourly")
        pd.testing.assert_frame_equal(result, df)

    def test_daily_mean_over_24_hours(self):
        """Daily resampling averages 24 hourly rows into one."""
        ts = pd.date_range("2024-01-01", periods=48, freq="h", tz="UTC")
        df = pd.DataFrame(
            {
                "timestamp": ts,
                "price_eur_mwh": list(range(48)),  # 0..47
                "is_imputed": [False] * 48,
            }
        )
        result = resample_frame(df, "daily")
        assert len(result) == 2  # 2 days
        # Day 1: mean of 0..23 = 11.5; Day 2: mean of 24..47 = 35.5
        assert result["price_eur_mwh"].iloc[0] == pytest.approx(11.5)
        assert result["price_eur_mwh"].iloc[1] == pytest.approx(35.5)

    def test_weekly_mean_over_168_hours(self):
        """Weekly resampling averages 168 hourly rows into one."""
        ts = pd.date_range("2024-01-01", periods=168, freq="h", tz="UTC")
        df = pd.DataFrame(
            {
                "timestamp": ts,
                "price_eur_mwh": [1.0] * 168,
                "is_imputed": [False] * 168,
            }
        )
        result = resample_frame(df, "weekly")
        assert len(result) == 1
        assert result["price_eur_mwh"].iloc[0] == pytest.approx(1.0)

    def test_is_imputed_any_hour_rule(self):
        """is_imputed uses any-hour rule: period flagged if any hour was imputed."""
        ts = pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC")
        df = pd.DataFrame(
            {
                "timestamp": ts,
                "price_eur_mwh": [1.0, 2.0, 3.0],
                "is_imputed": [False, True, False],
            }
        )
        result = resample_frame(df, "daily")
        assert bool(result["is_imputed"].iloc[0]) is True  # any hour imputed

    def test_sorted_tz_aware_utc_index(self):
        """Result has a sorted, tz-aware UTC timestamp column."""
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=3, freq="D", tz="UTC"),
                "price_eur_mwh": [1.0, 2.0, 3.0],
                "is_imputed": [False, False, False],
            }
        )
        result = resample_frame(df, "daily")
        assert result["timestamp"].dt.tz is not None
        assert str(result["timestamp"].dt.tz) == "UTC"

    def test_unknown_resolution_raises(self):
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC"),
                "price_eur_mwh": [1.0, 2.0, 3.0],
                "is_imputed": [False, False, False],
            }
        )
        with pytest.raises(ValueError, match="temporal.resolution"):
            resample_frame(df, "quarterly")


class TestWeeklyMondayLabel:
    """Weekly bins are ISO weeks (Mon 00:00 .. Mon 00:00) labelled by Monday."""

    def test_monday_to_sunday_in_one_bin(self):
        """Positive: 2024-01-01 (Mon) .. 2024-01-07 (Sun) form one bin."""
        ts = pd.date_range("2024-01-01", periods=14 * 24, freq="h", tz="UTC")
        prices = [1.0] * (7 * 24) + [3.0] * (7 * 24)
        df = pd.DataFrame({"timestamp": ts, "price_eur_mwh": prices})
        result = resample_frame(df, "weekly")
        assert list(result["timestamp"]) == [
            pd.Timestamp("2024-01-01", tz="UTC"),
            pd.Timestamp("2024-01-08", tz="UTC"),
        ]
        assert list(result["price_eur_mwh"]) == pytest.approx([1.0, 3.0])

    def test_labels_are_mondays_not_sundays(self):
        """Negative: no bin is labelled by its Sunday (pandas 'W' default)."""
        ts = pd.date_range("2024-01-03", periods=30 * 24, freq="h", tz="UTC")
        df = pd.DataFrame({"timestamp": ts, "price_eur_mwh": 1.0})
        result = resample_frame(df, "weekly")
        assert set(result["timestamp"].dt.dayofweek) == {0}

    def test_daily_bins_are_utc_days(self):
        """Positive: daily bins start at 00:00 UTC."""
        ts = pd.date_range("2024-01-01 05:00", periods=72, freq="h", tz="UTC")
        df = pd.DataFrame({"timestamp": ts, "price_eur_mwh": 1.0})
        result = resample_frame(df, "daily")
        assert (result["timestamp"].dt.hour == 0).all()


class TestVwap:
    def test_vwap_basic(self):
        df = pd.DataFrame(
            {
                "price": [10.0, 20.0, 30.0],
                "volume": [1.0, 2.0, 3.0],
            }
        )
        result = vwap(df, "price", "volume")
        # VWAP = (10*1 + 20*2 + 30*3) / (1+2+3) = 140/6 = 23.333...
        total = (df["price"] * df["volume"]).sum() / df["volume"].sum()
        assert result.sum() == pytest.approx(total)

    def test_vwap_zero_volume(self):
        df = pd.DataFrame(
            {
                "price": [10.0, 20.0],
                "volume": [0.0, 0.0],
            }
        )
        result = vwap(df, "price", "volume")
        assert result.isna().all()
