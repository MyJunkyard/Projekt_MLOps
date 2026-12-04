"""Unit tests for features/resample.py — the period frame."""

import numpy as np
import pandas as pd
import pytest

from src.features.resample import period_frame

TZ = "Europe/Warsaw"


def _hours(n: int, start: str = "2023-12-31 23:00", **columns) -> pd.DataFrame:
    """Hourly UTC frame starting at a local (winter) midnight."""
    frame = pd.DataFrame(
        {
            "timestamp": pd.date_range(start, periods=n, freq="h", tz="UTC"),
            "price_eur_mwh": np.arange(n, dtype=float),
            "is_imputed": np.zeros(n, dtype=bool),
        }
    )
    for name, values in columns.items():
        frame[name] = values
    return frame


class TestPeriodFrame:
    def test_hourly_rows_are_local_slots(self):
        out = period_frame(_hours(48), "hourly", TZ)
        assert len(out) == 48
        assert out["slot"].tolist() == list(range(24)) * 2
        assert out["delivery_date"].iloc[0] == pd.Timestamp("2024-01-01")
        assert out["price_eur_mwh"].tolist() == list(range(48))

    def test_daily_mean_over_the_local_day(self):
        """Positive: a winter delivery day runs 23:00 UTC to 22:00 UTC."""
        out = period_frame(_hours(48), "daily", TZ)
        assert len(out) == 2
        assert out["price_eur_mwh"].tolist() == [11.5, 35.5]
        assert out["timestamp"].iloc[0] == pd.Timestamp("2023-12-31 23:00", tz="UTC")
        assert (out["slot"] == 0).all()

    def test_dst_days_aggregate_24_slots(self):
        """Positive: the 23-hour spring day still averages 24 normalised slots."""
        frame = _hours(23, start="2024-03-30 23:00")
        out = period_frame(frame, "daily", TZ)
        assert len(out) == 1
        assert bool(out["is_dst_filled"].iloc[0])
        # Slot 2 is the midpoint of slots 1 and 3 (1.0 and 2.0).
        expected = (np.arange(23).sum() + 1.5) / 24
        assert out["price_eur_mwh"].iloc[0] == pytest.approx(expected)

    def test_weekly_monday_to_sunday(self):
        """Positive: 2024-01-01 is a Monday; 14 days are two weeks."""
        out = period_frame(_hours(24 * 14), "weekly", TZ)
        assert out["delivery_date"].tolist() == [
            pd.Timestamp("2024-01-01"),
            pd.Timestamp("2024-01-08"),
        ]
        assert out["price_eur_mwh"].iloc[0] == pytest.approx(np.arange(168).mean())

    def test_partial_week_dropped(self):
        """Negative: a week cut by the data window is not aggregated."""
        out = period_frame(_hours(24 * 10), "weekly", TZ)
        assert len(out) == 1

    def test_is_imputed_any_slot_rule(self):
        frame = _hours(48)
        frame.loc[30, "is_imputed"] = True
        out = period_frame(frame, "daily", TZ)
        assert out["is_imputed"].tolist() == [False, True]

    def test_unknown_resolution_raises(self):
        with pytest.raises(ValueError, match="temporal.resolution"):
            period_frame(_hours(24), "monthly", TZ)


class TestLoadWeightedTarget:
    WEIGHTED = ("price_eur_mwh", "load_mw")

    def test_weighted_mean_on_known_sequence(self):
        """Positive: sum(price * load) / sum(load) per day."""
        load = np.r_[np.ones(12), np.full(12, 3.0), np.ones(24)]
        out = period_frame(
            _hours(48, load_mw=load), "daily", TZ, weighted_target=self.WEIGHTED
        )
        prices = np.arange(24, dtype=float)
        expected = (prices * load[:24]).sum() / load[:24].sum()
        assert out["price_eur_mwh"].iloc[0] == pytest.approx(expected)
        assert out["price_eur_mwh"].iloc[1] == pytest.approx(np.arange(24, 48).mean())

    def test_other_columns_stay_means(self):
        load = np.r_[np.ones(12), np.full(12, 3.0), np.ones(24)]
        out = period_frame(
            _hours(48, load_mw=load), "daily", TZ, weighted_target=self.WEIGHTED
        )
        assert list(out["load_mw"]) == [2.0, 1.0]

    def test_slots_without_load_are_left_out(self):
        load = np.ones(48)
        load[23] = np.nan
        out = period_frame(
            _hours(48, load_mw=load), "daily", TZ, weighted_target=self.WEIGHTED
        )
        assert out["price_eur_mwh"].iloc[0] == pytest.approx(np.arange(23).mean())

    def test_period_without_weight_is_nan(self):
        """Negative: no usable weight in a period gives NaN, never a guess."""
        load = np.r_[np.zeros(24), np.ones(24)]
        out = period_frame(
            _hours(48, load_mw=load), "daily", TZ, weighted_target=self.WEIGHTED
        )
        assert np.isnan(out["price_eur_mwh"].iloc[0])
