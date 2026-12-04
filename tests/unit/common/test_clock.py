"""Unit tests for ``common/clock.py`` — delivery days, slots, origins, cutoffs."""

import numpy as np
import pandas as pd
import pytest

from src.common.clock import (
    DST_FILLED_COL,
    cutoff_utc,
    day_start_utc,
    delivery_dates,
    delivery_week,
    market_tz,
    origin_utc,
    slot_frame,
    slots,
)

TZ = "Europe/Warsaw"


def _hourly(start: str, end: str) -> pd.DataFrame:
    """Hourly UTC frame [start, end) whose value equals the hour index."""
    ts = pd.date_range(start, end, freq="h", tz="UTC", inclusive="left")
    return pd.DataFrame(
        {
            "timestamp": ts,
            "price": np.arange(len(ts), dtype=float),
            "is_imputed": np.zeros(len(ts), dtype=bool),
        }
    )


class TestMarketTz:
    def test_pl_is_warsaw(self):
        assert market_tz(" pl ") == TZ

    def test_unknown_zone_raises(self):
        with pytest.raises(ValueError, match="unknown bidding zone"):
            market_tz("PSE")


class TestDeliveryKeys:
    def test_winter_offset(self):
        """Positive: 23:00 UTC in winter is 00:00 local of the next day."""
        ts = pd.DatetimeIndex(["2024-01-14 23:00", "2024-01-15 22:00"], tz="UTC")
        assert list(delivery_dates(ts, TZ)) == [pd.Timestamp("2024-01-15")] * 2
        assert list(slots(ts, TZ)) == [0, 23]

    def test_summer_offset(self):
        ts = pd.DatetimeIndex(["2024-07-14 22:00", "2024-07-14 21:00"], tz="UTC")
        assert list(delivery_dates(ts, TZ)) == [
            pd.Timestamp("2024-07-15"),
            pd.Timestamp("2024-07-14"),
        ]
        assert list(slots(ts, TZ)) == [0, 23]

    def test_naive_input_read_as_utc(self):
        ts = pd.DatetimeIndex(["2024-01-14 23:00"])
        assert delivery_dates(ts, TZ)[0] == pd.Timestamp("2024-01-15")

    def test_day_start(self):
        starts = day_start_utc(pd.to_datetime(["2024-01-15", "2024-07-15"]), TZ)
        assert list(starts) == [
            pd.Timestamp("2024-01-14 23:00", tz="UTC"),
            pd.Timestamp("2024-07-14 22:00", tz="UTC"),
        ]

    def test_delivery_week_starts_monday(self):
        weeks = delivery_week(pd.to_datetime(["2024-01-15", "2024-01-21"]))
        assert list(weeks) == [pd.Timestamp("2024-01-15")] * 2


class TestOriginAndCutoff:
    def test_origin_is_noon_local_on_previous_day(self):
        origins = origin_utc(pd.to_datetime(["2024-01-15", "2024-07-15"]), TZ)
        assert list(origins) == [
            pd.Timestamp("2024-01-14 11:00", tz="UTC"),
            pd.Timestamp("2024-07-14 10:00", tz="UTC"),
        ]

    def test_origin_across_dst_switch(self):
        """Positive: D = first summer day, origin still on the winter clock."""
        origin = origin_utc(pd.to_datetime(["2024-04-01"]), TZ)[0]
        assert origin == pd.Timestamp("2024-03-31 10:00", tz="UTC")
        assert origin.tz_convert(TZ).hour == 12

    def test_cutoff_is_ten_local_with_one_hour_delay(self):
        cutoffs = cutoff_utc(pd.to_datetime(["2024-01-15", "2024-07-15"]), TZ, 1)
        assert [c.tz_convert(TZ).hour for c in cutoffs] == [10, 10]
        assert cutoffs[0] == pd.Timestamp("2024-01-14 09:00", tz="UTC")

    def test_zero_delay_cutoff_is_eleven(self):
        cutoff = cutoff_utc(pd.to_datetime(["2024-01-15"]), TZ, 0)[0]
        assert cutoff.tz_convert(TZ).hour == 11

    def test_negative_delay_raises(self):
        with pytest.raises(ValueError, match=">= 0"):
            cutoff_utc(pd.to_datetime(["2024-01-15"]), TZ, -1)


class TestSlotFrame:
    def test_ordinary_days_pass_through(self):
        df = _hourly("2024-01-14 23:00", "2024-01-16 23:00")
        out = slot_frame(df, TZ)
        assert len(out) == 48
        assert out["slot"].tolist() == list(range(24)) * 2
        assert out["timestamp"].equals(df["timestamp"])
        assert not out[DST_FILLED_COL].any()

    def test_spring_day_gets_interpolated_slot_two(self):
        """Positive: 2024-03-31 has 23 hours; slot 2 is the midpoint of 1 and 3."""
        df = _hourly("2024-03-30 23:00", "2024-03-31 22:00")
        assert len(df) == 23
        out = slot_frame(df, TZ)
        assert len(out) == 24
        day = out.set_index("slot")
        assert day.loc[2, "price"] == pytest.approx(
            (day.loc[1, "price"] + day.loc[3, "price"]) / 2
        )
        assert day.loc[2, "timestamp"] == day.loc[1, "timestamp"] + pd.Timedelta(
            minutes=30
        )
        assert bool(day.loc[2, DST_FILLED_COL])
        assert bool(day.loc[2, "is_imputed"])
        assert int(out[DST_FILLED_COL].sum()) == 1

    def test_autumn_day_averages_repeated_hour(self):
        """Positive: 2024-10-27 has 25 hours; the two 02:00 hours are averaged."""
        df = _hourly("2024-10-26 22:00", "2024-10-27 23:00")
        assert len(df) == 25
        out = slot_frame(df, TZ)
        assert len(out) == 24
        day = out.set_index("slot")
        # Local 02:00 CEST = 00:00 UTC (index 2), 02:00 CET = 01:00 UTC (index 3)
        assert day.loc[2, "price"] == pytest.approx(2.5)
        assert day.loc[2, "timestamp"] == pd.Timestamp("2024-10-27 00:00", tz="UTC")
        assert day.loc[3, "price"] == pytest.approx(4.0)
        assert not out[DST_FILLED_COL].any()

    def test_imputed_flag_is_ored_over_merged_hours(self):
        df = _hourly("2024-10-26 22:00", "2024-10-27 23:00")
        df.loc[3, "is_imputed"] = True
        out = slot_frame(df, TZ).set_index("slot")
        assert bool(out.loc[2, "is_imputed"])
        assert not bool(out.loc[3, "is_imputed"])

    def test_non_dst_gap_left_nan(self):
        """Negative: a missing ordinary hour is not invented."""
        df = _hourly("2024-01-14 23:00", "2024-01-15 23:00").drop(index=5)
        out = slot_frame(df, TZ).set_index("slot")
        assert np.isnan(out.loc[5, "price"])
        assert out.loc[5, "timestamp"] == pd.Timestamp("2024-01-15 04:00", tz="UTC")
        assert not bool(out.loc[5, DST_FILLED_COL])

    def test_missing_timestamp_raises(self):
        with pytest.raises(ValueError, match="timestamp"):
            slot_frame(pd.DataFrame({"price": [1.0]}), TZ)

    def test_text_column_raises(self):
        df = _hourly("2024-01-14 23:00", "2024-01-15 23:00")
        df["label"] = "x"
        with pytest.raises(ValueError, match="neither numeric nor bool"):
            slot_frame(df, TZ)
