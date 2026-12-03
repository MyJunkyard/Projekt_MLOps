"""Unit tests for the shared manifest-backed CSV cache (``ingestion/cache.py``)."""

import json

import numpy as np
import pandas as pd
import pytest

from src.ingestion.cache import CsvCache, clip_to_window

START = pd.Timestamp("2024-01-01", tz="UTC")
END = pd.Timestamp("2024-01-03 23:00", tz="UTC")


def _frame(start=START, periods=72):
    return pd.DataFrame(
        {
            "timestamp": pd.date_range(start, periods=periods, freq="h", tz="UTC"),
            "wind_mw": np.arange(periods, dtype=float),
        }
    )


class TestClipToWindow:
    def test_inclusive_bounds(self):
        """Positive: both window ends are kept."""
        df = clip_to_window(_frame(), "2024-01-02", "2024-01-02 05:00")
        assert len(df) == 6
        assert df["timestamp"].iloc[0] == pd.Timestamp("2024-01-02", tz="UTC")
        assert df["timestamp"].iloc[-1] == pd.Timestamp("2024-01-02 05:00", tz="UTC")

    def test_naive_bounds_taken_as_utc(self):
        """Positive: naive bounds compare as UTC, not as an error."""
        tz_aware = clip_to_window(
            _frame(), pd.Timestamp("2024-01-02", tz="UTC"), END
        )
        naive = clip_to_window(_frame(), pd.Timestamp("2024-01-02"), END)
        pd.testing.assert_frame_equal(tz_aware, naive)

    def test_end_hour_kept_in_full(self):
        """Positive: quarter-hours of the end hour stay; the next hour does not."""
        frame = pd.DataFrame(
            {
                "timestamp": pd.date_range(
                    "2024-01-01", periods=12, freq="15min", tz="UTC"
                )
            }
        )
        df = clip_to_window(frame, "2024-01-01", "2024-01-01 01:00")
        assert df["timestamp"].iloc[-1] == pd.Timestamp("2024-01-01 01:45", tz="UTC")
        assert len(df) == 8

    def test_window_outside_data_is_empty(self):
        """Negative: a window past the data returns no rows."""
        assert clip_to_window(_frame(), "2030-01-01", "2030-01-02").empty


class TestCsvCache:
    def test_write_then_read_round_trip(self, tmp_path):
        """Positive: a written key reads back with UTC timestamps."""
        cache = CsvCache(tmp_path / "gen", "generation_sources")
        entry = cache.write("generation", _frame(), "entsoe", ["wind"])
        assert entry["generation_sources"] == ["wind"]
        assert entry["row_count"] == 72
        df = cache.read("generation")
        assert len(df) == 72
        assert str(df["timestamp"].dt.tz) == "UTC"

    def test_read_with_window_clips(self, tmp_path):
        """Positive (F-d): a cache wider than the request is clipped."""
        cache = CsvCache(tmp_path, "variables")
        cache.write("warsaw", _frame(), "open-meteo", ["wind_mw"])
        df = cache.read("warsaw", "2024-01-02", "2024-01-02 23:00")
        assert len(df) == 24

    def test_requested_window_recorded(self, tmp_path):
        """Positive: date_range is the requested window, not the data edges."""
        cache = CsvCache(tmp_path, "variables")
        entry = cache.write(
            "warsaw", _frame(periods=60), "open-meteo", ["wind_mw"], window=(START, END)
        )
        assert entry["date_range"] == [START.isoformat(), END.isoformat()]
        assert cache.covers(entry, START, END, ["wind_mw"])

    def test_required_field_must_match(self, tmp_path):
        """Negative: a different or missing required field is a miss."""
        cache = CsvCache(tmp_path, "generation_sources")
        zoned = cache.write(
            "generation", _frame(), "entsoe", ["wind"], extra={"bidding_zone": "PL"}
        )
        unzoned = cache.write("other", _frame(), "entsoe", ["wind"])
        assert cache.covers(zoned, START, END, ["wind"], require={"bidding_zone": "PL"})
        assert not cache.covers(
            zoned, START, END, ["wind"], require={"bidding_zone": "CZ"}
        )
        assert not cache.covers(
            unzoned, START, END, ["wind"], require={"bidding_zone": "PL"}
        )

    def test_keys_share_one_manifest(self, tmp_path):
        """Positive: per-key writes keep the other keys' entries."""
        cache = CsvCache(tmp_path, "variables")
        cache.write("warsaw", _frame(), "open-meteo", ["wind_mw"])
        cache.write("krakow", _frame(), "synthetic", ["wind_mw"])
        manifest = json.loads(cache.manifest_path.read_text(encoding="utf-8"))
        assert set(manifest) == {"warsaw", "krakow"}
        assert cache.entry("krakow")["source"] == "synthetic"

    def test_extra_fields_recorded(self, tmp_path):
        """Positive: extra manifest fields are stored with the entry."""
        cache = CsvCache(tmp_path, "generation_sources")
        cache.write(
            "generation", _frame(), "entsoe", ["wind"], extra={"non_null_rows": 72}
        )
        assert cache.entry("generation")["non_null_rows"] == 72

    def test_missing_entry_is_none(self, tmp_path):
        """Negative: an uncached key has no entry (and no manifest needed)."""
        assert CsvCache(tmp_path, "variables").entry("warsaw") is None

    @pytest.mark.parametrize(
        ("start", "end", "items", "expected"),
        [
            (START, END, ["wind"], True),
            ("2024-01-02", "2024-01-02 12:00", ["wind"], True),
            ("2023-12-31", END, ["wind"], False),
            (START, "2024-01-04", ["wind"], False),
            (START, END, ["wind", "solar"], False),
        ],
    )
    def test_covers(self, tmp_path, start, end, items, expected):
        """Positive/negative: coverage needs both the window and the items."""
        cache = CsvCache(tmp_path, "generation_sources")
        entry = cache.write("generation", _frame(), "entsoe", ["wind"])
        assert cache.covers(entry, start, end, items) is expected

    @pytest.mark.parametrize(
        "entry", [{}, {"date_range": ["x"]}, {"date_range": ["bad", "bad"]}]
    )
    def test_malformed_entry_is_a_miss(self, tmp_path, entry):
        """Negative: a malformed entry never crashes, it just misses."""
        cache = CsvCache(tmp_path, "variables")
        assert cache.covers(entry, START, END, ["wind_mw"]) is False
