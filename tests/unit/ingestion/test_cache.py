"""Unit tests for the shared manifest-backed CSV cache (``ingestion/cache.py``)."""

import json

import numpy as np
import pandas as pd
import pytest

from src.ingestion.cache import CsvCache, RefreshPolicy, clip_to_window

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


H = pd.Timedelta(hours=1)
DAY = pd.Timedelta(days=1)


def _entry(cache, frame=None, *, source="entsoe", items=("wind",), window=None):
    """Write a cache entry (``_frame()`` by default) and return it."""
    frame = _frame() if frame is None else frame
    return cache.write(
        "generation",
        frame,
        source,
        list(items),
        extra={"bidding_zone": "PL"},
        window=window,
    )


class TestRefreshPlan:
    """``CsvCache.refresh_plan``: hit, extend (head/tail ranges) or full."""

    ZONE = {"bidding_zone": "PL"}

    def _plan(self, cache, entry, start, end, items=("wind",), **kwargs):
        kwargs.setdefault("source", "entsoe")
        kwargs.setdefault("require", self.ZONE)
        return cache.refresh_plan(entry, start, end, list(items), **kwargs)

    def test_covered_window_is_a_hit(self, tmp_path):
        """Positive: the cached window holds the request → nothing to download."""
        cache = CsvCache(tmp_path, "generation_sources")
        plan = self._plan(cache, _entry(cache), START + H, END - H)
        assert plan.is_hit and plan.ranges == ()

    def test_tail_extended_with_overlap(self, tmp_path):
        """Positive: the tail starts ``overlap`` before the cached end."""
        cache = CsvCache(tmp_path, "generation_sources")
        later = END + 3 * DAY
        plan = self._plan(
            cache,
            _entry(cache),
            START,
            later,
            refresh=RefreshPolicy(overlap=pd.Timedelta(hours=6)),
        )
        assert plan.kind == "extend"
        assert plan.ranges == ((END - 6 * H, later),)
        assert plan.window == (START, later)

    def test_overlap_clamped_to_the_cached_start(self, tmp_path):
        """Positive: an overlap longer than the cache starts at its first hour."""
        cache = CsvCache(tmp_path, "generation_sources")
        plan = self._plan(cache, _entry(cache), START, END + DAY)
        assert plan.ranges == ((START, END + DAY),)

    def test_zero_overlap_starts_at_the_cached_end(self, tmp_path):
        """Positive: overlap 0 downloads the last cached hour again, no more."""
        cache = CsvCache(tmp_path, "generation_sources")
        plan = self._plan(
            cache,
            _entry(cache),
            START,
            END + DAY,
            refresh=RefreshPolicy.from_days(0),
        )
        assert plan.ranges == ((END, END + DAY),)

    def test_head_extended_without_overlap(self, tmp_path):
        """Positive: an earlier start downloads up to the hour before the cache."""
        cache = CsvCache(tmp_path, "generation_sources")
        earlier = START - 2 * DAY
        plan = self._plan(cache, _entry(cache), earlier, END)
        assert plan.ranges == ((earlier, START - H),)
        assert plan.window == (earlier, END)

    def test_head_and_tail(self, tmp_path):
        """Positive: a request wider on both sides downloads both ranges."""
        cache = CsvCache(tmp_path, "generation_sources")
        plan = self._plan(
            cache,
            _entry(cache),
            START - DAY,
            END + DAY,
            refresh=RefreshPolicy(overlap=2 * H),
        )
        assert plan.ranges == ((START - DAY, START - H), (END - 2 * H, END + DAY))

    def test_narrower_request_keeps_the_wider_window(self, tmp_path):
        """Positive: extending never shrinks what the entry covers."""
        cache = CsvCache(tmp_path, "generation_sources")
        plan = self._plan(cache, _entry(cache), START + DAY, END + DAY)
        assert plan.window == (START, END + DAY)

    @pytest.mark.parametrize(
        ("change", "expected"),
        [
            ({"items": ("wind", "solar")}, "full"),
            ({"require": {"bidding_zone": "CZ"}}, "full"),
            ({"source": "synthetic"}, "full"),
            ({"refresh": RefreshPolicy(full=True)}, "full"),
        ],
    )
    def test_incompatible_entry_is_downloaded_in_full(
        self, tmp_path, change, expected
    ):
        """Negative: other items, zone, source or a forced refresh → full."""
        cache = CsvCache(tmp_path, "generation_sources")
        plan = self._plan(cache, _entry(cache), START, END + DAY, **change)
        assert plan.kind == expected
        assert plan.ranges == ((START, END + DAY),)

    def test_forced_refresh_also_skips_a_hit(self, tmp_path):
        """Negative: a full refresh downloads even a covered window."""
        cache = CsvCache(tmp_path, "generation_sources")
        plan = self._plan(
            cache, _entry(cache), START, END, refresh=RefreshPolicy(full=True)
        )
        assert plan.kind == "full"

    def test_disjoint_window_is_downloaded_in_full(self, tmp_path):
        """Negative: a request with a gap to the cache is not bridged."""
        cache = CsvCache(tmp_path, "generation_sources")
        plan = self._plan(cache, _entry(cache), END + 2 * DAY, END + 3 * DAY)
        assert plan.kind == "full"

    def test_adjacent_window_is_extended(self, tmp_path):
        """Positive: a request starting right after the cache extends it."""
        cache = CsvCache(tmp_path, "generation_sources")
        plan = self._plan(
            cache,
            _entry(cache),
            END + H,
            END + DAY,
            refresh=RefreshPolicy.from_days(0),
        )
        assert plan.kind == "extend"

    @pytest.mark.parametrize(
        "entry", [None, {}, {"date_range": ["bad", "bad"], "generation_sources": []}]
    )
    def test_missing_or_malformed_entry_is_full(self, tmp_path, entry):
        """Negative: no usable entry → full download, never a crash."""
        cache = CsvCache(tmp_path, "generation_sources")
        assert self._plan(cache, entry, START, END).kind == "full"


def _fake_download(version: float = 0.0, switch=None):
    """A deterministic downloader: hourly rows, quarter-hourly from ``switch``.

    The value is the hour count since START plus ``version``, so a refreshed
    range is told apart from the cached one.
    """
    calls = []

    def download(start, end):
        calls.append((start, end))
        stamps = pd.date_range(start, end + pd.Timedelta(minutes=45), freq="15min")
        if switch is None:
            stamps = stamps[stamps.minute == 0]
        else:
            stamps = stamps[(stamps.minute == 0) | (stamps >= switch)]
        hours = (stamps - START) / H
        return pd.DataFrame({"timestamp": stamps, "wind_mw": hours + version})

    download.calls = calls
    return download


class TestAssemble:
    """``CsvCache.assemble``: downloaded ranges merged with the cached rows."""

    def _ingest(self, cache, start, end, download, refresh=None):
        entry = cache.entry("generation")
        plan = cache.refresh_plan(
            entry,
            start,
            end,
            ["wind"],
            source="entsoe",
            refresh=refresh or RefreshPolicy(overlap=6 * H),
        )
        if plan.is_hit:
            return plan
        frame = cache.assemble("generation", plan, download)
        cache.write("generation", frame, "entsoe", ["wind"], window=plan.window)
        return plan

    def test_extended_cache_equals_a_full_download(self, tmp_path):
        """Positive: initial + extended ingest == one download of the union."""
        switch = START + 4 * DAY
        later = END + 5 * DAY
        incremental = CsvCache(tmp_path / "inc", "generation_sources")
        self._ingest(incremental, START, END, _fake_download(switch=switch))
        tail = _fake_download(switch=switch)
        plan = self._ingest(incremental, START, later, tail)
        assert plan.kind == "extend"
        assert tail.calls == [(END - 6 * H, later)]

        full = CsvCache(tmp_path / "full", "generation_sources")
        self._ingest(full, START, later, _fake_download(switch=switch))
        pd.testing.assert_frame_equal(
            incremental.read("generation"), full.read("generation")
        )
        assert incremental.entry("generation")["date_range"] == [
            START.isoformat(),
            later.isoformat(),
        ]

    def test_overlap_replaces_old_rows_and_keeps_the_rest(self, tmp_path):
        """Positive: revised overlap values win; older rows stay untouched."""
        cache = CsvCache(tmp_path, "generation_sources")
        self._ingest(cache, START, END, _fake_download(version=0.0))
        self._ingest(cache, START, END + DAY, _fake_download(version=0.5))
        frame = cache.read("generation").set_index("timestamp")["wind_mw"]
        hours = (frame.index - START) / H
        revised = frame.index >= END - 6 * H
        assert np.allclose(frame[revised], hours[revised] + 0.5)
        assert np.allclose(frame[~revised], hours[~revised])
        assert frame.index.is_unique

    def test_rows_dropped_by_the_source_disappear(self, tmp_path):
        """Negative: a cached row the refreshed range no longer has is removed."""
        cache = CsvCache(tmp_path, "generation_sources")
        self._ingest(cache, START, END, _fake_download())
        missing = END - 2 * H
        base = _fake_download()

        def without_one_hour(start, end):
            frame = base(start, end)
            return frame[frame["timestamp"] != missing]

        self._ingest(cache, START, END + DAY, without_one_hour)
        assert missing not in set(cache.read("generation")["timestamp"])

    def test_head_download_prepends(self, tmp_path):
        """Positive: an earlier start downloads only the missing head."""
        cache = CsvCache(tmp_path, "generation_sources")
        self._ingest(cache, START, END, _fake_download())
        head = _fake_download()
        self._ingest(cache, START - DAY, END, head)
        assert head.calls == [(START - DAY, START - H)]
        assert len(cache.read("generation")) == 72 + 24

    def test_hit_has_nothing_to_assemble(self, tmp_path):
        """Negative: assembling a hit is a programming error."""
        cache = CsvCache(tmp_path, "generation_sources")
        _entry(cache)
        plan = cache.refresh_plan(
            cache.entry("generation"), START, END, ["wind"], source="entsoe"
        )
        with pytest.raises(ValueError, match="hit"):
            cache.assemble("generation", plan, _fake_download())
