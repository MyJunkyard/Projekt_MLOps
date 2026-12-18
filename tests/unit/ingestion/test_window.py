"""Unit tests for the ingest window and the price/load cache.

Covers ``ingestion/window.py`` (``data.entsoe.start_date`` / ``end_date`` →
one UTC hour range covering whole local delivery days), the ``end_date``
config validator, and ``ingest_prices`` (download-or-cache-hit for prices and load).
"""

from unittest import mock

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from src.config.models import EntsoeConfig
from src.ingestion.entsoe import ingest_prices
from src.ingestion.window import IngestWindow, ingest_window

NOW = pd.Timestamp("2026-12-03 16:42", tz="UTC")
WINDOW = IngestWindow(
    pd.Timestamp("2024-01-01", tz="UTC"),
    pd.Timestamp("2024-01-02 23:00", tz="UTC"),
    pinned=True,
)
KEY = {"ENTSOE_API_KEY": "test-key"}


def _entsoe(**overrides) -> EntsoeConfig:
    return EntsoeConfig.model_validate(
        {"bidding_zone": "PL", "start_date": "2024-01-01", **overrides}
    )


def _prices(start="2024-01-01", periods=48, load=True) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "timestamp": pd.date_range(start, periods=periods, freq="h", tz="UTC"),
            "price_eur_mwh": np.linspace(40.0, 60.0, periods),
        }
    )
    if load:
        frame["load_mw"] = np.linspace(9_000.0, 11_000.0, periods)
    return frame


class TestEndDateConfig:
    def test_defaults_to_none(self):
        assert _entsoe().end_date is None

    def test_same_day_allowed(self):
        """Positive: both dates are inclusive, so one day is a valid window."""
        assert str(_entsoe(end_date="2024-01-01").end_date) == "2024-01-01"

    def test_before_start_rejected(self):
        with pytest.raises(ValidationError, match="before start_date"):
            _entsoe(end_date="2023-12-31")


class TestIngestWindow:
    def test_pinned_end_is_last_hour_of_end_date(self):
        """Positive: local delivery days 2024-01-01..02 (winter, UTC+1)."""
        window = ingest_window(_entsoe(end_date="2024-01-02"), now=NOW)
        assert window.start == pd.Timestamp("2023-12-31 23:00", tz="UTC")
        assert window.end == pd.Timestamp("2024-01-02 22:00", tz="UTC")
        assert window.pinned
        assert window.hours == 48

    def test_summer_window_follows_cest(self):
        window = ingest_window(
            _entsoe(start_date="2024-07-01", end_date="2024-07-01"), now=NOW
        )
        assert window.start == pd.Timestamp("2024-06-30 22:00", tz="UTC")
        assert window.end == pd.Timestamp("2024-07-01 21:00", tz="UTC")

    def test_dst_day_lengths(self):
        """Positive: the spring day has 23 hours, the autumn day 25."""
        spring = ingest_window(
            _entsoe(start_date="2024-03-31", end_date="2024-03-31"), now=NOW
        )
        autumn = ingest_window(
            _entsoe(start_date="2024-10-27", end_date="2024-10-27"), now=NOW
        )
        assert (spring.hours, autumn.hours) == (23, 25)

    def test_no_end_date_ends_at_current_hour(self):
        window = ingest_window(_entsoe(), now=NOW)
        assert window.end == pd.Timestamp("2026-12-03 16:00", tz="UTC")
        assert not window.pinned

    def test_future_end_date_cut_to_current_hour(self):
        window = ingest_window(_entsoe(end_date="2027-01-31"), now=NOW)
        assert window.end == pd.Timestamp("2026-12-03 16:00", tz="UTC")
        assert not window.pinned

    def test_start_in_future_raises(self):
        with pytest.raises(ValueError, match="in the future"):
            ingest_window(_entsoe(start_date="2027-01-01"), now=NOW)


class TestIngestPrices:
    def test_miss_downloads_window_and_caches(self, tmp_path):
        """Positive: the download is asked for exactly the window."""
        with mock.patch(
            "src.ingestion.entsoe.download_entsoe_data", return_value=_prices()
        ) as download:
            df, source = ingest_prices(_entsoe(), tmp_path, WINDOW, include_load=True)
        assert source == "entsoe"
        assert list(df.columns) == ["timestamp", "price_eur_mwh", "load_mw"]
        _, kwargs = download.call_args
        assert (kwargs["start"], kwargs["end"]) == (WINDOW.start, WINDOW.end)
        assert (tmp_path / "entsoe" / "prices" / "prices.csv").exists()

    @mock.patch.dict("os.environ", {}, clear=True)
    def test_hit_needs_no_key_and_no_client(self, tmp_path):
        """Positive: a covering entry is served offline, clipped."""
        with mock.patch(
            "src.ingestion.entsoe.download_entsoe_data", return_value=_prices()
        ):
            ingest_prices(_entsoe(), tmp_path, WINDOW, include_load=True)
        day_one = IngestWindow(WINDOW.start, pd.Timestamp("2024-01-01 23:00", tz="UTC"))
        with mock.patch("src.ingestion.entsoe_client.EntsoeClient") as client:
            df, source = ingest_prices(_entsoe(), tmp_path, day_one, include_load=True)
        client.assert_not_called()
        assert source == "entsoe"
        assert len(df) == 24

    def test_hit_without_load_returns_price_only(self, tmp_path):
        with mock.patch(
            "src.ingestion.entsoe.download_entsoe_data", return_value=_prices()
        ) as download:
            ingest_prices(_entsoe(), tmp_path, WINDOW, include_load=True)
            df, _ = ingest_prices(_entsoe(), tmp_path, WINDOW, include_load=False)
        assert download.call_count == 1
        assert list(df.columns) == ["timestamp", "price_eur_mwh"]

    def test_load_requested_but_not_cached_is_a_miss(self, tmp_path):
        with mock.patch(
            "src.ingestion.entsoe.download_entsoe_data",
            side_effect=[_prices(load=False), _prices()],
        ) as download:
            ingest_prices(_entsoe(), tmp_path, WINDOW, include_load=False)
            df, _ = ingest_prices(_entsoe(), tmp_path, WINDOW, include_load=True)
        assert download.call_count == 2
        assert "load_mw" in df.columns

    def test_other_bidding_zone_is_a_miss(self, tmp_path):
        with mock.patch(
            "src.ingestion.entsoe.download_entsoe_data", return_value=_prices()
        ) as download:
            ingest_prices(_entsoe(), tmp_path, WINDOW, include_load=True)
            ingest_prices(
                _entsoe(bidding_zone="CZ"), tmp_path, WINDOW, include_load=True
            )
        assert download.call_count == 2

    def test_window_beyond_cache_is_a_miss(self, tmp_path):
        later = IngestWindow(WINDOW.start, pd.Timestamp("2024-01-03 23:00", tz="UTC"))
        with mock.patch(
            "src.ingestion.entsoe.download_entsoe_data",
            side_effect=[_prices(), _prices(periods=72)],
        ) as download:
            ingest_prices(_entsoe(), tmp_path, WINDOW, include_load=True)
            ingest_prices(_entsoe(), tmp_path, later, include_load=True)
        assert download.call_count == 2

    def test_edge_gap_still_covers_requested_window(self, tmp_path):
        """Regression: an entry records the requested window, not its rows.

        ENTSO-E may have no value for the window's last hours; recording the
        last row instead would make every later run a miss.
        """
        with mock.patch(
            "src.ingestion.entsoe.download_entsoe_data",
            return_value=_prices(periods=40),
        ) as download:
            ingest_prices(_entsoe(), tmp_path, WINDOW, include_load=True)
            ingest_prices(_entsoe(), tmp_path, WINDOW, include_load=True)
        assert download.call_count == 1

    @mock.patch.dict("os.environ", {}, clear=True)
    def test_no_key_without_synthetic_raises(self, tmp_path):
        with pytest.raises(RuntimeError, match="allow_synthetic"):
            ingest_prices(_entsoe(), tmp_path, WINDOW, include_load=True)

    @mock.patch.dict("os.environ", {}, clear=True)
    def test_synthetic_follows_window_and_is_refused_later(self, tmp_path):
        df, source = ingest_prices(
            _entsoe(allow_synthetic=True), tmp_path, WINDOW, include_load=True
        )
        assert source == "synthetic"
        assert df["timestamp"].min() == WINDOW.start
        assert df["timestamp"].max() == WINDOW.end
        with pytest.raises(RuntimeError, match="SYNTHETIC"):
            ingest_prices(_entsoe(), tmp_path, WINDOW, include_load=True)


class TestDownloadClippedToWindow:
    @mock.patch.dict("os.environ", KEY, clear=False)
    @mock.patch("src.ingestion.entsoe_client.EntsoeClient")
    def test_quarter_hours_of_last_hour_kept_and_nothing_after(self, client_class):
        """Positive: the end hour arrives complete (15-minute MTU), no more."""
        from src.ingestion.entsoe import download_entsoe_data

        idx = pd.date_range("2024-01-01", periods=4 * 30, freq="15min", tz="UTC")
        client_class.return_value.query_day_ahead_prices.return_value = pd.Series(
            np.arange(len(idx), dtype=float), index=idx
        )
        df = download_entsoe_data(
            _entsoe(),
            include_load=False,
            start=pd.Timestamp("2024-01-01", tz="UTC"),
            end=pd.Timestamp("2024-01-01 23:00", tz="UTC"),
        )
        assert df["timestamp"].min() == pd.Timestamp("2024-01-01", tz="UTC")
        assert df["timestamp"].max() == pd.Timestamp("2024-01-01 23:45", tz="UTC")
        assert len(df) == 96


class TestIngestMainWindow:
    @mock.patch.dict("os.environ", KEY, clear=False)
    def test_every_source_ends_at_end_date(self, tmp_path):
        """Positive: prices, generation and weather all follow one window."""
        from src.config.models import PipelineConfig
        from src.ingestion.main import main as ingest_main

        cfg = PipelineConfig.model_validate(
            {
                "data": {
                    "raw_path": str(tmp_path / "raw") + "/",
                    "target_col": "price_eur_mwh",
                    "train_end": "2023-12-30",
                    "val_end": "2023-12-31",
                    "entsoe": {"start_date": "2024-01-01", "end_date": "2024-01-02"},
                },
                "features": {
                    "external": {
                        "load": {"enabled": True},
                        "generation": {"enabled": True, "sources": ["wind"]},
                    },
                    "weather": {"level": {"enabled": True}},
                },
                "model": {"type": "sklearn.dummy.DummyRegressor"},
            }
        )
        # Local delivery days 2024-01-01..02 = 2023-12-31 23:00 .. 2024-01-02
        # 22:00 UTC; the mocked sources return more than that.
        wider = pd.date_range("2023-12-31 23:00", periods=96, freq="h", tz="UTC")
        generation = pd.DataFrame({"timestamp": wider, "wind_mw": 100.0})
        with (
            mock.patch("src.ingestion.main.load_config", return_value=cfg),
            mock.patch(
                "src.ingestion.entsoe.download_entsoe_data",
                return_value=_prices(start="2023-12-31 23:00", periods=96),
            ),
            mock.patch(
                "src.ingestion.entsoe.download_generation_mix",
                return_value=generation,
            ),
            mock.patch(
                "src.ingestion.main.ingest_weather",
                return_value=({}, {"warsaw": "open-meteo"}),
            ) as weather,
        ):
            ingest_main()
        raw = pd.read_csv(tmp_path / "raw" / "entsoe_prices.csv")
        assert len(raw) == 48
        assert pd.Timestamp(raw["timestamp"].iloc[-1]) == pd.Timestamp(
            "2024-01-02 22:00", tz="UTC"
        )
        args = weather.call_args.args
        assert args[2:4] == (
            pd.Timestamp("2023-12-31 23:00", tz="UTC"),
            pd.Timestamp("2024-01-02 22:00", tz="UTC"),
        )
