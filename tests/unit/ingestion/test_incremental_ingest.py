"""Incremental ingest per source: a moving window downloads only the tail.

Every ingest function is run twice on one raw directory: once for a window,
then for the same window three days longer. The downloaders are mocked with
deterministic frames; the second run must request only the tail (with the
refresh overlap) and return the full window.
"""

from unittest import mock

import numpy as np
import pandas as pd
import pytest

from src.config.models import (
    EntsoeConfig,
    ExternalCrossBorderConfig,
    ExternalGenerationConfig,
    PipelineConfig,
    WeatherConfig,
)
from src.ingestion.cache import RefreshPolicy
from src.ingestion.cross_border import ingest_cross_border_flows
from src.ingestion.entsoe import ingest_generation_mix, ingest_prices
from src.ingestion.forecasts.cache import ingest_forecast_inputs
from src.ingestion.weather.cache import ingest_weather
from src.ingestion.window import IngestWindow

START = pd.Timestamp("2024-03-01", tz="UTC")
END = pd.Timestamp("2024-03-10 23:00", tz="UTC")
LATER = END + pd.Timedelta(days=3)
OVERLAP = RefreshPolicy(overlap=pd.Timedelta(hours=12))
TAIL = (END - pd.Timedelta(hours=12), LATER)
HOURS_LATER = int((LATER - START) / pd.Timedelta(hours=1)) + 1
VARIABLES = ["cloud_cover", "wind_speed_10m"]


def _frame(start, end, **columns) -> pd.DataFrame:
    """Hourly rows over ``[start, end]``; each column = hours since START + offset."""
    stamps = pd.date_range(start, end, freq="h")
    hours = np.asarray((stamps - START) / pd.Timedelta(hours=1), dtype=float)
    return pd.DataFrame(
        {"timestamp": stamps, **{name: hours + o for name, o in columns.items()}}
    )


def _entsoe() -> EntsoeConfig:
    return EntsoeConfig.model_validate({"bidding_zone": "PL"})


def _twice(run, target: str, columns: dict):
    """Run ``run(end, refresh)`` for END, then LATER; return the 2nd calls."""
    fake = mock.Mock(side_effect=lambda *a, **k: _frame(*_bounds(a, k), **columns))
    with mock.patch(target, fake):
        run(END, OVERLAP)
        fake.reset_mock()
        result = run(LATER, OVERLAP)
    return result, fake


def _bounds(args, kwargs):
    """The ``(start, end)`` a mocked downloader was called with."""
    if "start" in kwargs:
        return kwargs["start"], kwargs["end"]
    return args[-2], args[-1]


class TestPrices:
    def _run(self, tmp_path):
        def run(end, refresh):
            return ingest_prices(
                _entsoe(),
                tmp_path,
                IngestWindow(START, end),
                include_load=True,
                refresh=refresh,
            )

        return run

    def test_second_run_downloads_only_the_tail(self, tmp_path):
        """Positive: one tail request; the full window comes back."""
        (df, source), fake = _twice(
            self._run(tmp_path),
            "src.ingestion.entsoe.download_entsoe_data",
            {"price_eur_mwh": 0.0, "load_mw": 1.0},
        )
        assert fake.call_count == 1
        assert _bounds(fake.call_args.args, fake.call_args.kwargs) == TAIL
        assert source == "entsoe"
        assert len(df) == HOURS_LATER
        assert np.allclose(df["price_eur_mwh"], np.arange(HOURS_LATER))

    def test_full_refresh_downloads_everything(self, tmp_path):
        """Negative: ``--full-refresh`` ignores the cache."""
        run = self._run(tmp_path)
        fake = mock.Mock(
            side_effect=lambda *a, **k: _frame(
                *_bounds(a, k), price_eur_mwh=0.0, load_mw=0.0
            )
        )
        with mock.patch("src.ingestion.entsoe.download_entsoe_data", fake):
            run(END, OVERLAP)
            fake.reset_mock()
            run(END, RefreshPolicy(full=True))
        assert _bounds(fake.call_args.args, fake.call_args.kwargs) == (START, END)

    def test_covered_window_needs_no_download(self, tmp_path):
        """Positive: a pinned window inside the cache is a pure hit."""
        run = self._run(tmp_path)
        fake = mock.Mock(
            side_effect=lambda *a, **k: _frame(
                *_bounds(a, k), price_eur_mwh=0.0, load_mw=0.0
            )
        )
        with mock.patch("src.ingestion.entsoe.download_entsoe_data", fake):
            run(LATER, OVERLAP)
            fake.reset_mock()
            df, _ = run(END, OVERLAP)
        fake.assert_not_called()
        assert df["timestamp"].iloc[-1] == END


class TestGeneration:
    def test_second_run_downloads_only_the_tail(self, tmp_path):
        """Positive: the configured sources, full window, one tail request."""
        generation = ExternalGenerationConfig.model_validate(
            {"enabled": True, "sources": ["solar", "wind"]}
        )

        def run(end, refresh):
            return ingest_generation_mix(
                generation, _entsoe(), tmp_path, START, end, refresh
            )

        (df, _), fake = _twice(
            run,
            "src.ingestion.entsoe.download_generation_mix",
            {"solar_mw": 0.0, "wind_mw": 2.0},
        )
        assert fake.call_count == 1
        assert _bounds(fake.call_args.args, fake.call_args.kwargs) == TAIL
        assert list(df.columns) == ["timestamp", "solar_mw", "wind_mw"]
        assert len(df) == HOURS_LATER


class TestCrossBorder:
    def test_second_run_downloads_only_the_tail(self, tmp_path):
        """Positive: flows extended like the other ENTSO-E caches."""
        cross_border = ExternalCrossBorderConfig.model_validate(
            {"enabled": True, "neighbours": ["CZ"]}
        )

        def run(end, refresh):
            return ingest_cross_border_flows(
                cross_border, _entsoe(), tmp_path, START, end, refresh
            )

        (df, _), fake = _twice(
            run,
            "src.ingestion.cross_border.download_cross_border_flows",
            {"flow_cz_mw": 0.0},
        )
        assert fake.call_count == 1
        assert _bounds(fake.call_args.args, fake.call_args.kwargs) == TAIL
        assert len(df) == HOURS_LATER


class TestWeather:
    def test_each_location_downloads_only_the_tail(self, tmp_path):
        """Positive: one tail request per location."""
        cfg = WeatherConfig.model_validate(
            {"locations": ["warsaw", "krakow"], "variables": ["temperature_2m"]}
        )

        def run(end, refresh):
            return ingest_weather(cfg, tmp_path, START, end, refresh)

        (frames, _), fake = _twice(
            run,
            "src.ingestion.weather.cache.download_weather",
            {"temperature_2m": 0.0},
        )
        assert fake.call_count == 2
        assert {c.args[0] for c in fake.call_args_list} == {"warsaw", "krakow"}
        assert all(_bounds(c.args, c.kwargs) == TAIL for c in fake.call_args_list)
        assert len(frames["warsaw"]) == HOURS_LATER

    def test_synthetic_cache_not_allowed_is_replaced(self, tmp_path):
        """Negative: a synthetic entry is never extended with real data."""
        cfg = WeatherConfig.model_validate(
            {"locations": ["warsaw"], "variables": ["temperature_2m"]}
        )
        synthetic = cfg.model_copy(update={"allow_synthetic": True})
        with mock.patch(
            "src.ingestion.weather.cache.download_weather",
            side_effect=RuntimeError("offline"),
        ):
            ingest_weather(synthetic, tmp_path, START, END, OVERLAP)
        fake = mock.Mock(
            side_effect=lambda *a, **k: _frame(*_bounds(a, k), temperature_2m=0.0)
        )
        with mock.patch("src.ingestion.weather.cache.download_weather", fake):
            _, sources = ingest_weather(cfg, tmp_path, START, LATER, OVERLAP)
        assert _bounds(fake.call_args.args, fake.call_args.kwargs) == (START, LATER)
        assert sources == {"warsaw": "open-meteo"}


class TestForecastInputs:
    @staticmethod
    def _config() -> PipelineConfig:
        return PipelineConfig.model_validate(
            {
                "data": {
                    "target_col": "price_eur_mwh",
                    "train_end": "2024-03-05",
                    "val_end": "2024-03-08",
                },
                "features": {
                    "weather": {"locations": ["warsaw"]},
                    "external": {"load": {"enabled": True}},
                    "forecast": {
                        "weather": {"enabled": True, "variables": VARIABLES},
                        "load": {"enabled": True},
                    },
                },
                "model": {"type": "sklearn.dummy.DummyRegressor"},
            }
        )

    @pytest.mark.parametrize(
        "target", ["download_previous_runs", "download_load_forecast_history"]
    )
    def test_second_run_downloads_only_the_tail(self, tmp_path, target):
        """Positive: previous runs and the load forecast are extended too."""
        cfg = self._config()
        both = {
            "download_previous_runs": dict.fromkeys(VARIABLES, 0.0),
            "download_load_forecast_history": {"load_mw": 0.0},
        }
        fakes = {
            name: mock.Mock(
                side_effect=lambda *a, _c=cols, **k: _frame(*_bounds(a, k), **_c)
            )
            for name, cols in both.items()
        }
        with mock.patch.multiple("src.ingestion.forecasts.cache", **fakes):
            ingest_forecast_inputs(cfg, tmp_path, START, END, OVERLAP)
            for fake in fakes.values():
                fake.reset_mock()
            ingest_forecast_inputs(cfg, tmp_path, START, LATER, OVERLAP)
        fake = fakes[target]
        assert fake.call_count == 1
        assert _bounds(fake.call_args.args, fake.call_args.kwargs) == TAIL
