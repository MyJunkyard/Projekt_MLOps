"""Unit tests for ingestion/forecasts — Previous Runs, load forecast, caches.

The network is mocked: ``get_json_with_retries`` for Open-Meteo and
``download_load_forecast`` for ENTSO-E.
"""

from unittest import mock

import numpy as np
import pandas as pd
import pytest

from src.config.models import PipelineConfig
from src.ingestion.forecasts import cache as forecast_cache
from src.ingestion.forecasts import load_forecast, previous_runs
from src.ingestion.forecasts.cache import ingest_forecast_inputs, load_forecast_inputs
from src.ingestion.forecasts.load_forecast import download_load_forecast_history
from src.ingestion.forecasts.previous_runs import download_previous_runs

VARIABLES = ["cloud_cover", "wind_speed_10m"]


def _payload(start: str, end: str, lead: int = 2, gap: slice | None = None) -> dict:
    """An Open-Meteo hourly payload of the Previous Runs fields."""
    times = pd.date_range(start, f"{end} 23:00", freq="h")
    values = np.arange(len(times), dtype=float)
    cloud = values.copy()
    if gap is not None:
        cloud[gap] = np.nan
    return {
        "hourly": {
            "time": [t.strftime("%Y-%m-%dT%H:%M") for t in times],
            f"cloud_cover_previous_day{lead}": [
                None if np.isnan(v) else v for v in cloud
            ],
            f"wind_speed_10m_previous_day{lead}": list(values / 10),
        }
    }


class TestDownloadPreviousRuns:
    def test_one_request_per_year_with_the_pinned_model(self):
        """Positive: yearly chunks, model and day-2 fields, suffix stripped."""
        payloads = [
            _payload("2023-12-30", "2023-12-31"),
            _payload("2024-01-01", "2024-01-02"),
        ]
        with mock.patch.object(
            previous_runs, "get_json_with_retries", side_effect=payloads
        ) as get:
            frame = download_previous_runs(
                "warsaw",
                VARIABLES,
                "jma_gsm",
                2,
                pd.Timestamp("2023-12-30", tz="UTC"),
                pd.Timestamp("2024-01-02 23:00", tz="UTC"),
            )
        assert get.call_count == 2
        params = get.call_args_list[0].args[1]
        assert params["models"] == "jma_gsm"
        assert (
            params["hourly"] == "cloud_cover_previous_day2,wind_speed_10m_previous_day2"
        )
        assert (params["start_date"], params["end_date"]) == (
            "2023-12-30",
            "2023-12-31",
        )
        assert list(frame.columns) == ["timestamp", *VARIABLES]
        assert len(frame) == 96
        assert str(frame["timestamp"].dt.tz) == "UTC"

    def test_gaps_are_kept_as_published(self):
        """Negative: missing values stay missing; nothing is interpolated."""
        payload = _payload("2024-01-01", "2024-01-02", gap=slice(5, 8))
        payload["hourly"]["cloud_cover_previous_day2"][20:30] = [None] * 10
        with mock.patch.object(
            previous_runs, "get_json_with_retries", return_value=payload
        ):
            frame = download_previous_runs(
                "warsaw",
                VARIABLES,
                "jma_gsm",
                2,
                pd.Timestamp("2024-01-01", tz="UTC"),
                pd.Timestamp("2024-01-02", tz="UTC"),
            )
        cloud = frame["cloud_cover"]
        assert cloud.iloc[5:8].isna().all()
        assert cloud.iloc[20:30].isna().all()


class TestDownloadLoadForecastHistory:
    def test_hourly_means_across_a_resolution_switch(self):
        """Positive: hourly and quarter-hourly years both become hourly means."""
        hourly = pd.DataFrame(
            {"load_mw": [100.0, 110.0]},
            index=pd.date_range("2023-12-31 22:00", periods=2, freq="h", tz="UTC"),
        )
        quarter = pd.DataFrame(
            {"load_mw": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]},
            index=pd.date_range("2024-01-01 00:00", periods=8, freq="15min", tz="UTC"),
        )
        with mock.patch.object(
            load_forecast, "download_load_forecast", side_effect=[hourly, quarter]
        ) as download:
            frame = download_load_forecast_history(
                mock.MagicMock(),
                pd.Timestamp("2023-12-31 22:00", tz="UTC"),
                pd.Timestamp("2024-01-01 01:00", tz="UTC"),
            )
        assert download.call_count == 2
        assert frame["load_mw"].tolist() == [100.0, 110.0, 2.5, 6.5]

    def test_transient_error_is_retried(self):
        """Positive: a 599 is retried; the year still arrives."""
        good = pd.DataFrame(
            {"load_mw": [1.0]},
            index=pd.DatetimeIndex([pd.Timestamp("2024-01-01", tz="UTC")]),
        )
        with mock.patch.object(
            load_forecast,
            "download_load_forecast",
            side_effect=[ValueError("599"), good],
        ):
            frame = download_load_forecast_history(
                mock.MagicMock(),
                pd.Timestamp("2024-01-01", tz="UTC"),
                pd.Timestamp("2024-01-01", tz="UTC"),
                pause_seconds=0,
            )
        assert frame["load_mw"].tolist() == [1.0]

    def test_persistent_error_raises(self):
        """Negative: after the last attempt the error propagates."""
        with (
            mock.patch.object(
                load_forecast, "download_load_forecast", side_effect=ValueError("599")
            ),
            pytest.raises(ValueError, match="599"),
        ):
            download_load_forecast_history(
                mock.MagicMock(),
                pd.Timestamp("2024-01-01", tz="UTC"),
                pd.Timestamp("2024-01-01", tz="UTC"),
                attempts=2,
                pause_seconds=0,
            )


def _config(model: str = "jma_gsm") -> PipelineConfig:
    return PipelineConfig.model_validate(
        {
            "data": {
                "target_col": "price_eur_mwh",
                "train_end": "2024-01-01",
                "val_end": "2024-01-02",
            },
            "features": {
                "weather": {"locations": ["warsaw"]},
                "external": {
                    "load": {"enabled": True},
                    "generation": {"enabled": True},
                },
                "forecast": {
                    "weather": {
                        "enabled": True,
                        "model": model,
                        "variables": VARIABLES,
                    },
                    "load": {"enabled": True},
                },
            },
            "model": {"type": "sklearn.dummy.DummyRegressor"},
        }
    )


START = pd.Timestamp("2024-01-01", tz="UTC")
END = pd.Timestamp("2024-01-02 23:00", tz="UTC")


def _weather_frame() -> pd.DataFrame:
    times = pd.date_range(START, END, freq="h")
    return pd.DataFrame(
        {"timestamp": times, "cloud_cover": 50.0, "wind_speed_10m": 10.0}
    )


def _load_frame() -> pd.DataFrame:
    times = pd.date_range(START, END, freq="h")
    return pd.DataFrame({"timestamp": times, "load_mw": 15000.0})


class TestForecastCaches:
    def _ingest(self, tmp_path, cfg=None):
        with (
            mock.patch.object(
                forecast_cache, "download_previous_runs", return_value=_weather_frame()
            ) as weather,
            mock.patch.object(
                forecast_cache,
                "download_load_forecast_history",
                return_value=_load_frame(),
            ) as load,
        ):
            sources = ingest_forecast_inputs(cfg or _config(), tmp_path, START, END)
        return sources, weather, load

    def test_download_then_cache_hit(self, tmp_path):
        """Positive: the first ingest downloads, the second reads the cache."""
        sources, weather, load = self._ingest(tmp_path)
        assert (weather.call_count, load.call_count) == (1, 1)
        assert set(sources) == {
            "forecast/previous_runs/warsaw",
            "forecast/entsoe_load",
        }
        _, weather, load = self._ingest(tmp_path)
        assert (weather.call_count, load.call_count) == (0, 0)

    def test_offline_reader(self, tmp_path):
        """Positive: featurise reads the cached series, clipped."""
        self._ingest(tmp_path)
        inputs = load_forecast_inputs(
            _config(), tmp_path, START, START + pd.Timedelta(hours=5)
        )
        assert list(inputs.weather) == ["warsaw"]
        assert len(inputs.weather["warsaw"]) == 6
        assert inputs.load is not None and len(inputs.load) == 6

    def test_missing_cache_refuses(self, tmp_path):
        """Negative: featurise never downloads."""
        with pytest.raises(FileNotFoundError, match="make ingest"):
            load_forecast_inputs(_config(), tmp_path, START, END)

    def test_window_beyond_the_cache_refuses(self, tmp_path):
        """Negative: an uncovered range is not served partially."""
        self._ingest(tmp_path)
        with pytest.raises(FileNotFoundError):
            load_forecast_inputs(_config(), tmp_path, START, END + pd.Timedelta(days=1))
