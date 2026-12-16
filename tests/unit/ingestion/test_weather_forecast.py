"""Unit tests for ingestion/weather/forecast.py (network mocked)."""

from unittest import mock

import pandas as pd
import pytest
import requests

from src.ingestion.weather.forecast import FORECAST_URL, download_weather_forecast
from src.ingestion.weather.locations import LOCATION_COORDS

VARIABLES = ["temperature_2m", "wind_speed_100m"]


def _payload(n: int = 4, null_last: bool = False) -> dict:
    times = pd.date_range("2026-12-08", periods=n, freq="h").strftime("%Y-%m-%dT%H:%M")
    temps = [float(i) for i in range(n)]
    winds = [10.0 + i for i in range(n)]
    if null_last:
        temps[-1] = None
        winds[-1] = None
    return {
        "hourly": {
            "time": list(times),
            "temperature_2m": temps,
            "wind_speed_100m": winds,
        }
    }


class TestDownloadWeatherForecast:
    """The forecast endpoint: parameters, parsing, failures."""

    @mock.patch("src.ingestion.weather.openmeteo.requests.get")
    def test_request_and_schema(self, mock_get):
        """Positive: forecast URL, past_days, today included, UTC frame."""
        mock_get.return_value.json.return_value = _payload()
        frame = download_weather_forecast("warsaw", VARIABLES, 8, 2)
        args, kwargs = mock_get.call_args
        assert args[0] == FORECAST_URL
        assert kwargs["params"]["past_days"] == 8
        assert kwargs["params"]["forecast_days"] == 3  # today + 2
        assert kwargs["params"]["latitude"] == LOCATION_COORDS["warsaw"][0]
        assert list(frame.columns) == ["timestamp", *VARIABLES]
        assert str(frame["timestamp"].dt.tz) == "UTC"

    @mock.patch("src.ingestion.weather.openmeteo.requests.get")
    def test_all_null_hours_dropped(self, mock_get):
        """Negative: hours the API returns as null are not data."""
        mock_get.return_value.json.return_value = _payload(null_last=True)
        assert len(download_weather_forecast("warsaw", VARIABLES, 1, 0)) == 3

    @pytest.mark.parametrize(("past", "ahead"), [(0, 1), (71, 1), (1, 16)])
    def test_out_of_range_days_rejected(self, past, ahead):
        """Negative: days outside what the API serves fail before any request."""
        with mock.patch("src.ingestion.weather.openmeteo.requests.get") as mock_get:
            with pytest.raises(ValueError):
                download_weather_forecast("warsaw", VARIABLES, past, ahead)
        mock_get.assert_not_called()

    @mock.patch("src.common.retry.time.sleep")
    @mock.patch("src.ingestion.weather.openmeteo.requests.get")
    def test_offline_raises_after_retries(self, mock_get, _sleep):
        """Negative: a dead network is a RuntimeError, never synthetic data."""
        mock_get.side_effect = requests.ConnectionError("offline")
        with pytest.raises(RuntimeError, match="Open-Meteo download failed"):
            download_weather_forecast("warsaw", VARIABLES, 1, 0)
