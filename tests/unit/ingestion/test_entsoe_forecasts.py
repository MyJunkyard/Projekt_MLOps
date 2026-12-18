"""Unit tests for the ENTSO-E day-ahead forecast downloads (load, wind/solar).

The entsoe-py client is mocked; no network.
"""

from unittest import mock

import numpy as np
import pandas as pd
import pytest
from entsoe.exceptions import NoMatchingDataError

from src.config.models import EntsoeConfig
from src.ingestion.entsoe import (
    download_load_forecast,
    download_wind_solar_forecast,
)
from src.ingestion.entsoe_client import MissingApiKeyError

START = pd.Timestamp("2026-12-08 23:00", tz="UTC")
END = pd.Timestamp("2026-12-10 22:00", tz="UTC")
KEY = {"ENTSOE_API_KEY": "test-key"}


def _cfg() -> EntsoeConfig:
    return EntsoeConfig.model_validate({"bidding_zone": "PL"})


def _local_index(periods: int, freq: str = "h") -> pd.DatetimeIndex:
    return pd.date_range(START, periods=periods, freq=freq).tz_convert("Europe/Warsaw")


@mock.patch.dict("os.environ", KEY, clear=False)
@mock.patch("src.ingestion.entsoe_client.EntsoeClient")
class TestDownloadLoadForecast:
    def test_forecast_column_in_utc(self, client_class):
        """Positive: entsoe-py's 'Forecasted Load' frame becomes UTC ``load_mw``."""
        client = client_class.return_value
        client.query_load_forecast.return_value = pd.DataFrame(
            {"Forecasted Load": np.arange(8, dtype=float)},
            index=_local_index(8, "15min"),
        )
        frame = download_load_forecast(_cfg(), START, END)
        assert list(frame.columns) == ["load_mw"]
        assert str(frame.index.tz) == "UTC"
        assert frame.index[0] == START
        args, kwargs = client.query_load_forecast.call_args
        assert args[0] == "PL"
        assert kwargs["start"].tz_convert("UTC") == START

    def test_no_data_raises(self, client_class):
        """Negative: an empty answer is an error the fetch log records."""
        client_class.return_value.query_load_forecast.side_effect = (
            NoMatchingDataError()
        )
        with pytest.raises(ValueError, match="load forecast"):
            download_load_forecast(_cfg(), START, END)


@mock.patch.dict("os.environ", KEY, clear=False)
@mock.patch("src.ingestion.entsoe_client.EntsoeClient")
class TestDownloadWindSolarForecast:
    def test_per_production_type_in_utc(self, client_class):
        """Positive: canonical (type, flow) columns, unmapped, indexed in UTC."""
        client = client_class.return_value
        client.query_wind_and_solar_forecast.return_value = pd.DataFrame(
            {"Solar": np.zeros(4), "Wind Onshore": np.ones(4)},
            index=_local_index(4),
        )
        frame = download_wind_solar_forecast(_cfg(), START, END)
        assert list(frame.columns) == [
            ("Solar", "generation"),
            ("Wind Onshore", "generation"),
        ]
        assert str(frame.index.tz) == "UTC"

    def test_query_failure_propagates(self, client_class):
        """Negative: a failing query is not swallowed."""
        client_class.return_value.query_wind_and_solar_forecast.side_effect = (
            ValueError("boom")
        )
        with pytest.raises(ValueError):
            download_wind_solar_forecast(_cfg(), START, END)


@mock.patch.dict("os.environ", {}, clear=True)
@pytest.mark.parametrize(
    "download", [download_load_forecast, download_wind_solar_forecast]
)
def test_no_api_key_raises(download):
    """Negative: without a key nothing is queried."""
    with pytest.raises(MissingApiKeyError):
        download(_cfg(), START, END)


class TestChunkRetry:
    """``query_in_year_chunks`` retries transient HTTP errors per chunk."""

    @staticmethod
    def _http_error(status: int):
        from requests import HTTPError, Response

        response = Response()
        response.status_code = status
        return HTTPError(f"{status} Server Error", response=response)

    @mock.patch.dict("os.environ", KEY, clear=False)
    @mock.patch("src.ingestion.entsoe_client._sleep")
    @mock.patch("src.ingestion.entsoe_client.EntsoeClient")
    def test_transient_5xx_is_retried(self, client_class, sleep):
        """Positive: a 599 then an answer -> the chunk arrives."""
        client = client_class.return_value
        good = pd.DataFrame(
            {"Forecasted Load": np.arange(4, dtype=float)}, index=_local_index(4)
        )
        client.query_load_forecast.side_effect = [self._http_error(599), good]
        frame = download_load_forecast(_cfg(), START, START + pd.Timedelta(hours=3))
        assert len(frame) == 4
        assert sleep.call_count == 1

    @mock.patch.dict("os.environ", KEY, clear=False)
    @mock.patch("src.ingestion.entsoe_client._sleep")
    @mock.patch("src.ingestion.entsoe_client.EntsoeClient")
    def test_client_error_is_not_retried(self, client_class, sleep):
        """Negative: a 4xx (bad request, auth) fails at once."""
        client_class.return_value.query_load_forecast.side_effect = self._http_error(
            401
        )
        with pytest.raises(ValueError, match="request failed"):
            download_load_forecast(_cfg(), START, END)
        sleep.assert_not_called()

    @mock.patch.dict("os.environ", KEY, clear=False)
    @mock.patch("src.ingestion.entsoe_client._sleep")
    @mock.patch("src.ingestion.entsoe_client.EntsoeClient")
    def test_persistent_5xx_gives_up(self, client_class, sleep):
        """Negative: after the last attempt the redacted error propagates."""
        client_class.return_value.query_load_forecast.side_effect = self._http_error(
            599
        )
        with pytest.raises(ValueError, match="599"):
            download_load_forecast(_cfg(), START, END)
        assert sleep.call_count == 3
