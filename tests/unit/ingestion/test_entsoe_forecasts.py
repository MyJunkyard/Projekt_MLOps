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
    MissingApiKeyError,
    download_load_forecast,
    download_wind_solar_forecast,
)

START = pd.Timestamp("2026-12-08 23:00", tz="UTC")
END = pd.Timestamp("2026-12-10 22:00", tz="UTC")
KEY = {"ENTSOE_API_KEY": "test-key"}


def _cfg() -> EntsoeConfig:
    return EntsoeConfig.model_validate({"bidding_zone": "PL"})


def _local_index(periods: int, freq: str = "h") -> pd.DatetimeIndex:
    return pd.date_range(START, periods=periods, freq=freq).tz_convert("Europe/Warsaw")


@mock.patch.dict("os.environ", KEY, clear=False)
@mock.patch("src.ingestion.entsoe.EntsoeClient")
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
@mock.patch("src.ingestion.entsoe.EntsoeClient")
class TestDownloadWindSolarForecast:
    def test_per_production_type_in_utc(self, client_class):
        """Positive: the PSR columns come back unmapped, indexed in UTC."""
        client = client_class.return_value
        client.query_wind_and_solar_forecast.return_value = pd.DataFrame(
            {"Solar": np.zeros(4), "Wind Onshore": np.ones(4)},
            index=_local_index(4),
        )
        frame = download_wind_solar_forecast(_cfg(), START, END)
        assert list(frame.columns) == ["Solar", "Wind Onshore"]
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
