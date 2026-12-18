"""Unit tests for the cross-border flow ingestion (``ingestion/cross_border.py``).

Covers the net-import download (mocked entsoe-py client, both directions,
year chunks, UTC, 15-minute data, empty years), the synthetic fallback, the
cache discipline of ``ingest_cross_border_flows``, and the signed-column
exemption in ingest validation.
"""

from unittest import mock

import numpy as np
import pandas as pd
import pytest
from entsoe.exceptions import NoMatchingDataError

from src.config.models import DataConfig, EntsoeConfig, ExternalCrossBorderConfig
from src.ingestion.cross_border import (
    download_cross_border_flows,
    generate_synthetic_flows,
    ingest_cross_border_flows,
)
from src.ingestion.entsoe_client import InvalidBiddingZoneError, MissingApiKeyError
from src.ingestion.validation import validate_entsoe_data

START = pd.Timestamp("2024-01-01", tz="UTC")
END = pd.Timestamp("2024-01-01 23:00", tz="UTC")
KEY = {"ENTSOE_API_KEY": "test-key"}


def _entsoe_cfg(allow_synthetic=False) -> EntsoeConfig:
    return EntsoeConfig.model_validate(
        {
            "bidding_zone": "PL",
            "start_date": "2024-01-01",
            "allow_synthetic": allow_synthetic,
        }
    )


def _series(values, start="2024-01-01", freq="h", tz="Europe/Warsaw"):
    idx = pd.date_range(start, periods=len(values), freq=freq, tz=tz)
    return pd.Series(np.asarray(values, dtype=float), index=idx)


def _client(flows):
    """Mock client whose query_crossborder_flows returns ``flows[(from, to)]``."""
    client = mock.MagicMock()

    def query(origin, target, start, end):
        result = flows[(origin, target)]
        if isinstance(result, Exception):
            raise result
        return result

    client.query_crossborder_flows.side_effect = query
    return client


class TestDownloadCrossBorderFlows:
    @mock.patch.dict("os.environ", KEY, clear=False)
    @mock.patch("src.ingestion.entsoe_client.EntsoeClient")
    def test_net_import_is_in_minus_out(self, client_class):
        """Positive: flow = (CZ->PL) - (PL->CZ), signed, UTC timestamps."""
        client_class.return_value = _client(
            {
                ("CZ", "PL"): _series([100.0] * 24),
                ("PL", "CZ"): _series([300.0] * 24),
            }
        )
        df = download_cross_border_flows(_entsoe_cfg(), ["CZ"], START, END)
        assert list(df.columns) == ["timestamp", "flow_cz_mw"]
        assert (df["flow_cz_mw"] == -200.0).all()  # net export
        assert str(df["timestamp"].dt.tz) == "UTC"

    @mock.patch.dict("os.environ", KEY, clear=False)
    @mock.patch("src.ingestion.entsoe_client.EntsoeClient")
    def test_one_column_per_neighbour(self, client_class):
        """Positive: every neighbour gets its own flow column."""
        client_class.return_value = _client(
            {
                ("CZ", "PL"): _series([10.0] * 24),
                ("PL", "CZ"): _series([0.0] * 24),
                ("LT", "PL"): _series([0.0] * 24),
                ("PL", "LT"): _series([5.0] * 24),
            }
        )
        df = download_cross_border_flows(_entsoe_cfg(), ["CZ", "LT"], START, END)
        assert set(df.columns) == {"timestamp", "flow_cz_mw", "flow_lt_mw"}
        assert (df["flow_lt_mw"] == -5.0).all()

    @mock.patch.dict("os.environ", KEY, clear=False)
    @mock.patch("src.ingestion.entsoe_client.EntsoeClient")
    def test_quarter_hour_data_averaged_to_hours(self, client_class):
        """Positive: 15-minute flows become hourly means before netting."""
        client_class.return_value = _client(
            {
                ("CZ", "PL"): _series(
                    [0.0, 100.0, 200.0, 300.0] * 2, freq="15min", tz="UTC"
                ),
                ("PL", "CZ"): _series([0.0] * 2, freq="h", tz="UTC"),
            }
        )
        df = download_cross_border_flows(
            _entsoe_cfg(), ["CZ"], START, START + pd.Timedelta("1h45min")
        )
        assert len(df) == 2
        assert df["flow_cz_mw"].tolist() == [150.0, 150.0]

    @mock.patch.dict("os.environ", KEY, clear=False)
    @mock.patch("src.ingestion.entsoe_client.EntsoeClient")
    def test_last_hour_is_complete(self, client_class):
        """Regression: the window end is inclusive — the last hour is kept.

        ENTSO-E treats a query end as exclusive; the live check returned 167
        of 168 hours before the query was extended by one hour.
        """
        quarters = 25 * 4  # 00:00 .. 24:45 — the API answers up to query end
        client = _client(
            {
                ("CZ", "PL"): _series([10.0] * quarters, freq="15min", tz="UTC"),
                ("PL", "CZ"): _series([0.0] * quarters, freq="15min", tz="UTC"),
            }
        )
        client_class.return_value = client
        df = download_cross_border_flows(_entsoe_cfg(), ["CZ"], START, END)
        assert len(df) == 24
        assert df["timestamp"].max() == END
        _, kwargs = client.query_crossborder_flows.call_args
        assert kwargs["end"].tz_convert("UTC") == END + pd.Timedelta(hours=1)

    @mock.patch.dict("os.environ", KEY, clear=False)
    @mock.patch("src.ingestion.entsoe_client.EntsoeClient")
    def test_year_chunks_concatenated_and_deduplicated(self, client_class):
        """Positive: a two-year window issues one query per year per direction."""
        overlap = _series([1.0] * 48, start="2023-12-31")
        client = _client({("CZ", "PL"): overlap, ("PL", "CZ"): overlap * 0})
        client_class.return_value = client
        df = download_cross_border_flows(
            _entsoe_cfg(),
            ["CZ"],
            pd.Timestamp("2023-12-31", tz="UTC"),
            pd.Timestamp("2024-01-01 12:00", tz="UTC"),
        )
        assert client.query_crossborder_flows.call_count == 4  # 2 years x 2 dirs
        assert df["timestamp"].is_unique
        assert df["timestamp"].is_monotonic_increasing

    @mock.patch.dict("os.environ", KEY, clear=False)
    @mock.patch("src.ingestion.entsoe_client.EntsoeClient")
    def test_one_sided_hours_are_gaps(self, client_class):
        """Positive: an hour missing in one direction is NaN, not a guess."""
        client_class.return_value = _client(
            {
                ("CZ", "PL"): _series([10.0] * 24),
                ("PL", "CZ"): _series([0.0] * 12),
            }
        )
        df = download_cross_border_flows(_entsoe_cfg(), ["CZ"], START, END)
        assert df["flow_cz_mw"].isna().sum() == 12

    @mock.patch.dict("os.environ", KEY, clear=False)
    @mock.patch("src.ingestion.entsoe_client.EntsoeClient")
    def test_zone_without_any_data_raises(self, client_class):
        """Negative: a neighbour with no data would be all-NaN — fail early."""
        empty = NoMatchingDataError()
        client_class.return_value = _client(
            {("SE_4", "PL"): empty, ("PL", "SE_4"): empty}
        )
        with pytest.raises(ValueError, match="SE_4.*neighbours"):
            download_cross_border_flows(_entsoe_cfg(), ["SE_4"], START, END)

    @mock.patch.dict("os.environ", KEY, clear=False)
    @mock.patch("src.ingestion.entsoe_client.EntsoeClient")
    def test_query_failure_propagates(self, client_class):
        """Negative: a query error is a ValueError, never a missing key."""
        client_class.return_value = _client(
            {("CZ", "PL"): ValueError("boom"), ("PL", "CZ"): _series([0.0])}
        )
        with pytest.raises(ValueError, match="cross-border flow query failed") as e:
            download_cross_border_flows(_entsoe_cfg(), ["CZ"], START, END)
        assert not isinstance(e.value, MissingApiKeyError)

    def test_unknown_neighbour_rejected_before_network(self):
        """Negative: an unknown area code fails before any client call."""
        with pytest.raises(InvalidBiddingZoneError):
            download_cross_border_flows(_entsoe_cfg(), ["XX"], START, END)

    @mock.patch.dict("os.environ", {}, clear=True)
    def test_missing_api_key(self):
        """Negative: no key → MissingApiKeyError (caller decides fallback)."""
        with pytest.raises(MissingApiKeyError):
            download_cross_border_flows(_entsoe_cfg(), ["CZ"], START, END)


class TestSyntheticFlows:
    def test_signed_columns_per_neighbour(self):
        """Positive: one column per neighbour, crossing zero like real flows."""
        ts = pd.date_range(START, periods=24 * 14, freq="h")
        df = generate_synthetic_flows(ts, ["CZ", "DE_LU"])
        assert list(df.columns) == ["flow_cz_mw", "flow_de_lu_mw"]
        assert (df < 0).any().all() and (df > 0).any().all()


class TestIngestCrossBorderFlows:
    def _cfg(self, neighbours=("CZ",)):
        return ExternalCrossBorderConfig(enabled=True, neighbours=list(neighbours))

    def test_cache_hit_avoids_second_download(self, tmp_path):
        """Positive: a covering cache entry means no new download."""
        flows = pd.DataFrame(
            {
                "timestamp": pd.date_range(START, periods=48, freq="h"),
                "flow_cz_mw": np.linspace(-100, 100, 48),
            }
        )
        with mock.patch(
            "src.ingestion.cross_border.download_cross_border_flows",
            return_value=flows,
        ) as download:
            ingest_cross_border_flows(self._cfg(), _entsoe_cfg(), tmp_path, START, END)
            df, source = ingest_cross_border_flows(
                self._cfg(), _entsoe_cfg(), tmp_path, START, END
            )
        assert download.call_count == 1
        assert source == "entsoe"
        assert len(df) == 24  # clipped to the requested window
        assert df["timestamp"].max() == END

    def test_new_neighbour_triggers_download(self, tmp_path):
        """Negative: a cache without a configured neighbour is a miss."""
        cz = pd.DataFrame(
            {"timestamp": pd.date_range(START, periods=24, freq="h"),
             "flow_cz_mw": 1.0}
        )
        both = cz.assign(flow_sk_mw=2.0)
        with mock.patch(
            "src.ingestion.cross_border.download_cross_border_flows",
            side_effect=[cz, both],
        ) as download:
            ingest_cross_border_flows(self._cfg(), _entsoe_cfg(), tmp_path, START, END)
            df, _ = ingest_cross_border_flows(
                self._cfg(["CZ", "SK"]), _entsoe_cfg(), tmp_path, START, END
            )
        assert download.call_count == 2
        assert list(df.columns) == ["timestamp", "flow_cz_mw", "flow_sk_mw"]

    def test_other_bidding_zone_triggers_download(self, tmp_path):
        """Negative: a cache written for another bidding zone is a miss."""
        flows = pd.DataFrame(
            {"timestamp": pd.date_range(START, periods=24, freq="h"),
             "flow_cz_mw": 1.0}
        )
        other_zone = EntsoeConfig.model_validate(
            {"bidding_zone": "SK", "start_date": "2024-01-01"}
        )
        with mock.patch(
            "src.ingestion.cross_border.download_cross_border_flows",
            return_value=flows,
        ) as download:
            ingest_cross_border_flows(self._cfg(), _entsoe_cfg(), tmp_path, START, END)
            ingest_cross_border_flows(self._cfg(), other_zone, tmp_path, START, END)
        assert download.call_count == 2

    @mock.patch.dict("os.environ", {}, clear=True)
    def test_no_key_without_synthetic_raises(self, tmp_path):
        """Negative: no key and no opt-in → RuntimeError, nothing cached."""
        with pytest.raises(RuntimeError, match="allow_synthetic is false"):
            ingest_cross_border_flows(self._cfg(), _entsoe_cfg(), tmp_path, START, END)
        assert not (tmp_path / "entsoe" / "cross_border").exists()

    @mock.patch.dict("os.environ", {}, clear=True)
    def test_no_key_with_synthetic_caches_synthetic(self, tmp_path):
        """Positive: the explicit opt-in caches a synthetic frame, marked so."""
        df, source = ingest_cross_border_flows(
            self._cfg(), _entsoe_cfg(allow_synthetic=True), tmp_path, START, END
        )
        assert source == "synthetic"
        assert len(df) == 24

    @mock.patch.dict("os.environ", {}, clear=True)
    def test_synthetic_cache_refused_without_flag(self, tmp_path):
        """Negative: a synthetic cache is never reused for a real run."""
        ingest_cross_border_flows(
            self._cfg(), _entsoe_cfg(allow_synthetic=True), tmp_path, START, END
        )
        with pytest.raises(RuntimeError, match="SYNTHETIC"):
            ingest_cross_border_flows(self._cfg(), _entsoe_cfg(), tmp_path, START, END)


class TestSignedFlowValidation:
    def _data(self):
        return DataConfig.model_validate(
            {"target_col": "price_eur_mwh", "train_end": "2024-01-01",
             "val_end": "2024-01-02"}
        )

    def _frame(self, **cols):
        return pd.DataFrame(
            {"timestamp": pd.date_range(START, periods=3, freq="h"),
             "price_eur_mwh": [1.0, 2.0, 3.0], **cols}
        )

    def test_negative_flow_accepted(self):
        """Positive (F-a): net exports are negative and valid."""
        assert validate_entsoe_data(
            self._frame(flow_cz_mw=[-100.0, 0.0, 50.0]), self._data()
        )

    def test_negative_generation_still_rejected(self):
        """Negative: the exemption is for flows only."""
        with pytest.raises(ValueError, match="wind_mw"):
            validate_entsoe_data(self._frame(wind_mw=[-1.0, 0.0, 1.0]), self._data())


class TestApiKeyNeverLeaks:
    """HTTP errors quote the request URL — the token must be redacted."""

    SECRET = "00000000-dead-beef-0000-000000000000"

    def _http_error(self):
        from requests import HTTPError

        return HTTPError(
            "599 Server Error: status code 599 for url: https://web-api.tp."
            f"entsoe.eu/api?documentType=A11&securityToken={self.SECRET}"
            "&periodStart=202611200000"
        )

    @mock.patch.dict("os.environ", KEY, clear=False)
    @mock.patch("src.ingestion.entsoe_client.EntsoeClient")
    def test_flow_http_error_redacted_and_unchained(self, client_class, caplog):
        """Negative: message, log and traceback chain carry no token."""
        client_class.return_value = _client(
            {("CZ", "PL"): self._http_error(), ("PL", "CZ"): _series([0.0])}
        )
        with pytest.raises(ValueError, match="request failed") as e:
            download_cross_border_flows(_entsoe_cfg(), ["CZ"], START, END)
        assert self.SECRET not in str(e.value)
        assert "securityToken=***" in str(e.value)
        assert e.value.__cause__ is None and e.value.__suppress_context__
        assert self.SECRET not in caplog.text

    @mock.patch.dict("os.environ", KEY, clear=False)
    @mock.patch("src.ingestion.entsoe_client.EntsoeClient")
    def test_price_http_error_redacted(self, client_class):
        """Negative: the price download redacts the token too."""
        from src.ingestion.entsoe import download_entsoe_data

        client_class.return_value.query_day_ahead_prices.side_effect = (
            self._http_error()
        )
        with pytest.raises(ValueError, match="day-ahead price request failed") as e:
            download_entsoe_data(_entsoe_cfg())
        assert self.SECRET not in str(e.value)
        assert e.value.__cause__ is None

    def test_redact_api_key(self):
        """Positive: only the token value is replaced."""
        from src.ingestion.entsoe_client import redact_api_key

        text = f"api?a=1&securityToken={self.SECRET}&b=2"
        assert redact_api_key(text) == "api?a=1&securityToken=***&b=2"
