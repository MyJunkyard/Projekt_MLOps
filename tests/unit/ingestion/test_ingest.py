"""Unit tests for the ingestion package.

Covers generate_synthetic_data, validate_schema, save_raw_data,
download_entsoe_data, validate_entsoe_data, reindex_to_grid,
forward_fill_gaps, write_manifest, and the ingest main() orchestration.
"""

import hashlib
import json
import logging
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from src.config.models import DataConfig, EntsoeConfig, PipelineConfig
from src.ingestion.entsoe import download_entsoe_data
from src.ingestion.entsoe_client import (
    ApiKeyConfigError,
    InvalidBiddingZoneError,
    MissingApiKeyError,
    _read_api_key,
    query_in_year_chunks,
    resolve_bidding_zone,
)
from src.ingestion.entsoe_frames import hourly_frame
from src.ingestion.main import main
from src.ingestion.manifest import save_raw_data, write_manifest
from src.ingestion.synthetic import generate_synthetic_data
from src.ingestion.validation import (
    fill_gaps,
    forward_fill_gaps,
    reindex_to_grid,
    unpublished_mask,
    validate_entsoe_data,
    validate_schema,
)


def _prices(n=24):
    """Build a deterministic 24-row price Series fixture.

    Args:
        n: Number of hourly rows to generate.

    Returns:
        A UTC-indexed Series of linearly spaced prices.
    """
    timestamps = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    return pd.Series(np.linspace(40, 60, n), index=timestamps)


# ---------------------------------------------------------------------------
# generate_synthetic_data
# ---------------------------------------------------------------------------
class TestGenerateSyntheticData:
    def test_returns_expected_columns(self):
        """Positive: DataFrame has timestamp, price_eur_mwh and load_mw columns.

        load_mw is included by default so the synthetic fallback is
        schema-compatible with real ENTSO-E downloads made with
        features.external.load.enabled: true.
        """
        df = generate_synthetic_data(n_hours=100)
        assert list(df.columns) == ["timestamp", "price_eur_mwh", "load_mw"]

    def test_load_excluded_when_disabled(self):
        """Positive: no load_mw column when include_load=False."""
        df = generate_synthetic_data(n_hours=100, include_load=False)
        assert list(df.columns) == ["timestamp", "price_eur_mwh"]

    def test_load_has_no_nulls_and_plausible_range(self):
        """Positive: synthetic load is complete and in a plausible MW band."""
        df = generate_synthetic_data(n_hours=5000)
        assert df["load_mw"].notna().all()
        # base 10000 ± seasonality (3000+1500) ± noise (500)
        assert df["load_mw"].min() > 4000
        assert df["load_mw"].max() < 16000

    def test_returns_expected_row_count(self):
        """Positive: number of rows matches n_hours."""
        df = generate_synthetic_data(n_hours=500)
        assert len(df) == 500

    def test_timestamps_are_hourly_utc(self):
        """Positive: timestamps are hourly-spaced and UTC-aware."""
        df = generate_synthetic_data(n_hours=10)
        assert df["timestamp"].dt.tz is not None
        diffs = df["timestamp"].diff().dropna()
        assert (diffs == pd.Timedelta(hours=1)).all()

    def test_no_null_values(self):
        """Positive: no nulls in either column."""
        df = generate_synthetic_data(n_hours=100)
        assert df["timestamp"].notna().all()
        assert df["price_eur_mwh"].notna().all()

    def test_price_range_plausible(self):
        """Positive: prices stay within a plausible band around base 50."""
        df = generate_synthetic_data(n_hours=5000)
        prices = df["price_eur_mwh"]
        # base 50 ± seasonality (10+5) ± noise (5) ± spikes (×3)
        assert prices.min() > -200
        assert prices.max() < 300

    def test_deterministic_with_seed(self):
        """Positive: same seed produces identical data."""
        df1 = generate_synthetic_data(n_hours=100, seed=42)
        df2 = generate_synthetic_data(n_hours=100, seed=42)
        pd.testing.assert_frame_equal(df1, df2)

    def test_different_seed_differs(self):
        """Positive: different seeds produce different data."""
        df1 = generate_synthetic_data(n_hours=100, seed=1)
        df2 = generate_synthetic_data(n_hours=100, seed=2)
        assert not df1["price_eur_mwh"].equals(df2["price_eur_mwh"])


# ---------------------------------------------------------------------------
# validate_schema
# ---------------------------------------------------------------------------
class TestValidateSchema:
    def test_valid_df_returns_true(self, sample_df):
        """Positive: a valid DataFrame returns True."""
        assert validate_schema(sample_df) is True

    @pytest.mark.parametrize(
        "mutator,message",
        [
            (lambda df: df.drop(columns=["timestamp"]), "timestamp"),
            (lambda df: df.drop(columns=["price_eur_mwh"]), "price_eur_mwh"),
        ],
    )
    def test_missing_column_raises(self, sample_df, mutator, message):
        """Negative: missing required column raises ValueError."""
        bad = mutator(sample_df.copy())
        with pytest.raises(ValueError, match=message):
            validate_schema(bad)

    def test_wrong_timestamp_type_raises(self, sample_df):
        """Negative: non-datetime timestamp raises ValueError."""
        bad = sample_df.copy()
        bad["timestamp"] = bad["timestamp"].astype(str)
        with pytest.raises(ValueError, match="datetime"):
            validate_schema(bad)

    def test_wrong_price_type_raises(self, sample_df):
        """Negative: non-numeric price raises ValueError."""
        bad = sample_df.copy()
        bad["price_eur_mwh"] = bad["price_eur_mwh"].astype(str)
        with pytest.raises(ValueError, match="numeric"):
            validate_schema(bad)

    def test_null_timestamp_raises(self, sample_df):
        """Negative: null timestamp raises ValueError."""
        bad = sample_df.copy()
        bad.loc[0, "timestamp"] = pd.NaT
        with pytest.raises(ValueError, match="null"):
            validate_schema(bad)

    def test_null_price_raises(self, sample_df):
        """Negative: null price raises ValueError."""
        bad = sample_df.copy()
        bad.loc[0, "price_eur_mwh"] = np.nan
        with pytest.raises(ValueError, match="null"):
            validate_schema(bad)

    def test_non_monotonic_timestamps_raise(self, sample_df):
        """Negative: unsorted timestamps raise ValueError."""
        bad = sample_df.copy()
        bad = bad.iloc[::-1].reset_index(drop=True)
        with pytest.raises(ValueError, match="monotonically"):
            validate_schema(bad)

    def test_duplicate_timestamps_raise(self, sample_df):
        """Negative: duplicate timestamps raise ValueError."""
        bad = sample_df.copy()
        bad.loc[1, "timestamp"] = bad.loc[0, "timestamp"]
        with pytest.raises(ValueError, match="duplicate"):
            validate_schema(bad)


# ---------------------------------------------------------------------------
# save_raw_data
# ---------------------------------------------------------------------------
class TestSaveRawData:
    def test_writes_csv_and_creates_dirs(self, tmp_path, sample_df):
        """Positive: writes CSV and creates parent directories."""
        out = tmp_path / "nested" / "dir" / "raw.csv"
        save_raw_data(sample_df, str(out))
        assert out.exists()
        loaded = pd.read_csv(out, parse_dates=["timestamp"])
        assert len(loaded) == len(sample_df)

    def test_logs_summary(self, tmp_path, sample_df, caplog):
        """Positive: logs summary including the saved path, rows, and SHA256."""
        out = tmp_path / "raw.csv"
        with caplog.at_level(logging.INFO, logger="src.ingestion.manifest"):
            save_raw_data(sample_df, str(out))
        assert "Saved" in caplog.text
        assert "rows" in caplog.text
        assert "SHA256" in caplog.text

    def test_sha256_matches_file(self, tmp_path, sample_df):
        """Positive: returned SHA256 matches the on-disk file hash."""
        out = tmp_path / "raw.csv"
        returned = save_raw_data(sample_df, str(out))
        expected = hashlib.sha256(Path(out).read_bytes()).hexdigest()
        assert returned == expected

    def test_logged_sha256_matches_file(self, tmp_path, sample_df, caplog):
        """Positive: logged SHA256 matches the on-disk file hash."""
        out = tmp_path / "raw.csv"
        with caplog.at_level(logging.INFO, logger="src.ingestion.manifest"):
            save_raw_data(sample_df, str(out))
        logged = next(
            record.getMessage().split("SHA256: ")[1]
            for record in caplog.records
            if record.getMessage().startswith("SHA256: ")
        )
        expected = hashlib.sha256(Path(out).read_bytes()).hexdigest()
        assert logged == expected


# ---------------------------------------------------------------------------
# download_entsoe_data
# ---------------------------------------------------------------------------
#: A one-day window: the download is year-chunked, so one chunk = one call.
DAY_START = pd.Timestamp("2024-01-01 00:00", tz="UTC")
DAY_END = pd.Timestamp("2024-01-01 23:00", tz="UTC")


class TestQueryChunks:
    TZ = "Europe/Warsaw"

    def _calls(self, start: str, end: str, **kwargs) -> list[tuple]:
        calls: list[tuple] = []

        def query(a, b):
            calls.append((a, b))
            return pd.Series([1.0], index=pd.DatetimeIndex([a]))

        query_in_year_chunks(
            query,
            pd.Timestamp(start, tz=self.TZ),
            pd.Timestamp(end, tz=self.TZ),
            self.TZ,
            "test",
            "PL",
            **kwargs,
        )
        return calls

    def test_year_chunks_split_at_new_year(self):
        """Positive: the default splits at 1 January (local)."""
        calls = self._calls("2023-06-01", "2025-02-01 23:00")
        assert [a.year for a, _ in calls] == [2023, 2024, 2025]
        assert calls[0][1] == pd.Timestamp("2024-01-01 01:00", tz=self.TZ)

    def test_month_chunks_split_at_each_month(self):
        """Positive: monthly chunks start on the first of each month."""
        calls = self._calls("2024-11-15", "2025-01-10 23:00", months_per_chunk=1)
        assert [a for a, _ in calls] == [
            pd.Timestamp("2024-11-15", tz=self.TZ),
            pd.Timestamp("2024-12-01", tz=self.TZ),
            pd.Timestamp("2025-01-01", tz=self.TZ),
        ]

    def test_chunk_length_must_divide_a_year(self):
        """Negative: chunks that do not tile a year are refused."""
        with pytest.raises(ValueError, match="divide 12"):
            self._calls("2024-01-01", "2024-02-01", months_per_chunk=5)

    @mock.patch.dict("os.environ", {"ENTSOE_API_KEY": "test-key"}, clear=False)
    @mock.patch("src.ingestion.entsoe_client.EntsoeClient")
    def test_prices_are_queried_per_month(
        self, mock_client_class, sample_config_stage2
    ):
        """Positive: no year-long price or load request is made (31 Dec, retries)."""
        client = mock_client_class.return_value

        def prices(zone, start, end):
            index = pd.date_range(start, end, freq="h", inclusive="left")
            return pd.Series(1.0, index=index)

        client.query_day_ahead_prices.side_effect = prices
        client.query_load.side_effect = prices
        download_entsoe_data(
            sample_config_stage2.data.entsoe,
            include_load=True,
            start=pd.Timestamp("2024-01-01", tz="UTC"),
            end=pd.Timestamp("2024-12-31", tz="UTC"),
        )
        spans = [
            call.kwargs["end"] - call.kwargs["start"]
            for call in client.query_day_ahead_prices.call_args_list
        ]
        assert len(spans) >= 12
        assert max(spans) <= pd.Timedelta(days=32)
        load_spans = [
            call.kwargs["end"] - call.kwargs["start"]
            for call in client.query_load.call_args_list
        ]
        assert max(load_spans) <= pd.Timedelta(days=32)


class TestDownloadEntsoeData:
    @mock.patch.dict("os.environ", {"ENTSOE_API_KEY": "test-key"}, clear=False)
    @mock.patch("src.ingestion.entsoe_client.EntsoeClient")
    def test_download_returns_dataframe(self, mock_client_class, sample_config_stage2):
        """Positive: returns a DataFrame with expected columns."""
        mock_client = mock.MagicMock()
        mock_client_class.return_value = mock_client

        timestamps = pd.date_range("2024-01-01", periods=24, freq="h", tz="UTC")
        prices = pd.Series(np.linspace(40, 60, 24), index=timestamps)
        mock_client.query_day_ahead_prices.return_value = prices
        mock_client.query_load.return_value = pd.Series(
            np.linspace(1000, 2000, 24), index=timestamps
        )

        df = download_entsoe_data(
            sample_config_stage2.data.entsoe, start=DAY_START, end=DAY_END
        )
        # include_load defaults to true, so load_mw is merged in (ingest
        # passes features.external.load.enabled)
        assert list(df.columns) == ["timestamp", "price_eur_mwh", "load_mw"]
        assert len(df) == 24
        mock_client.query_load.assert_called_once()
        assert df["load_mw"].notna().all()

    @mock.patch.dict("os.environ", {"ENTSOE_API_KEY": "test-key"}, clear=False)
    @mock.patch("src.ingestion.entsoe_client.EntsoeClient")
    def test_download_load_disabled_skips_query(
        self, mock_client_class, sample_config_stage2
    ):
        """Positive: include_load=False skips query_load and omits load_mw."""
        mock_client = mock.MagicMock()
        mock_client_class.return_value = mock_client

        timestamps = pd.date_range("2024-01-01", periods=24, freq="h", tz="UTC")
        prices = pd.Series(np.linspace(40, 60, 24), index=timestamps)
        mock_client.query_day_ahead_prices.return_value = prices

        entsoe = EntsoeConfig.model_validate(
            {"bidding_zone": "PL", "start_date": "2024-01-01"}
        )
        df = download_entsoe_data(entsoe, include_load=False)
        mock_client.query_load.assert_not_called()
        assert list(df.columns) == ["timestamp", "price_eur_mwh"]
        assert len(df) == 24

    @mock.patch.dict("os.environ", {"ENTSOE_API_KEY": "test-key"}, clear=False)
    @mock.patch("src.ingestion.entsoe_client.EntsoeClient")
    def test_download_normalizes_dataframe_load_return(
        self, mock_client_class, sample_config_stage2
    ):
        """Positive: a DataFrame return from query_load is normalized.

        Newer entsoe-py versions return a DataFrame with an "Actual Load"
        column instead of a Series; both must produce a load_mw column.
        """
        mock_client = mock.MagicMock()
        mock_client_class.return_value = mock_client

        timestamps = pd.date_range("2024-01-01", periods=24, freq="h", tz="UTC")
        prices = pd.Series(np.linspace(40, 60, 24), index=timestamps)
        load_df = pd.DataFrame(
            {"Actual Load": np.linspace(1000, 2000, 24)}, index=timestamps
        )
        mock_client.query_day_ahead_prices.return_value = prices
        mock_client.query_load.return_value = load_df

        df = download_entsoe_data(sample_config_stage2.data.entsoe)
        assert "load_mw" in df.columns
        assert len(df) == 24
        assert df["load_mw"].notna().all()

    @mock.patch.dict("os.environ", {"ENTSOE_API_KEY": "test-key"}, clear=False)
    @mock.patch("src.ingestion.entsoe_client.EntsoeClient")
    def test_download_normalizes_area_tz_to_utc(self, mock_client_class):
        """Regression: area-tz client returns become UTC timestamps.

        entsoe-py returns Europe/Warsaw indexes; the stored frame must be
        UTC so downstream validation/merges never see mixed offsets.
        """
        mock_client = mock.MagicMock()
        mock_client_class.return_value = mock_client
        idx = pd.date_range("2024-01-01", periods=24, freq="h", tz="Europe/Warsaw")
        mock_client.query_day_ahead_prices.return_value = pd.Series(
            np.linspace(40, 60, 24), index=idx
        )
        mock_client.query_load.return_value = pd.Series(
            np.linspace(1000, 2000, 24), index=idx
        )

        df = download_entsoe_data(
            EntsoeConfig.model_validate(
                {
                    "bidding_zone": "PL",
                    "start_date": "2024-01-01",
                    "end_date": "2024-01-01",
                }
            )
        )
        assert str(df["timestamp"].dt.tz) == "UTC"
        _, kwargs = mock_client.query_day_ahead_prices.call_args
        assert str(kwargs["start"].tzinfo) == "Europe/Warsaw"
        # Delivery day 2024-01-01 starts at 00:00 Warsaw == 2023-12-31 23:00 UTC.
        assert kwargs["start"].tz_convert("UTC") == pd.Timestamp(
            "2023-12-31 23:00", tz="UTC"
        )

    @mock.patch.dict("os.environ", {"ENTSOE_API_KEY": "test-key"}, clear=False)
    @mock.patch("src.ingestion.entsoe_client.EntsoeClient")
    def test_download_uses_bidding_zone_from_config(
        self, mock_client_class, sample_config_stage2
    ):
        """Positive: passes the configured bidding zone to the client."""
        mock_client = mock.MagicMock()
        mock_client_class.return_value = mock_client

        timestamps = pd.date_range("2024-01-01", periods=24, freq="h", tz="UTC")
        prices = pd.Series(np.linspace(40, 60, 24), index=timestamps)
        mock_client.query_day_ahead_prices.return_value = prices
        mock_client.query_load.return_value = pd.Series(
            np.linspace(1000, 2000, 24), index=timestamps
        )

        download_entsoe_data(
            sample_config_stage2.data.entsoe, start=DAY_START, end=DAY_END
        )
        mock_client.query_day_ahead_prices.assert_called_once()
        args, _ = mock_client.query_day_ahead_prices.call_args
        assert args[0] == "PL"

    @mock.patch.dict("os.environ", {}, clear=True)
    def test_download_falls_back_to_synthetic(self, sample_config_stage2):
        """Negative: no API key raises MissingApiKeyError (a ValueError)."""
        with pytest.raises(MissingApiKeyError, match="No ENTSO-E API key"):
            download_entsoe_data(sample_config_stage2.data.entsoe)

    def test_invalid_zone_raises_before_client_creation(self, caplog):
        """Negative: unknown zone fails via authoritative Area lookup, no client.

        ``PSE`` (the TSO name) is the regression case from production:
        config normalizes case but the ingestion gate must reject it with
        an actionable error and an ERROR log line before any network I/O.
        """
        entsoe = EntsoeConfig.model_validate(
            {"bidding_zone": "PSE", "start_date": "2024-01-01"}
        )
        with (
            mock.patch.dict("os.environ", {"ENTSOE_API_KEY": "test-key"}),
            mock.patch("src.ingestion.entsoe_client.EntsoeClient") as mock_client_class,
            caplog.at_level(logging.ERROR, logger="src.ingestion.entsoe_client"),
            pytest.raises(InvalidBiddingZoneError, match="bidding_zone.*PSE"),
        ):
            download_entsoe_data(entsoe)
        mock_client_class.assert_not_called()
        assert "Invalid bidding zone" in caplog.text

    def test_invalid_zone_fails_even_without_api_key(self):
        """Negative: zone validation runs before the API-key gate."""
        entsoe = EntsoeConfig.model_validate(
            {"bidding_zone": "XX", "start_date": "2024-01-01"}
        )
        with (
            mock.patch.dict("os.environ", {}, clear=True),
            pytest.raises(InvalidBiddingZoneError, match="bidding_zone"),
        ):
            download_entsoe_data(entsoe)

    def test_resolve_bidding_zone_normalizes_input(self):
        """Positive: the ingestion gate normalizes like the config validator."""
        assert resolve_bidding_zone(" pl ") == "PL"

    def test_missing_api_key_raises_missing_api_key_error(self, sample_config_stage2):
        """Negative: no key raises MissingApiKeyError (a ValueError)."""
        with (
            mock.patch.dict("os.environ", {}, clear=True),
            pytest.raises(MissingApiKeyError, match="No ENTSO-E API key"),
        ):
            download_entsoe_data(sample_config_stage2.data.entsoe)

    @mock.patch("src.ingestion.entsoe_client.EntsoeClient")
    def test_query_failure_is_not_a_missing_key(self, mock_client_class, caplog):
        """Negative: query errors stay plain ValueError — never MissingApiKeyError.

        Guards the synthetic-fallback gate: only a missing key may trigger
        synthetic substitution; a transient ENTSO-E failure must propagate.
        """
        mock_client = mock.MagicMock()
        mock_client_class.return_value = mock_client
        mock_client.query_day_ahead_prices.side_effect = ValueError(
            "Invalid country code."
        )
        entsoe = EntsoeConfig.model_validate(
            {"bidding_zone": "PL", "start_date": "2024-01-01"}
        )
        with mock.patch.dict("os.environ", {"ENTSOE_API_KEY": "test-key"}):
            with caplog.at_level(logging.ERROR, logger="src.ingestion.entsoe_client"):
                with pytest.raises(
                    ValueError, match="day-ahead price query failed.*PL"
                ) as exc_info:
                    download_entsoe_data(entsoe)
        assert not isinstance(exc_info.value, MissingApiKeyError)
        assert "day-ahead price query failed" in caplog.text

    def test_read_api_key_single_source_conflict(self, tmp_path, caplog):
        """Negative: both key sources set at once is a configuration error."""
        token_file = tmp_path / "token.txt"
        token_file.write_text("secret-key", encoding="utf-8")
        env = {
            "ENTSOE_API_KEY": "env-key",
            "ENTSOE_API_TOKEN_FILE": str(token_file),
        }
        with (
            mock.patch.dict("os.environ", env, clear=False),
            caplog.at_level(logging.ERROR, logger="src.ingestion.entsoe_client"),
            pytest.raises(ApiKeyConfigError, match="exactly one"),
        ):
            _read_api_key()
        assert "Both ENTSOE_API_KEY" in caplog.text

    def test_read_api_key_secret_file_source(self, tmp_path):
        """Positive: Docker secret-file source is read when it is the only one."""
        token_file = tmp_path / "token.txt"
        token_file.write_text("  file-key  ", encoding="utf-8")
        env = {"ENTSOE_API_TOKEN_FILE": str(token_file)}
        with mock.patch.dict("os.environ", env, clear=True):
            assert _read_api_key() == "file-key"

    def test_read_api_key_unreadable_secret_file(self, tmp_path):
        """Negative: an unreadable secret file is a key setup error (never silent)."""
        env = {"ENTSOE_API_TOKEN_FILE": str(tmp_path / "missing-token.txt")}
        with (
            mock.patch.dict("os.environ", env, clear=True),
            pytest.raises(
                ApiKeyConfigError, match="Unable to read ENTSOE secret file"
            ) as info,
        ):
            _read_api_key()
        assert not isinstance(info.value, MissingApiKeyError)

    @mock.patch.dict("os.environ", {"ENTSOE_API_KEY": "test-key"}, clear=False)
    @mock.patch("src.ingestion.entsoe_client.EntsoeClient")
    def test_query_failure_logs_and_reraises(self, mock_client_class, caplog):
        """Negative: client-side ValueError is logged with context and reraised."""
        mock_client = mock.MagicMock()
        mock_client_class.return_value = mock_client
        mock_client.query_day_ahead_prices.side_effect = ValueError(
            "Invalid country code."
        )
        entsoe = EntsoeConfig.model_validate(
            {"bidding_zone": "PL", "start_date": "2024-01-01"}
        )
        with (
            caplog.at_level(logging.ERROR, logger="src.ingestion.entsoe_client"),
            pytest.raises(ValueError, match="day-ahead price query failed.*PL"),
        ):
            download_entsoe_data(entsoe)
        assert "day-ahead price query failed" in caplog.text

    @mock.patch.dict("os.environ", {}, clear=True)
    def test_missing_api_key_logs_error(self, sample_config_stage2, caplog):
        """Negative: missing key emits an ERROR line before raising."""
        with (
            caplog.at_level(logging.ERROR, logger="src.ingestion.entsoe_client"),
            pytest.raises(MissingApiKeyError, match="No ENTSO-E API key"),
        ):
            download_entsoe_data(sample_config_stage2.data.entsoe)
        assert "API key missing" in caplog.text


# ---------------------------------------------------------------------------
# validate_entsoe_data
# ---------------------------------------------------------------------------
class TestValidateEntsoeData:
    def test_valid_data_passes(self, sample_df, sample_config_stage2):
        """Positive: a valid DataFrame returns True."""
        assert validate_entsoe_data(sample_df, sample_config_stage2.data) is True

    def test_missing_column_raises(self, sample_df, sample_config_stage2):
        """Negative: missing required column raises ValueError."""
        bad = sample_df.drop(columns=["price_eur_mwh"])
        with pytest.raises(ValueError, match="price_eur_mwh"):
            validate_entsoe_data(bad, sample_config_stage2.data)

    def test_naive_timestamp_raises(self, sample_df, sample_config_stage2):
        """Negative: tz-naive timestamp raises ValueError."""
        bad = sample_df.copy()
        bad["timestamp"] = bad["timestamp"].dt.tz_localize(None)
        with pytest.raises(ValueError, match="timezone"):
            validate_entsoe_data(bad, sample_config_stage2.data)

    def test_gap_detection_warns_not_raises(
        self, sample_df, sample_config_stage2, caplog
    ):
        """Negative: gap larger than max_gap_periods warns instead of raising.

        The gap-filling stage handles long gaps; validation only warns
        about them. Dropping 3 consecutive rows creates
        a 4-hour timestamp diff, which with max_gap_periods=2 is an
        unfillable gap (threshold = (2+1)*1h = 3h) and must warn.
        """
        bad = sample_df.copy()
        # Remove three consecutive rows to create a 4-hour gap
        bad = bad.drop(index=[5, 6, 7]).reset_index(drop=True)
        with caplog.at_level(logging.WARNING):
            assert validate_entsoe_data(bad, sample_config_stage2.data) is True
        assert "gap" in caplog.text.lower()
        assert "gap-filling" in caplog.text.lower()

    def test_gap_at_fillable_threshold_no_warn(
        self, sample_df, sample_config_stage2, caplog
    ):
        """Positive: a fillable gap (≤ max_gap_periods) does not warn.

        Dropping 2 consecutive rows gives a 3-hour diff, which is exactly
        the fillable boundary (max_gap_periods=2) — no warning expected.
        """
        bad = sample_df.copy().drop(index=[5, 6]).reset_index(drop=True)
        data = sample_config_stage2.data.model_copy(update={"max_gap_periods": 2})
        with caplog.at_level(logging.WARNING):
            assert validate_entsoe_data(bad, data) is True
        assert "gap" not in caplog.text.lower()

    def test_max_gap_periods_from_config(self, sample_df):
        """Positive: gap threshold is read from data.max_gap_periods."""
        data = DataConfig.model_validate(
            {
                "target_col": "price_eur_mwh",
                "train_end": "2023-12-31",
                "val_end": "2024-01-01",
                "max_gap_periods": 24,
            }
        )
        # 3-hour gap is NOT a problem when max_gap_periods=24
        bad = sample_df.copy().drop(index=[5, 6]).reset_index(drop=True)
        assert validate_entsoe_data(bad, data) is True

    @staticmethod
    def _gap_data(max_gap_periods=2):
        return DataConfig.model_validate(
            {
                "target_col": "price_eur_mwh",
                "train_end": "2023-12-31",
                "val_end": "2024-01-01",
                "max_gap_periods": max_gap_periods,
            }
        )

    def test_daily_spaced_input_warns_as_hourly_gaps(self, caplog):
        """Negative: raw data is always hourly — daily-spaced rows are gaps.

        Ingest never stores daily/weekly data (resampling happens in
        featurise), so a 24h diff is a 23-hour gap that must warn whatever
        ``temporal.resolution`` is.
        """
        timestamps = pd.date_range("2024-01-01", periods=5, freq="D", tz="UTC")
        df = pd.DataFrame(
            {"timestamp": timestamps, "price_eur_mwh": np.linspace(40, 60, 5)}
        )
        with caplog.at_level(logging.WARNING):
            assert validate_entsoe_data(df, self._gap_data()) is True
        assert "gap" in caplog.text.lower()

    def test_hour_denominated_threshold(self, sample_df, caplog):
        """Positive: max_gap_periods counts hours (5 missing hours, limit 5)."""
        bad = sample_df.copy().drop(index=[5, 6, 7, 8, 9]).reset_index(drop=True)
        with caplog.at_level(logging.WARNING):
            assert validate_entsoe_data(bad, self._gap_data(5)) is True
        assert "gap" not in caplog.text.lower()

    def test_duplicate_timestamps_raise(self, sample_df, sample_config_stage2):
        """Negative: duplicate timestamps raise ValueError."""
        bad = sample_df.copy()
        bad.loc[1, "timestamp"] = bad.loc[0, "timestamp"]
        with pytest.raises(ValueError, match="duplicate"):
            validate_entsoe_data(bad, sample_config_stage2.data)

    def test_non_numeric_load_mw_raises(self, sample_df, sample_config_stage2):
        """Negative: non-numeric load_mw column raises ValueError."""
        bad = sample_df.copy()
        bad["load_mw"] = "not-a-number"
        with pytest.raises(ValueError, match="load_mw"):
            validate_entsoe_data(bad, sample_config_stage2.data)

    def test_load_mw_with_nans_passes(self, sample_df, sample_config_stage2):
        """Positive: load_mw NaNs are allowed (gap-filling handles them)."""
        bad = sample_df.copy()
        bad["load_mw"] = 1500.0
        bad.loc[0, "load_mw"] = np.nan
        assert validate_entsoe_data(bad, sample_config_stage2.data) is True


# ---------------------------------------------------------------------------
# forward_fill_gaps
# ---------------------------------------------------------------------------
class TestForwardFillGaps:
    def test_short_gap_filled(self, entsoe_sample_df):
        """Positive: gaps up to max_gap_periods are forward-filled.

        The entsoe_sample_df fixture has two isolated 2-hour gaps (removing
        rows at indices 26 and 34 creates missing spans of 2 hours each).
        With max_gap_periods=2 those short spans are imputed, so no NaN remain.
        """
        result = forward_fill_gaps(entsoe_sample_df, max_gap_periods=2)
        assert result["price_eur_mwh"].isna().sum() == 0

    def test_long_gap_not_filled(self):
        """Negative: a gap longer than max_gap_periods remains NaN (never ffilled).

        Removing 5 consecutive rows creates a 5-hour gap
        that must stay NaN with max_gap_periods=2.
        """
        timestamps = pd.date_range("2024-01-01", periods=24, freq="h", tz="UTC")
        prices = np.linspace(40, 60, 24)
        df = pd.DataFrame({"timestamp": timestamps, "price_eur_mwh": prices})
        bad = df.drop(index=[10, 11, 12, 13, 14]).reset_index(drop=True)

        result = forward_fill_gaps(bad, max_gap_periods=2)
        # 5 consecutive missing hours remain NaN
        assert result["price_eur_mwh"].isna().sum() == 5
        # The NaN rows occupy exactly the missing window in the grid
        assert result["timestamp"].iloc[10:15].isna().sum() == 0

    def test_gap_at_threshold_is_filled(self):
        """Positive: a gap exactly equal to max_gap_periods is imputed."""
        timestamps = pd.date_range("2024-01-01", periods=24, freq="h", tz="UTC")
        prices = np.linspace(40, 60, 24)
        df = pd.DataFrame({"timestamp": timestamps, "price_eur_mwh": prices})
        # Remove 2 consecutive rows -> 2-hour gap, exactly at max_gap_periods=2
        bad = df.drop(index=[10, 11]).reset_index(drop=True)

        result = forward_fill_gaps(bad, max_gap_periods=2)
        assert result["price_eur_mwh"].isna().sum() == 0

    def test_long_gap_flagged(self, caplog):
        """Negative: gaps longer than max_gap_periods warn and are not filled."""
        timestamps = pd.date_range("2024-01-01", periods=24, freq="h", tz="UTC")
        prices = np.linspace(40, 60, 24)
        df = pd.DataFrame({"timestamp": timestamps, "price_eur_mwh": prices})
        bad = df.drop(index=[10, 11, 12, 13, 14]).reset_index(drop=True)

        with caplog.at_level(logging.WARNING):
            forward_fill_gaps(bad, max_gap_periods=2)
        assert "gap" in caplog.text.lower()


class TestReindexToGrid:
    def test_reindexes_to_complete_grid(self, entsoe_sample_df):
        """Positive: reindexes to a complete hourly grid."""
        result = reindex_to_grid(entsoe_sample_df, freq="h")
        # 72 hours total; fixture removed 2 rows -> reindexed has 72
        assert len(result) == 72
        assert result["timestamp"].is_monotonic_increasing

    def test_inserts_nan_for_missing(self, entsoe_sample_df):
        """Positive: missing hours appear as NaN rows."""
        result = reindex_to_grid(entsoe_sample_df, freq="h")
        assert result["price_eur_mwh"].isna().sum() == 2

    def test_preserves_existing_values(self, entsoe_sample_df):
        """Positive: existing values are preserved after reindexing."""
        result = reindex_to_grid(entsoe_sample_df, freq="h")
        # First row should be unchanged
        assert (
            result["price_eur_mwh"].iloc[0] == entsoe_sample_df["price_eur_mwh"].iloc[0]
        )


class TestFillGaps:
    def test_returns_stats(self, entsoe_sample_df):
        """Positive: fill_gaps returns (df, stats) with imputation info."""
        df, stats = fill_gaps(entsoe_sample_df, max_gap_periods=2)
        assert set(stats.keys()) == {
            "n_imputed",
            "n_unfilled",
            "n_unpublished",
            "max_gap_periods",
            "fill_method",
            "freq",
        }
        assert stats["n_imputed"] == 2
        assert stats["n_unfilled"] == 0
        assert stats["max_gap_periods"] == 2
        assert stats["fill_method"] == "ffill"

    def test_is_imputed_flag(self, entsoe_sample_df):
        """Positive: is_imputed marks only the imputed rows."""
        df, _ = fill_gaps(entsoe_sample_df, max_gap_periods=2)
        assert "is_imputed" in df.columns
        assert df["is_imputed"].sum() == 2
        # Real rows are not marked
        assert df.loc[~df["is_imputed"], "price_eur_mwh"].notna().all()

    def test_flag_off_when_disabled(self, entsoe_sample_df):
        """Negative: no is_imputed column when add_is_imputed_flag=False."""
        df, _ = fill_gaps(
            entsoe_sample_df, max_gap_periods=2, add_is_imputed_flag=False
        )
        assert "is_imputed" not in df.columns

    def test_interpolate_method(self):
        """Positive: interpolate method fills short gaps."""
        timestamps = pd.date_range("2024-01-01", periods=24, freq="h", tz="UTC")
        prices = np.linspace(40, 60, 24)
        df = pd.DataFrame({"timestamp": timestamps, "price_eur_mwh": prices})
        bad = df.drop(index=[10, 11]).reset_index(drop=True)

        df_filled, stats = fill_gaps(bad, max_gap_periods=2, fill_method="interpolate")
        assert stats["fill_method"] == "interpolate"
        assert df_filled["price_eur_mwh"].isna().sum() == 0
        # Linear interpolation between 11 and 12 (index 10->11/12) should be
        # reasonable; just confirm filled values are finite.
        assert df_filled["price_eur_mwh"].notna().all()

    def test_unsupported_method_raises(self):
        """Negative: unsupported fill_method raises ValueError."""
        timestamps = pd.date_range("2024-01-01", periods=24, freq="h", tz="UTC")
        prices = np.linspace(40, 60, 24)
        df = pd.DataFrame({"timestamp": timestamps, "price_eur_mwh": prices})

        with pytest.raises(ValueError, match="Unsupported fill_method"):
            fill_gaps(df, max_gap_periods=2, fill_method="extrapolate")

    def test_long_gap_unfilled_and_flagged(self):
        """Negative: long gaps stay NaN and are flagged in stats."""
        timestamps = pd.date_range("2024-01-01", periods=24, freq="h", tz="UTC")
        prices = np.linspace(40, 60, 24)
        df = pd.DataFrame({"timestamp": timestamps, "price_eur_mwh": prices})
        bad = df.drop(index=[10, 11, 12, 13, 14]).reset_index(drop=True)

        df_filled, stats = fill_gaps(bad, max_gap_periods=2)
        assert df_filled["price_eur_mwh"].isna().sum() == 5
        assert stats["n_unfilled"] == 5
        assert stats["n_imputed"] == 0
        # is_imputed False for the unfilled rows (they weren't imputed)
        assert df_filled["is_imputed"].sum() == 0

    @staticmethod
    def _late_solar_frame() -> pd.DataFrame:
        """48 hours; solar published from hour 24; a 1-hour price gap at 5."""
        timestamps = pd.date_range("2020-04-08", periods=48, freq="h", tz="UTC")
        solar = np.r_[np.full(24, np.nan), np.arange(24.0)]
        prices = np.linspace(40, 60, 48)
        prices[5] = np.nan
        return pd.DataFrame(
            {"timestamp": timestamps, "price_eur_mwh": prices, "solar_mw": solar}
        )

    def test_late_start_is_no_gap(self):
        """Positive: hours before a series' first value are left NaN, not gaps.

        The short price gap inside them is still filled.
        """
        df_filled, stats = fill_gaps(
            self._late_solar_frame(), max_gap_periods=2, late_start_cols=["solar_mw"]
        )
        assert df_filled["price_eur_mwh"].notna().all()
        assert df_filled["solar_mw"].iloc[:24].isna().all()
        assert stats["n_unfilled"] == 0
        assert stats["n_unpublished"] == 24

    def test_late_start_without_exemption_is_a_long_gap(self):
        """Negative: without ``late_start_cols`` the leading NaNs are a gap."""
        df_filled, stats = fill_gaps(self._late_solar_frame(), max_gap_periods=2)
        assert stats["n_unfilled"] == 24
        assert np.isnan(df_filled["price_eur_mwh"].iloc[5])

    def test_late_start_does_not_cover_later_gaps(self):
        """Negative: a long gap after the first value still counts."""
        frame = self._late_solar_frame()
        frame.loc[30:39, "solar_mw"] = np.nan
        _, stats = fill_gaps(frame, max_gap_periods=2, late_start_cols=["solar_mw"])
        assert stats["n_unfilled"] == 10


class TestNeverFill:
    def test_target_gap_is_left_open(self):
        """Negative: a column in ``never_fill`` keeps its 1-hour gap."""
        timestamps = pd.date_range("2024-01-01", periods=6, freq="h", tz="UTC")
        frame = pd.DataFrame(
            {
                "timestamp": timestamps,
                "price_eur_mwh": [1.0, np.nan, 3.0, 4.0, 5.0, 6.0],
                "load_mw": [1.0, np.nan, 3.0, 4.0, 5.0, 6.0],
            }
        )
        filled, _ = fill_gaps(frame, max_gap_periods=2, never_fill=["price_eur_mwh"])
        assert np.isnan(filled["price_eur_mwh"].iloc[1])
        assert filled["load_mw"].iloc[1] == 1.0

    def test_zero_gap_periods_fills_nothing(self):
        """Positive: the default 0 leaves every gap open."""
        timestamps = pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC")
        frame = pd.DataFrame({"timestamp": timestamps, "load_mw": [1.0, np.nan, 3.0]})
        filled, stats = fill_gaps(frame, max_gap_periods=0)
        assert np.isnan(filled["load_mw"].iloc[1])
        assert stats["n_imputed"] == 0


class TestUnpublishedMask:
    def test_marks_cells_before_the_first_value(self):
        """Positive: only the leading NaNs of the named column are marked."""
        frame = pd.DataFrame(
            {"a": [np.nan, np.nan, 1.0, np.nan], "b": [np.nan, 1.0, 1.0, 1.0]}
        )
        mask = unpublished_mask(frame, ["a"])
        assert mask["a"].tolist() == [True, True, False, False]
        assert not mask["b"].any()

    def test_all_nan_column_is_not_a_late_start(self):
        """Negative: a column without any value is missing, not late."""
        frame = pd.DataFrame({"a": [np.nan, np.nan]})
        assert not unpublished_mask(frame, ["a", "absent"]).any().any()


# ---------------------------------------------------------------------------
# write_manifest
# ---------------------------------------------------------------------------
class TestWriteManifest:
    def test_manifest_has_required_fields(self, tmp_path, sample_df):
        """Positive: manifest JSON has required fields."""
        write_manifest(str(tmp_path), sample_df)
        manifest_path = tmp_path / "manifest.json"
        assert manifest_path.exists()

        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)

        assert "downloaded_at" in manifest
        assert "date_range" in manifest
        assert "row_count" in manifest
        assert "sha256" in manifest

    def test_manifest_sha256_matches_file(self, tmp_path, sample_df):
        """Positive: manifest SHA256 matches the DataFrame content hash."""
        write_manifest(str(tmp_path), sample_df)
        manifest_path = tmp_path / "manifest.json"

        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)

        csv_bytes = sample_df.to_csv(index=False).encode("utf-8")
        expected_hash = hashlib.sha256(csv_bytes).hexdigest()
        assert manifest["sha256"] == expected_hash

    def test_manifest_row_count_matches(self, tmp_path, sample_df):
        """Positive: manifest row_count matches DataFrame length."""
        write_manifest(str(tmp_path), sample_df)
        manifest_path = tmp_path / "manifest.json"

        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)

        assert manifest["row_count"] == len(sample_df)

    def test_manifest_records_imputation_stats(
        self, tmp_path, sample_df, entsoe_sample_df
    ):
        """Positive: manifest records n_imputed/n_dropped when stats provided.

        The data-quality story (how many rows were fabricated by imputation)
        must be visible in the manifest, not hidden.
        """
        filled, stats = fill_gaps(entsoe_sample_df, max_gap_periods=2)
        stats["n_dropped_rows"] = 3  # simulate a drop of unfilled rows

        write_manifest(str(tmp_path), filled, imputation_stats=stats)
        manifest_path = tmp_path / "manifest.json"

        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)

        assert manifest["n_imputed_rows"] == 2
        assert manifest["n_dropped_rows"] == 3
        assert manifest["max_gap_periods"] == 2
        assert manifest["fill_method"] == "ffill"
        assert manifest["freq"] == "h"

    def test_manifest_uses_provided_sha256(self, tmp_path, sample_df):
        """Positive: provided sha256 is used verbatim in the manifest."""
        provided = "a" * 64
        write_manifest(str(tmp_path), sample_df, sha256_hash=provided)
        manifest_path = tmp_path / "manifest.json"

        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)

        assert manifest["sha256"] == provided


# ---------------------------------------------------------------------------
# main — empty-data guard
# ---------------------------------------------------------------------------
class TestMainEmptyDataGuard:
    """main() must fail fast with a clear error on empty ingestion output.

    A successful ENTSO-E download can still return zero rows (e.g. no data
    in the requested date range). Without the guard main() would proceed
    with an empty DataFrame and crash later in reindex_to_grid with an
    opaque ValueError from df["timestamp"].min() on an empty series.
    """

    @staticmethod
    def _make_cfg(tmp_path) -> PipelineConfig:
        """Build a minimal config for main() pointing at tmp_path."""
        return PipelineConfig.model_validate(
            {
                "data": {
                    "raw_path": str(tmp_path / "raw"),
                    "target_col": "price_eur_mwh",
                    "train_end": "2023-12-31",
                    "val_end": "2024-01-01",
                    "entsoe": {
                        "bidding_zone": "PL",
                        "start_date": "2024-01-01",
                    },
                },
                "model": {"type": "sklearn.dummy.DummyRegressor"},
            }
        )

    @staticmethod
    def _empty_df():
        """An empty DataFrame with the schema a download would produce."""
        return pd.DataFrame(
            {
                "timestamp": pd.Series(dtype="datetime64[ns, UTC]"),
                "price_eur_mwh": pd.Series(dtype=float),
            }
        )

    @mock.patch("src.ingestion.entsoe.download_entsoe_data")
    @mock.patch("src.ingestion.main.load_config")
    def test_main_raises_on_empty_dataframe(
        self, mock_load_config, mock_download, tmp_path
    ):
        """Negative: empty download output raises a clear ValueError."""
        mock_load_config.return_value = self._make_cfg(tmp_path)
        mock_download.return_value = self._empty_df()

        with pytest.raises(ValueError, match="empty DataFrame"):
            main()

    @mock.patch("src.ingestion.main.validate_entsoe_data")
    @mock.patch("src.ingestion.entsoe.download_entsoe_data")
    @mock.patch("src.ingestion.main.load_config")
    def test_main_raises_before_validation(
        self, mock_load_config, mock_download, mock_validate, tmp_path
    ):
        """Negative: the guard fires before any downstream stage runs.

        Validation (and everything after it) must never see the empty
        DataFrame — the guard is the first check after ingestion.
        """
        mock_load_config.return_value = self._make_cfg(tmp_path)
        mock_download.return_value = self._empty_df()

        with pytest.raises(ValueError, match="empty DataFrame"):
            main()
        mock_validate.assert_not_called()

    @mock.patch("src.ingestion.entsoe.download_entsoe_data")
    @mock.patch("src.ingestion.main.load_config")
    def test_main_proceeds_with_non_empty_data(
        self, mock_load_config, mock_download, tmp_path
    ):
        """Positive: non-empty data passes the guard and the pipeline runs.

        The full main() flow executes for real on a small synthetic frame
        (validation, reindexing, gap filling, save, manifest) — proving the
        guard does not reject valid data.
        """
        cfg = self._make_cfg(tmp_path)
        mock_load_config.return_value = cfg
        mock_download.return_value = generate_synthetic_data(
            n_hours=48, start="2024-01-01"
        )

        main()  # must not raise

        output_csv = tmp_path / "raw" / "entsoe_prices.csv"
        manifest_json = tmp_path / "raw" / "manifest.json"
        assert output_csv.exists()
        assert manifest_json.exists()

    @mock.patch("src.ingestion.entsoe.download_entsoe_data")
    @mock.patch("src.ingestion.main.load_config")
    def test_missing_target_hour_stops_ingest(
        self, mock_load_config, mock_download, tmp_path
    ):
        """Negative: a missing price hour is an error, never imputed."""
        mock_load_config.return_value = self._make_cfg(tmp_path)
        data = generate_synthetic_data(n_hours=48, start="2024-01-01")
        mock_download.return_value = data.drop(index=[10]).reset_index(drop=True)

        with pytest.raises(ValueError, match="never imputed"):
            main()
        assert not (tmp_path / "raw" / "entsoe_prices.csv").exists()


# ---------------------------------------------------------------------------
# main — native hourly grid
# ---------------------------------------------------------------------------
class TestMainResolutionGrid:
    """Ingest always stores the native hourly grid, whatever the resolution.

    Reindexing hourly ENTSO-E data onto a daily grid would keep one row per
    day and silently discard the other 23, so ``temporal.resolution=daily``
    must not change the stored grid. Aggregation to daily/weekly belongs to
    featurise step 0 (``features.resample``).
    """

    @staticmethod
    def _cfg(tmp_path, resolution):
        return PipelineConfig.model_validate(
            {
                "data": {
                    "raw_path": str(tmp_path / "raw"),
                    "target_col": "price_eur_mwh",
                    "train_end": "2023-12-31",
                    "val_end": "2024-01-01",
                    "max_gap_periods": 2,
                    "fill_method": "ffill",
                    "drop_long_gaps": True,
                    "entsoe": {"bidding_zone": "PL", "start_date": "2024-01-01"},
                },
                "temporal": {"resolution": resolution, "target_aggregation": "mean"},
                "model": {"type": "sklearn.dummy.DummyRegressor"},
            }
        )

    @pytest.mark.parametrize("resolution", ["hourly", "daily", "weekly"])
    @mock.patch("src.ingestion.entsoe.download_entsoe_data")
    @mock.patch("src.ingestion.main.load_config")
    def test_hourly_rows_kept_at_every_resolution(
        self, mock_load_config, mock_download, tmp_path, resolution
    ):
        """Positive: 14 days of hourly input -> 336 hourly rows stored."""
        timestamps = pd.date_range("2024-01-01", periods=336, freq="h", tz="UTC")
        mock_download.return_value = pd.DataFrame(
            {"timestamp": timestamps, "price_eur_mwh": np.linspace(40, 60, 336)}
        )
        mock_load_config.return_value = self._cfg(tmp_path, resolution)

        main()

        output = pd.read_csv(
            tmp_path / "raw" / "entsoe_prices.csv", parse_dates=["timestamp"]
        )
        assert len(output) == 336
        assert (output["timestamp"].diff().dropna() == pd.Timedelta(hours=1)).all()

    @mock.patch("src.ingestion.entsoe.download_entsoe_data")
    @mock.patch("src.ingestion.main.load_config")
    def test_short_hourly_gap_judged_in_hours_at_daily_resolution(
        self, mock_load_config, mock_download, tmp_path
    ):
        """Negative: a 2-hour target gap is found hourly, not hidden in a day."""
        timestamps = pd.date_range("2024-01-01", periods=48, freq="h", tz="UTC")
        df = pd.DataFrame({"timestamp": timestamps, "price_eur_mwh": 50.0})
        mock_download.return_value = df.drop(index=[10, 11]).reset_index(drop=True)
        mock_load_config.return_value = self._cfg(tmp_path, "daily")

        with pytest.raises(ValueError, match="2024-01-01 10:00Z, 2024-01-01 11:00Z"):
            main()


class TestHourlyFrame:
    """``hourly_frame`` — quarter-hourly data becomes complete-hour means."""

    def test_quarter_hours_averaged(self):
        """Positive: four quarter-hours collapse into their hourly mean."""
        ts = pd.date_range("2025-10-01", periods=8, freq="15min", tz="UTC")
        df = pd.DataFrame(
            {"timestamp": ts, "price_eur_mwh": [1.0, 2.0, 3.0, 4.0, 5, 5, 5, 5]}
        )
        out = hourly_frame(df)
        assert list(out["timestamp"]) == [ts[0], ts[4]]
        assert list(out["price_eur_mwh"]) == pytest.approx([2.5, 5.0])

    def test_partial_hour_is_missing(self):
        """Negative: a partly published hour is not a mean of its quarters."""
        ts = pd.date_range("2025-10-01", periods=6, freq="15min", tz="UTC")
        df = pd.DataFrame({"timestamp": ts, "price_eur_mwh": np.arange(6.0)})
        out = hourly_frame(df)
        assert list(out["timestamp"]) == [ts[0]]

    def test_hourly_values_unchanged(self, sample_df):
        """Positive: hourly data keeps every value."""
        out = hourly_frame(sample_df[["timestamp", "price_eur_mwh"]])
        pd.testing.assert_series_equal(
            out["price_eur_mwh"].reset_index(drop=True),
            sample_df["price_eur_mwh"].reset_index(drop=True),
            check_names=False,
        )

    def test_mixed_resolution_tail(self):
        """Positive: hourly history + quarter-hour tail -> one row per hour."""
        hourly = pd.date_range("2025-09-30 22:00", periods=2, freq="h", tz="UTC")
        quarter = pd.date_range("2025-10-01", periods=4, freq="15min", tz="UTC")
        df = pd.DataFrame(
            {
                "timestamp": hourly.append(quarter),
                "price_eur_mwh": [10.0, 20.0, 1.0, 2.0, 3.0, 4.0],
            }
        )
        out = hourly_frame(df)
        assert len(out) == 3
        assert out["price_eur_mwh"].iloc[-1] == pytest.approx(2.5)


class TestPlausibility:
    """Plausibility checks in ``validate_entsoe_data``."""

    def test_custom_target_col_validated(self, sample_df, sample_config_stage2):
        """Positive: the configured target column name is honoured."""
        data = sample_config_stage2.data.model_copy(update={"target_col": "px"})
        df = sample_df.rename(columns={"price_eur_mwh": "px"})
        assert validate_entsoe_data(df, data) is True

    def test_custom_target_col_missing_raises(self, sample_df, sample_config_stage2):
        """Negative: a missing configured target column fails."""
        data = sample_config_stage2.data.model_copy(update={"target_col": "px"})
        with pytest.raises(ValueError, match="px"):
            validate_entsoe_data(sample_df, data)

    @pytest.mark.parametrize("price", [-600.0, 6000.0])
    def test_extreme_prices_pass(self, sample_df, sample_config_stage2, price):
        """Positive: prices are not range-checked (SDAC limits move)."""
        df = sample_df.copy()
        df.loc[3, "price_eur_mwh"] = price
        assert validate_entsoe_data(df, sample_config_stage2.data) is True

    @pytest.mark.parametrize("col", ["load_mw", "wind_mw"])
    def test_negative_physical_quantity_raises(
        self, sample_df, sample_config_stage2, col
    ):
        """Negative: load / generation can never be negative."""
        df = sample_df.copy()
        df[col] = 100.0
        df.loc[2, col] = -1.0
        with pytest.raises(ValueError, match=col):
            validate_entsoe_data(df, sample_config_stage2.data)

    def test_non_numeric_generation_raises(self, sample_df, sample_config_stage2):
        """Negative: generation columns must be numeric, like load_mw."""
        df = sample_df.copy()
        df["coal_mw"] = "lots"
        with pytest.raises(ValueError, match="coal_mw"):
            validate_entsoe_data(df, sample_config_stage2.data)


# ---------------------------------------------------------------------------
# main — manifest hash provenance
# ---------------------------------------------------------------------------
class TestMainHashProvenance:
    """main() must persist the on-disk SHA256 in the manifest.

    save_raw_data returns the SHA256 of the on-disk CSV and main() passes it
    to write_manifest, so the manifest and the logged summary come from the
    same source. Each link is also tested in isolation
    (test_sha256_matches_file, test_logged_sha256_matches_file,
    test_manifest_uses_provided_sha256); this class verifies the full
    provenance chain end-to-end through main(), which is what automation
    needs to verify the printed hash against the manifest.
    """

    @mock.patch("src.ingestion.entsoe.download_entsoe_data")
    @mock.patch("src.ingestion.main.load_config")
    def test_main_manifest_sha256_matches_saved_csv_and_log(
        self, mock_load_config, mock_download, tmp_path, caplog
    ):
        """Positive: manifest sha256 == on-disk CSV hash == logged hash.

        Runs the full main() flow for real (save + manifest) and closes the
        provenance loop: the hash recorded in manifest.json must equal the
        SHA256 of the actual on-disk entsoe_prices.csv bytes, and the SHA256
        logged by save_raw_data must be the same value.
        """
        mock_load_config.return_value = PipelineConfig.model_validate(
            {
                "data": {
                    "raw_path": str(tmp_path / "raw"),
                    "target_col": "price_eur_mwh",
                    "train_end": "2023-12-31",
                    "val_end": "2024-01-01",
                    "max_gap_periods": 2,
                    "fill_method": "ffill",
                    "drop_long_gaps": True,
                    "entsoe": {
                        "bidding_zone": "PL",
                        "start_date": "2024-01-01",
                    },
                },
                "model": {"type": "sklearn.dummy.DummyRegressor"},
            }
        )
        mock_download.return_value = generate_synthetic_data(
            n_hours=48, start="2024-01-01"
        )

        with caplog.at_level(logging.INFO, logger="src.ingestion.main"):
            main()

        output_csv = tmp_path / "raw" / "entsoe_prices.csv"
        manifest_json = tmp_path / "raw" / "manifest.json"
        assert output_csv.exists()
        assert manifest_json.exists()

        with open(manifest_json, encoding="utf-8") as f:
            manifest = json.load(f)

        # Link 1: manifest hash matches the actual on-disk file bytes
        on_disk_hash = hashlib.sha256(output_csv.read_bytes()).hexdigest()
        assert manifest["sha256"] == on_disk_hash

        # Link 2: the hash logged by save_raw_data is the same value (the
        # last save is the raw CSV; the price cache is written before it)
        logged = [
            record.getMessage().split("SHA256: ")[1]
            for record in caplog.records
            if record.getMessage().startswith("SHA256: ")
        ][-1]
        assert logged == manifest["sha256"]
