"""Integration tests — raw CSV → featurise flow.

Exercises the interaction between the ingestion and features packages
using temporary files and in-memory config (no real data or params.yaml).
"""

from unittest import mock

import pandas as pd

from src.features.build import build_features
from src.features.calendar import (
    add_holiday_features,
    add_holiday_proximity_features,
    holiday_dates,
)
from src.features.main import save_reference_data, train_split
from src.features.raw import load_raw_data
from src.ingestion.entsoe import download_entsoe_data
from src.ingestion.manifest import save_raw_data
from src.ingestion.synthetic import generate_synthetic_data
from src.ingestion.validation import validate_schema

#: Market timezone of the PL bidding zone.
TZ = "Europe/Warsaw"


class TestIngestToFeaturise:
    def test_full_ingest_featurise_flow(self, tmp_path, sample_config):
        """Positive: generate, validate, save, load, featurise, split, save."""
        # --- Ingest stage ---
        df = generate_synthetic_data(n_hours=200, seed=7)
        validate_schema(df)

        raw_path = tmp_path / "raw" / "synthetic.csv"
        save_raw_data(df, str(raw_path))

        # --- Featurise stage ---
        loaded = load_raw_data(str(raw_path))
        features, _ = build_features(
            loaded, sample_config.features, sample_config.data.target_col,
            tz=TZ,
        )

        train = train_split(features, sample_config.data)

        reference = tmp_path / "reference" / "reference.parquet"
        save_reference_data(train, str(reference))

        # --- Assertions ---
        # Featurise materialises the superset + a select-agnostic
        # reference split; no concatenated features.parquet is written.
        assert reference.exists()

        assert 0 < len(train) <= len(features)
        assert "hour" in features.columns
        assert "price_eur_mwh_recent_0h" in features.columns
        assert features["price_eur_mwh"].notna().all()

        ref = pd.read_parquet(reference)
        assert len(ref) == len(train)

    def test_warmup_rows_dropped_before_split(self, tmp_path, sample_config):
        """Positive: rows without a known day before them are dropped."""
        df = generate_synthetic_data(n_hours=96, seed=1)
        raw_path = tmp_path / "raw.csv"
        save_raw_data(df, str(raw_path))

        loaded = load_raw_data(str(raw_path))
        features, _ = build_features(
            loaded, sample_config.features, sample_config.data.target_col,
            tz=TZ,
        )
        first_day = features["delivery_date"].min()
        assert first_day > loaded["timestamp"].min().tz_localize(None).normalize()
        assert not features.isna().any().any()


class TestEntsoeToFeaturise:
    @mock.patch.dict("os.environ", {"ENTSOE_API_KEY": "test-key"}, clear=False)
    @mock.patch("src.ingestion.entsoe_client.EntsoeClient")
    def test_full_entsoe_featurise_flow(
        self, mock_client_class, tmp_path, sample_config_stage2
    ):
        """Positive: ENTSO-E download to featurise with holiday and lag columns."""
        mock_client = mock.MagicMock()
        mock_client_class.return_value = mock_client

        timestamps = pd.date_range("2020-01-01", periods=200, freq="h", tz="UTC")
        prices = pd.Series([50.0 + i % 10 for i in range(200)], index=timestamps)
        mock_client.query_day_ahead_prices.return_value = prices
        mock_client.query_load.return_value = pd.Series(
            [1000.0 + i for i in range(200)], index=timestamps
        )

        cfg = sample_config_stage2
        cfg.data.train_end = "2020-01-05"
        cfg.data.val_end = "2020-01-08"

        df = download_entsoe_data(cfg.data.entsoe)
        assert "timestamp" in df.columns
        assert "price_eur_mwh" in df.columns
        # include_load defaults to true: the fetched load is merged as
        # load_mw
        assert "load_mw" in df.columns
        assert len(df) == 200

        raw_path = tmp_path / "raw" / "entsoe_prices.csv"
        save_raw_data(df, str(raw_path))

        loaded = load_raw_data(str(raw_path))
        features, _ = build_features(loaded, cfg.features, cfg.data.target_col, tz=TZ)

        train = train_split(features, cfg.data)

        reference = tmp_path / "reference" / "reference.parquet"
        save_reference_data(train, str(reference))

        assert reference.exists()
        assert "is_holiday" in features.columns
        assert "days_to_next_holiday" in features.columns
        assert "days_since_last_holiday" in features.columns
        assert "price_eur_mwh_recent_0h" in features.columns
        assert "price_eur_mwh_rolling_mean_24h" in features.columns
        # The raw load of a disabled external leaf never reaches the features.
        assert "load_mw" not in features.columns

    def test_holiday_features_in_processed_data(self, tmp_path, sample_config_stage2):
        """Positive: holiday features are present in featurised output."""
        timestamps = pd.date_range("2024-04-28", periods=72, freq="h", tz="UTC")
        prices = [50.0 + i % 10 for i in range(72)]
        df = pd.DataFrame({"timestamp": timestamps, "price_eur_mwh": prices})

        raw_path = tmp_path / "raw" / "entsoe_prices.csv"
        save_raw_data(df, str(raw_path))

        loaded = load_raw_data(str(raw_path))
        holidays = holiday_dates(loaded)
        loaded = add_holiday_features(loaded, holidays)
        loaded = add_holiday_proximity_features(loaded, holidays)

        assert "is_holiday" in loaded.columns
        assert "days_to_next_holiday" in loaded.columns
        assert "days_since_last_holiday" in loaded.columns


class TestDailyFromHourly:
    """ingest main() -> featurise main() at daily resolution (real stages).

    Ingest keeps every hourly row and featurise aggregates, so the daily
    target is the mean of the delivery day's 24 local hours, never a single
    hour's price.
    """

    def test_daily_target_is_mean_of_24_hours(self, tmp_path):
        """Positive: superset daily price == mean of the 24 hourly prices."""
        import numpy as np

        from src.common.superset import superset_paths
        from src.config.models import PipelineConfig
        from src.features import main as featurise_mod
        from src.ingestion import main as ingest_mod

        # Local delivery days 2024-01-01..10 start at 23:00 UTC (winter).
        hours = pd.date_range(
            "2023-12-31 23:00", periods=10 * 24, freq="h", tz="UTC"
        )
        hourly = pd.DataFrame(
            {"timestamp": hours, "price_eur_mwh": np.arange(len(hours), dtype=float)}
        )
        cfg = PipelineConfig.model_validate(
            {
                "data": {
                    "raw_path": str(tmp_path / "raw") + "/",
                    "superset_dir": str(tmp_path / "superset") + "/",
                    "reference_path": str(tmp_path / "ref" / "reference.parquet"),
                    "target_col": "price_eur_mwh",
                    "train_end": "2024-01-05",
                    "val_end": "2024-01-08",
                    "entsoe": {"start_date": "2024-01-01"},
                },
                "temporal": {"resolution": "daily", "target_aggregation": "mean"},
                "features": {"target": {"recent": {"enabled": True, "hours": [0]}}},
                "model": {"type": "sklearn.dummy.DummyRegressor"},
            }
        )
        with (
            mock.patch.object(ingest_mod, "load_config", return_value=cfg),
            mock.patch(
                "src.ingestion.entsoe.download_entsoe_data", return_value=hourly
            ),
        ):
            ingest_mod.main()
        raw = pd.read_csv(tmp_path / "raw" / "entsoe_prices.csv")
        assert len(raw) == 240  # every hourly row stored

        with mock.patch.object(featurise_mod, "load_config", return_value=cfg):
            featurise_mod.main()
        superset = pd.read_parquet(superset_paths(cfg).parquet)
        assert len(superset) == 10
        expected = [np.arange(d * 24, (d + 1) * 24).mean() for d in range(10)]
        assert list(superset["price_eur_mwh"]) == expected
        assert "price_eur_mwh_recent_0h" in superset.columns
