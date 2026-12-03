"""Integration tests — raw CSV → featurise flow.

Exercises the interaction between the ingestion and features packages
using temporary files and in-memory config (no real data or params.yaml).
"""

from unittest import mock

import pandas as pd

from src.features.calendar import (
    _get_holiday_dates,
    add_calendar_features,
    add_holiday_features,
    add_holiday_proximity_features,
)
from src.features.lags import add_lag_features, add_rolling_features
from src.features.main import (
    load_raw_data,
    save_reference_data,
    train_val_test_split,
)
from src.ingestion.entsoe import download_entsoe_data, generate_synthetic_data
from src.ingestion.manifest import save_raw_data
from src.ingestion.validation import validate_schema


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
        loaded = loaded.sort_values("timestamp").reset_index(drop=True)

        if sample_config.features.calendar.basic.enabled:
            holidays = _get_holiday_dates(loaded)
            loaded = add_calendar_features(loaded, holidays)

        if sample_config.features.target.lag.enabled:
            periods = sample_config.features.target.lag.periods
            loaded = add_lag_features(loaded, sample_config.data.target_col, periods)

        loaded = loaded.dropna().reset_index(drop=True)

        train, val, test = train_val_test_split(loaded, sample_config.data)

        reference = tmp_path / "reference" / "reference.parquet"
        save_reference_data(train, str(reference))

        # --- Assertions ---
        # Featurise materialises the superset + a select-agnostic
        # reference split; no concatenated features.parquet is written.
        assert reference.exists()

        features = loaded
        assert len(features) == len(train) + len(val) + len(test)
        assert "hour" in features.columns
        assert "lag_1h" in features.columns
        assert features["price_eur_mwh"].notna().all()

        ref = pd.read_parquet(reference)
        assert len(ref) == len(train)

    def test_lag_rows_dropped_before_split(self, tmp_path, sample_config):
        """Positive: NaN rows from lag creation are dropped before splitting."""
        df = generate_synthetic_data(n_hours=50, seed=1)
        raw_path = tmp_path / "raw.csv"
        save_raw_data(df, str(raw_path))

        loaded = (
            load_raw_data(str(raw_path)).sort_values("timestamp").reset_index(drop=True)
        )
        holidays = _get_holiday_dates(loaded)
        loaded = add_calendar_features(loaded, holidays)
        loaded = add_lag_features(loaded, sample_config.data.target_col, [1, 2, 24])
        loaded = loaded.dropna().reset_index(drop=True)

        # First 24 rows dropped due to lag_24h NaN
        assert len(loaded) == len(df) - 24


class TestEntsoeToFeaturise:
    @mock.patch.dict("os.environ", {"ENTSOE_API_KEY": "test-key"}, clear=False)
    @mock.patch("src.ingestion.entsoe.EntsoeClient")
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
        loaded = loaded.sort_values("timestamp").reset_index(drop=True)

        calendar = cfg.features.calendar
        holidays = _get_holiday_dates(loaded)
        if calendar.basic.enabled:
            loaded = add_calendar_features(loaded, holidays)
        if calendar.holiday_adjacent.enabled:
            loaded = add_holiday_proximity_features(loaded, holidays)

        target = cfg.features.target
        if target.lag.enabled:
            loaded = add_lag_features(loaded, cfg.data.target_col, target.lag.periods)
        if target.rolling.enabled:
            loaded = add_rolling_features(
                loaded, cfg.data.target_col, target.rolling.windows
            )

        loaded = loaded.dropna().reset_index(drop=True)

        train, val, test = train_val_test_split(loaded, cfg.data)

        reference = tmp_path / "reference" / "reference.parquet"
        save_reference_data(train, str(reference))

        assert reference.exists()
        features = loaded
        assert "is_holiday" in features.columns
        assert "days_to_next_holiday" in features.columns
        assert "days_since_last_holiday" in features.columns
        assert "lag_1h" in features.columns
        assert "rolling_mean_24h" in features.columns
        # load_mw survives the full ingest → featurise flow as a feature
        assert "load_mw" in features.columns
        assert features["load_mw"].notna().all()

    def test_holiday_features_in_processed_data(self, tmp_path, sample_config_stage2):
        """Positive: holiday features are present in featurised output."""
        timestamps = pd.date_range("2024-04-28", periods=72, freq="h", tz="UTC")
        prices = [50.0 + i % 10 for i in range(72)]
        df = pd.DataFrame({"timestamp": timestamps, "price_eur_mwh": prices})

        raw_path = tmp_path / "raw" / "entsoe_prices.csv"
        save_raw_data(df, str(raw_path))

        loaded = load_raw_data(str(raw_path))
        holidays = _get_holiday_dates(loaded)
        loaded = add_holiday_features(loaded, holidays)
        loaded = add_holiday_proximity_features(loaded, holidays)

        assert "is_holiday" in loaded.columns
        assert "days_to_next_holiday" in loaded.columns
        assert "days_since_last_holiday" in loaded.columns


class TestDailyFromHourly:
    """ingest main() -> featurise main() at daily resolution (real stages).

    Ingest keeps every hourly row and featurise aggregates, so the daily
    target is the mean of the day's 24 hours, never a single hour's price.
    """

    def test_daily_target_is_mean_of_24_hours(self, tmp_path):
        """Positive: superset daily price == mean of the 24 hourly prices."""
        import numpy as np

        from src.common.superset import superset_paths
        from src.config.models import PipelineConfig
        from src.features import main as featurise_mod
        from src.ingestion import main as ingest_mod

        hours = pd.date_range("2024-01-01", periods=10 * 24, freq="h", tz="UTC")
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
                "features": {"target": {"lag": {"enabled": True, "periods": [1]}}},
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
        assert "lag_1d" in superset.columns
