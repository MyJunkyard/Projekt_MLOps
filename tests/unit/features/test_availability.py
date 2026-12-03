"""Unit tests for the availability-alignment mechanism.

Covers ``features.main.align_availability`` (pure helper), the external
leaves in ``build_features`` (``features.external.*``: gating, schema
metadata, raw-column removal, dropping raw columns of disabled leaves), the
no-leakage contract across splits, and the external leaf config.
"""

import numpy as np
import pandas as pd
import pytest

from src.config.models import PipelineConfig
from src.features.main import align_availability, build_features, train_val_test_split


def _hourly_frame(n=300, start="2023-06-01", with_load=True):
    """Deterministic hourly frame with target + raw external column."""
    timestamps = pd.date_range(start=start, periods=n, freq="h", tz="UTC")
    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "price_eur_mwh": np.linspace(40.0, 60.0, num=n),
        }
    )
    if with_load:
        df["load_mw"] = np.linspace(9000.0, 11000.0, num=n)
    return df


def _config(**features_overrides) -> PipelineConfig:
    """Minimal config with target lags/rollings and external load enabled."""
    features = {
        "target": {
            "lag": {"enabled": True, "periods": [1, 24]},
            "rolling": {"enabled": True, "windows": [24]},
        },
        "external": {"load": {"enabled": True, "availability_lag_hours": 1}},
    }
    features.update(features_overrides)
    return PipelineConfig.model_validate(
        {
            "data": {
                "target_col": "price_eur_mwh",
                "train_end": "2023-06-05",
                "val_end": "2023-06-08",
            },
            "features": features,
            "model": {"type": "sklearn.dummy.DummyRegressor"},
        }
    )


class TestAlignAvailability:
    def test_shifted_values_correct(self):
        """Positive: lagged value at row N equals raw value at row N−L."""
        df = _hourly_frame(n=10)
        result = align_availability(df, "load_mw", 1)
        assert result["load_mw_lag1h"].iloc[1] == pytest.approx(
            df["load_mw"].iloc[0]
        )
        assert result["load_mw_lag1h"].iloc[5] == pytest.approx(
            df["load_mw"].iloc[4]
        )

    def test_raw_column_dropped(self):
        """Positive (leakage guard): the raw column does not survive."""
        result = align_availability(_hourly_frame(), "load_mw", 1)
        assert "load_mw" not in result.columns
        assert "load_mw_lag1h" in result.columns

    def test_first_rows_nan(self):
        result = align_availability(_hourly_frame(), "load_mw", 2)
        assert pd.isna(result["load_mw_lag2h"].iloc[0])
        assert pd.isna(result["load_mw_lag2h"].iloc[1])
        assert result["load_mw_lag2h"].notna().iloc[2]

    def test_zero_lag_raises(self):
        with pytest.raises(ValueError, match=">= 1"):
            align_availability(_hourly_frame(), "load_mw", 0)


class TestBuildFeaturesAvailability:
    def test_lag_column_present_raw_removed(self, sample_config):
        """Positive: build_features replaces raw externals with lags."""
        sample_config.features.external.load.enabled = True
        df = _hourly_frame(n=400)
        result, schema = build_features(
            df, sample_config.features, sample_config.data.target_col
        )
        assert "load_mw" not in result.columns
        assert "load_mw_lag1h" in result.columns
        # Schema metadata: family external.load, observed, lag recorded
        assert schema.select(family="external.load") == ["load_mw_lag1h"]
        spec = schema.columns["load_mw_lag1h"]
        assert spec.availability == "observed"
        assert spec.availability_lag_hours == 1
        assert spec.derived_from == ["load_mw"]

    def test_custom_lag_hours_honored(self, sample_config):
        sample_config.features.external.load.enabled = True
        sample_config.features.external.load.availability_lag_hours = 3
        df = _hourly_frame(n=400)
        result, schema = build_features(
            df, sample_config.features, sample_config.data.target_col
        )
        assert "load_mw_lag3h" in result.columns
        assert schema.columns["load_mw_lag3h"].availability_lag_hours == 3

    def test_raw_column_of_disabled_leaf_dropped(self, sample_config):
        """Positive (leakage guard): a disabled leaf's raw column is dropped."""
        assert sample_config.features.external.load.enabled is False
        result, schema = build_features(
            _hourly_frame(n=400),
            sample_config.features,
            sample_config.data.target_col,
        )
        assert not {"load_mw", "load_mw_lag1h"} & set(result.columns)
        assert not schema.select(family="external.load")

    def test_unconfigured_source_of_enabled_leaf_dropped(self, sample_config):
        """Positive: a raw source outside ``sources`` never becomes a feature."""
        sample_config.features.external.generation.enabled = True
        sample_config.features.external.generation.sources = ["wind"]
        df = _hourly_frame(n=400, with_load=False)
        df["wind_mw"] = 1.0
        df["nuclear_mw"] = 2.0
        result, schema = build_features(
            df, sample_config.features, sample_config.data.target_col
        )
        assert schema.select(family="external.generation") == ["wind_mw_lag1h"]
        assert not {"nuclear_mw", "nuclear_mw_lag1h"} & set(result.columns)

    def test_enabled_leaf_without_raw_column_raises(self, sample_config):
        """Negative: an enabled leaf whose raw column was not ingested fails."""
        sample_config.features.external.load.enabled = True
        with pytest.raises(ValueError, match="external.load"):
            build_features(
                _hourly_frame(n=400, with_load=False),
                sample_config.features,
                sample_config.data.target_col,
            )

    def test_unknown_raw_column_raises(self, sample_config):
        """Negative: a column outside the ingest contract fails fast."""
        df = _hourly_frame(n=400)
        df["mystery_mw"] = 0.0
        with pytest.raises(ValueError, match="mystery_mw"):
            build_features(
                df, sample_config.features, sample_config.data.target_col
            )

    def test_no_nan_lag_after_dropna(self, sample_config):
        """Positive: the shift's leading NaNs are removed pre-split."""
        sample_config.features.external.load.enabled = True
        result, _ = build_features(
            _hourly_frame(n=400),
            sample_config.features,
            sample_config.data.target_col,
        )
        assert result["load_mw_lag1h"].notna().all()

    def test_no_leakage_across_splits(self):
        """Regression: first val/test rows carry pre-split actuals."""
        cfg = _config()
        raw = _hourly_frame(n=400)
        raw_by_ts = raw.set_index("timestamp")["load_mw"]
        featured, _ = build_features(raw, cfg.features, cfg.data.target_col)
        _, val, test = train_val_test_split(featured, cfg.data)
        # load_mw_lag1h(t) must equal the RAW load_mw one hour before t —
        # including at split boundaries where a per-split computation
        # would have produced NaN or a leaked current-hour value.
        for split in (val, test):
            first_ts = split["timestamp"].iloc[0]
            assert split["load_mw_lag1h"].iloc[0] == pytest.approx(
                raw_by_ts[first_ts - pd.Timedelta(hours=1)]
            )


class TestExternalLeafConfig:
    @staticmethod
    def _validate(features):
        return PipelineConfig.model_validate(
            {
                "data": {
                    "target_col": "price_eur_mwh",
                    "train_end": "2023-12-31",
                    "val_end": "2024-01-01",
                },
                "features": features,
                "model": {"type": "sklearn.dummy.DummyRegressor"},
            }
        )

    def test_zero_lag_rejected(self):
        """Negative: a publication lag must be at least one hour."""
        with pytest.raises(ValueError):
            self._validate({"external": {"load": {"availability_lag_hours": 0}}})

    def test_unknown_source_rejected(self):
        """Negative: a typo in generation sources fails at load."""
        with pytest.raises(ValueError):
            self._validate({"external": {"generation": {"sources": ["wnd"]}}})

    def test_raw_columns_follow_config(self):
        """Positive: each leaf names exactly its configured raw columns."""
        cfg = self._validate(
            {
                "external": {
                    "generation": {"enabled": True, "sources": ["wind", "solar"]},
                    "cross_border": {"neighbours": ["CZ"]},
                }
            }
        )
        external = cfg.features.external
        assert external.load.raw_columns() == ["load_mw"]
        assert external.generation.raw_columns() == ["solar_mw", "wind_mw"]
        assert external.cross_border.raw_columns() == ["flow_cz_mw"]

    def test_legacy_availability_lags_rejected_with_hint(self):
        """Negative: the old per-column dict points to the external leaves."""
        with pytest.raises(ValueError, match="availability_lag_hours"):
            self._validate({"availability_lags": {"load_mw": 1}})
