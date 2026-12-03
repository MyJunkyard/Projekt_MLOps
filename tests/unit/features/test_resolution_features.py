"""Resolution-aware feature construction.

At daily/weekly resolution every name suffix must encode the resolution
(``lag_1d``, ``rolling_mean_7d``, ``load_mw_lag1d``), availability lags
configured in hours must convert to native periods (rounded up), and the
calendar leaves must emit their own family and drop columns that carry no
information at the resolution.
"""

import numpy as np
import pandas as pd
import pytest

from src.config.models import PipelineConfig
from src.features.main import availability_lag_periods, build_features


def _hourly(n_days=40, start="2024-01-01"):
    """Hourly raw frame (target + load), as ingest always stores it."""
    ts = pd.date_range(start, periods=n_days * 24, freq="h", tz="UTC")
    return pd.DataFrame(
        {
            "timestamp": ts,
            "price_eur_mwh": np.arange(len(ts), dtype=float),
            "load_mw": np.full(len(ts), 1000.0),
        }
    )


def _cfg(resolution, **features):
    base = {
        "target": {
            "lag": {"enabled": True, "periods": [1, 7]},
            "rolling": {"enabled": True, "windows": [7]},
        },
        "external": {"load": {"enabled": True, "availability_lag_hours": 1}},
    }
    base.update(features)
    return PipelineConfig.model_validate(
        {
            "data": {
                "target_col": "price_eur_mwh",
                "train_end": "2024-01-20",
                "val_end": "2024-01-30",
            },
            "temporal": {"resolution": resolution},
            "features": base,
            "model": {"type": "sklearn.dummy.DummyRegressor"},
        }
    )


def _build(cfg, df=None):
    return build_features(
        _hourly() if df is None else df,
        cfg.features,
        cfg.data.target_col,
        temporal=cfg.temporal,
        drop_na=False,
    )


class TestResolutionSuffix:
    """Lag / rolling / availability names carry the resolution suffix."""

    @pytest.mark.parametrize(
        ("resolution", "suffix"), [("hourly", "h"), ("daily", "d"), ("weekly", "w")]
    )
    def test_suffixes(self, resolution, suffix):
        """Positive: names encode the resolution of their periods."""
        df, schema = _build(_cfg(resolution))
        for name in (f"lag_1{suffix}", f"lag_7{suffix}", f"rolling_mean_7{suffix}"):
            assert name in df.columns
            assert name in schema.feature_names()
        assert f"load_mw_lag1{suffix}" in df.columns

    def test_daily_has_no_hourly_names(self):
        """Negative: a daily superset never carries ``...h`` lag names."""
        df, _ = _build(_cfg("daily"))
        assert not [c for c in df.columns if c.startswith("lag_") and c.endswith("h")]

    def test_daily_lag_is_one_day(self):
        """Positive: lag_1d of day D equals the daily mean of day D-1."""
        df, _ = _build(_cfg("daily"))
        assert df["lag_1d"].iloc[5] == pytest.approx(df["price_eur_mwh"].iloc[4])


class TestResolutionAwareLagSteps:
    """``availability_lag_hours`` -> native periods (ceil)."""

    @pytest.mark.parametrize(
        ("hours", "resolution", "periods"),
        [(1, "hourly", 1), (3, "hourly", 3), (1, "daily", 1), (25, "daily", 2),
         (1, "weekly", 1), (169, "weekly", 2)],
    )
    def test_conversion(self, hours, resolution, periods):
        """Positive: a lag of h hours is ceil(h / hours_per_period) periods."""
        assert availability_lag_periods(hours, resolution) == periods

    def test_schema_records_effective_hours(self):
        """Positive: the schema records the lag actually applied, in hours."""
        _, schema = _build(_cfg("daily"))
        spec = schema.columns["load_mw_lag1d"]
        assert spec.availability_lag_hours == 24
        assert spec.family == "external.load"

    def test_hourly_unchanged(self):
        """Negative: hourly output keeps the historical ``_lag1h`` / 1 hour."""
        _, schema = _build(_cfg("hourly"))
        assert schema.columns["load_mw_lag1h"].availability_lag_hours == 1


class TestCalendarLeaves:
    """Each calendar leaf emits exactly its own family."""

    def test_basic_only(self):
        """Positive: calendar.basic alone emits no holiday distances."""
        cfg = _cfg("hourly", calendar={"basic": {"enabled": True}})
        _, schema = _build(cfg)
        assert sorted(schema.select(family="calendar.basic")) == [
            "day_of_week",
            "hour",
            "is_holiday",
            "is_workday",
            "month",
            "week_of_year",
        ]
        assert not schema.select(family="calendar.holiday_adjacent")

    def test_holiday_adjacent_only(self):
        """Positive: calendar.holiday_adjacent alone emits only its columns."""
        cfg = _cfg("hourly", calendar={"holiday_adjacent": {"enabled": True}})
        _, schema = _build(cfg)
        assert not schema.select(family="calendar.basic")
        assert sorted(schema.select(family="calendar.holiday_adjacent")) == [
            "days_since_last_holiday",
            "days_to_next_holiday",
            "is_long_weekend",
        ]
        assert schema.columns["is_long_weekend"].availability == "known_future"

    def test_weekly_drops_constant_columns(self):
        """Negative: weekly bins start on Monday -> no dow/workday/hour."""
        cfg = _cfg("weekly", calendar={"basic": {"enabled": True}})
        df, _ = _build(cfg)
        for name in ("hour", "day_of_week", "is_workday"):
            assert name not in df.columns
        assert "month" in df.columns

    def test_weekly_drops_long_weekend(self):
        """Negative: a Monday-labelled week bin has no long-weekend meaning."""
        cfg = _cfg("weekly", calendar={"holiday_adjacent": {"enabled": True}})
        df, schema = _build(cfg)
        assert "is_long_weekend" not in df.columns
        assert "is_long_weekend" not in schema.columns
        assert "days_to_next_holiday" in df.columns

    def test_daily_keeps_long_weekend(self):
        """Positive: at daily resolution each day carries its own flag."""
        cfg = _cfg("daily", calendar={"holiday_adjacent": {"enabled": True}})
        df, _ = _build(cfg)
        assert df["is_long_weekend"].dtype == bool

    def test_daily_keeps_day_of_week(self):
        """Positive: daily keeps day_of_week, drops hour."""
        cfg = _cfg("daily", calendar={"basic": {"enabled": True}})
        df, _ = _build(cfg)
        assert "day_of_week" in df.columns and "hour" not in df.columns
        assert df["day_of_week"].nunique() == 7


class TestLoadWeightedTargetFeaturise:
    @staticmethod
    def _cfg(aggregation):
        return PipelineConfig.model_validate(
            {
                "data": {
                    "target_col": "price_eur_mwh",
                    "train_end": "2024-01-02",
                    "val_end": "2024-01-03",
                },
                "temporal": {
                    "resolution": "daily",
                    "target_aggregation": aggregation,
                },
                "features": {
                    "external": {"load": {"enabled": True}},
                },
                "model": {"type": "sklearn.dummy.DummyRegressor"},
            }
        )

    def test_daily_target_is_load_weighted(self):
        """Positive: the daily target weights each hour by its load."""
        raw = _hourly(n_days=3)
        raw["load_mw"] = np.tile(np.r_[np.ones(12), np.full(12, 3.0)], 3)
        cfg = self._cfg("load_weighted")
        out, _ = build_features(
            raw, cfg.features, "price_eur_mwh", temporal=cfg.temporal, drop_na=False
        )
        hours = np.arange(24, dtype=float)
        weights = np.r_[np.ones(12), np.full(12, 3.0)]
        assert out["price_eur_mwh"].iloc[0] == pytest.approx(
            (hours * weights).sum() / weights.sum()
        )
        # The load feature stays a plain daily mean, lagged one day.
        assert out["load_mw_lag1d"].iloc[1] == pytest.approx(2.0)

    def test_mean_target_unchanged(self):
        """Regression: the default aggregation is the plain daily mean."""
        cfg = self._cfg("mean")
        out, _ = build_features(
            _hourly(n_days=3),
            cfg.features,
            "price_eur_mwh",
            temporal=cfg.temporal,
            drop_na=False,
        )
        assert list(out["price_eur_mwh"]) == [11.5, 35.5, 59.5]

    def test_missing_load_column_raises(self):
        """Negative: a raw file without load_mw cannot be load-weighted."""
        cfg = self._cfg("load_weighted")
        raw = _hourly(n_days=3).drop(columns="load_mw")
        with pytest.raises(ValueError, match="make ingest"):
            build_features(
                raw, cfg.features, "price_eur_mwh", temporal=cfg.temporal
            )
