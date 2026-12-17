"""Resolution-aware feature construction.

Daily and weekly rows are local delivery days and delivery weeks. Their
origin-relative features read the hourly series at the same anchors as hourly
rows (the first delivery day's origin), seasonal lags step in periods, and the
calendar leaves drop columns that carry no information at the resolution.
"""

import numpy as np
import pandas as pd
import pytest

from src.config.models import PipelineConfig
from src.features.build import build_features

#: Market timezone of the PL bidding zone.
TZ = "Europe/Warsaw"


def _hourly(n_days=40, start="2023-12-31 23:00"):
    """Hourly raw frame (target + load) over whole local (winter) days."""
    ts = pd.date_range(start, periods=n_days * 24, freq="h", tz="UTC")
    return pd.DataFrame(
        {
            "timestamp": ts,
            "price_eur_mwh": np.arange(len(ts), dtype=float),
            "load_mw": np.full(len(ts), 1000.0),
        }
    )


def _cfg(resolution, aggregation="mean", **features):
    base = {
        "target": {
            "recent": {"enabled": True, "hours": [0]},
            "seasonal": {"enabled": True, "extra_periods": [2]},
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
            "temporal": {"resolution": resolution, "target_aggregation": aggregation},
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
        tz=TZ,
    )


class TestPeriodFeatures:
    def test_daily_rows_are_local_delivery_days(self):
        df, _ = _build(_cfg("daily"))
        assert df["delivery_date"].iloc[0] == pd.Timestamp("2024-01-01")
        assert df["timestamp"].iloc[0] == pd.Timestamp("2023-12-31 23:00", tz="UTC")
        assert (df["slot"] == 0).all()

    def test_daily_price_fresh_is_the_previous_day(self):
        """Positive: every price of D-1 is known at the origin of D."""
        df, _ = _build(_cfg("daily"))
        assert df["price_eur_mwh_seasonal_fresh"].iloc[5] == pytest.approx(
            df["price_eur_mwh"].iloc[4]
        )
        assert df["price_eur_mwh_seasonal_lag_2d"].iloc[5] == pytest.approx(
            df["price_eur_mwh"].iloc[3]
        )

    def test_load_weighted_target_fresh_is_two_days_back(self):
        """No-leakage: D-1's load-weighted price needs D-1's (unpublished) load."""
        df, _ = _build(_cfg("daily", aggregation="load_weighted"))
        assert df["price_eur_mwh_seasonal_fresh"].iloc[5] == pytest.approx(
            df["price_eur_mwh"].iloc[3]
        )

    def test_daily_load_fresh_is_two_days_back(self):
        """Negative: the day before is not complete at the cutoff."""
        raw = _hourly()
        raw["load_mw"] = np.repeat(np.arange(40, dtype=float), 24)
        df, _ = _build(_cfg("daily"), raw)
        assert df["load_mw_seasonal_fresh"].iloc[5] == 3.0

    def test_daily_origin_relative_reads_the_hourly_series(self):
        df, _ = _build(_cfg("daily"))
        # Index 0 = 2024-01-01 00:00 local; for D = 2024-01-06 the last known
        # price is 2024-01-05 23:00 local = index 4 * 24 + 23.
        assert df["price_eur_mwh_recent_0h"].iloc[5] == 119.0

    def test_weekly_rows_start_on_monday_and_skip_partial_weeks(self):
        df, _ = _build(_cfg("weekly"))
        assert (pd.DatetimeIndex(df["delivery_date"]).dayofweek == 0).all()
        # 2024-01-01 is a Monday; 40 days hold 5 complete weeks
        assert len(df) == 5
        assert "price_eur_mwh_seasonal_week" not in df.columns
        assert "price_eur_mwh_seasonal_lag_2w" in df.columns

    def test_weekly_price_fresh_is_the_previous_week(self):
        df, _ = _build(_cfg("weekly"))
        assert df["price_eur_mwh_seasonal_fresh"].iloc[2] == pytest.approx(
            df["price_eur_mwh"].iloc[1]
        )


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
            raw, cfg.features, "price_eur_mwh", temporal=cfg.temporal, drop_na=False,
            tz=TZ,
        )
        hours = np.arange(24, dtype=float)
        weights = np.r_[np.ones(12), np.full(12, 3.0)]
        assert out["price_eur_mwh"].iloc[0] == pytest.approx(
            (hours * weights).sum() / weights.sum()
        )
        # The load features stay plain means of the hourly load.
        assert out["load_mw_rolling_mean_24h"].iloc[2] == pytest.approx(2.0)

    def test_mean_target_unchanged(self):
        """Regression: the default aggregation is the plain daily mean."""
        cfg = self._cfg("mean")
        out, _ = build_features(
            _hourly(n_days=3),
            cfg.features,
            "price_eur_mwh",
            temporal=cfg.temporal,
            drop_na=False,
            tz=TZ,
        )
        assert list(out["price_eur_mwh"]) == [11.5, 35.5, 59.5]

    def test_missing_load_column_raises(self):
        """Negative: a raw file without load_mw cannot be load-weighted."""
        cfg = self._cfg("load_weighted")
        raw = _hourly(n_days=3).drop(columns="load_mw")
        with pytest.raises(ValueError, match="make ingest"):
            build_features(
                raw, cfg.features, "price_eur_mwh", temporal=cfg.temporal,
                tz=TZ,
            )
