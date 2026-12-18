"""Drift-robust features: target.scale, external.relative, external.residual.

The look-ahead contract of these leaves is covered by
``test_no_target_leakage.py`` (every leaf enabled); here: values, names,
families and lags.
"""

import numpy as np
import pandas as pd
import pytest

from src.common.schema import ColumnRole
from src.config.models import FeaturesConfig, TemporalConfig
from src.features.asof import (
    MAD_TO_SIGMA,
    normalise_columns,
    relative_features,
    robust_scale_features,
)
from src.features.build import build_features, residual_frame

TZ = "Europe/Warsaw"


def _series(values, start="2024-01-01 00:00"):
    index = pd.date_range(start, periods=len(values), freq="h", tz="UTC")
    return pd.Series(np.asarray(values, dtype=float), index=index)


class TestRobustScale:
    def test_median_and_mad_of_the_window(self):
        """Positive: median and MAD x 1.4826 of the w hours ending at the anchor."""
        series = _series([1, 2, 3, 4, 100, 6])
        anchors = pd.DatetimeIndex([series.index[4]])
        cols = robust_scale_features("p", series, anchors, 5)
        assert cols["p_rolling_median_5h"][0][0] == 3.0
        # |x - 3| over [1, 2, 3, 4, 100] = [2, 1, 0, 1, 97] -> median 1.
        assert cols["p_rolling_mad_5h"][0][0] == pytest.approx(MAD_TO_SIGMA)
        assert cols["p_rolling_median_5h"][1] == "origin"

    def test_future_values_do_not_enter(self):
        """Negative: a value after the anchor leaves the statistics unchanged."""
        values = np.arange(10, dtype=float)
        anchors = pd.DatetimeIndex([_series(values).index[5]])
        base = robust_scale_features("p", _series(values), anchors, 4)
        values[6:] += 1_000.0
        later = robust_scale_features("p", _series(values), anchors, 4)
        for name in base:
            assert base[name][0][0] == later[name][0][0]

    def test_missing_hour_or_short_history_is_nan(self):
        """Edge: an incomplete window and a window before the series are NaN."""
        series = _series([1.0, np.nan, 3.0, 4.0, 5.0, 6.0])
        anchors = pd.DatetimeIndex([series.index[3], series.index[1], series.index[5]])
        cols = robust_scale_features("p", series, anchors, 3)
        median = cols["p_rolling_median_3h"][0]
        assert np.isnan(median[0]) and np.isnan(median[1])
        assert median[2] == 5.0

    def test_repeated_anchors_share_values(self):
        """Edge: rows of one day (same anchor) get the same statistics."""
        series = _series(np.arange(48))
        anchor = series.index[30]
        cols = robust_scale_features("p", series, pd.DatetimeIndex([anchor] * 3), 24)
        assert len(set(cols["p_rolling_median_24h"][0])) == 1


class TestRelative:
    def test_dev_and_z(self):
        """Positive: value minus rolling mean, and over the rolling std."""
        series = _series([1, 2, 3, 10])
        anchors = pd.DatetimeIndex([series.index[3]])
        cols = relative_features("x", series, anchors, [4])
        assert cols["x_dev_4h"][0][0] == pytest.approx(10 - 4)
        assert cols["x_z_4h"][0][0] == pytest.approx(6 / np.std([1, 2, 3, 10], ddof=1))

    def test_level_shift_invariance(self):
        """Positive: adding a constant to the series changes neither feature."""
        values = np.random.default_rng(0).normal(0, 1, 50)
        anchors = pd.DatetimeIndex([_series(values).index[40]])
        base = relative_features("x", _series(values), anchors, [24])
        shifted = relative_features("x", _series(values + 5_000.0), anchors, [24])
        for name in base:
            assert base[name][0][0] == pytest.approx(shifted[name][0][0])

    def test_constant_window_z_is_zero(self):
        """Edge: zero rolling std (no variation) gives z = 0, not NaN or inf."""
        series = _series(np.ones(10))
        cols = relative_features("x", series, pd.DatetimeIndex([series.index[9]]), [5])
        assert cols["x_dev_5h"][0][0] == 0.0
        assert cols["x_z_5h"][0][0] == 0.0

    def test_incomplete_window_is_nan(self):
        """Edge: a missing hour in the window leaves both features NaN."""
        series = _series([1.0, np.nan, 3.0, 4.0, 5.0])
        cols = relative_features("x", series, pd.DatetimeIndex([series.index[4]]), [5])
        assert np.isnan(cols["x_dev_5h"][0][0]) and np.isnan(cols["x_z_5h"][0][0])


class TestNormaliseColumns:
    def test_values_names_alignment(self):
        """Positive: (f - level) / scale, suffix _rel{w}h, alignment kept."""
        cols = {
            "s_recent_0h": (np.array([10.0, 20.0]), "origin"),
            "s_seasonal_week": (np.array([5.0, 5.0]), "weekly"),
        }
        out = normalise_columns(cols, np.array([10.0, 10.0]), np.array([2.0, 5.0]), 24)
        np.testing.assert_allclose(out["s_recent_0h_rel24h"][0], [0.0, 2.0])
        np.testing.assert_allclose(out["s_seasonal_week_rel24h"][0], [-2.5, -1.0])
        assert out["s_seasonal_week_rel24h"][1] == "weekly"


class TestResidualFrame:
    def test_values(self):
        """Positive: load - wind - solar and (wind + solar) / load."""
        frame = pd.DataFrame(
            {"load_mw": [100.0, 0.0], "wind_mw": [20.0, 1.0], "solar_mw": [30.0, 1.0]}
        )
        out = residual_frame(frame)
        assert out["residual_load_mw"].tolist() == [50.0, -2.0]
        assert out["res_share"].iloc[0] == pytest.approx(0.5)
        assert np.isnan(out["res_share"].iloc[1])  # no load


def _raw(days=40):
    rng = np.random.default_rng(3)
    n = 24 * days
    ts = pd.date_range("2023-12-31 23:00", periods=n, freq="h", tz="UTC")
    return pd.DataFrame(
        {
            "timestamp": ts,
            "price_eur_mwh": rng.normal(100.0, 20.0, n),
            "load_mw": rng.uniform(12_000.0, 22_000.0, n),
            "wind_mw": rng.uniform(0.0, 6_000.0, n),
            "solar_mw": rng.uniform(0.0, 4_000.0, n),
        }
    )


def _features(lag_load=1, lag_gen=2):
    return FeaturesConfig.model_validate(
        {
            "target": {"scale": {"enabled": True, "window_hours": 48}},
            "external": {
                "load": {"enabled": True, "availability_lag_hours": lag_load},
                "generation": {
                    "enabled": True,
                    "sources": ["wind", "solar"],
                    "availability_lag_hours": lag_gen,
                },
                "relative": {"enabled": True, "windows": [48]},
                "residual": {"enabled": True},
                "residual_relative": {"enabled": True, "window_hours": 48},
            },
        }
    )


class TestBuildFeatures:
    @pytest.fixture
    def built(self):
        return build_features(
            _raw(),
            _features(),
            "price_eur_mwh",
            temporal=TemporalConfig(resolution="hourly"),
            drop_na=False,
            tz=TZ,
        )

    def test_families_and_lags(self, built):
        """Positive: new columns under their families with the right lags."""
        _, schema = built
        cols = schema.columns
        assert cols["price_eur_mwh_rolling_median_48h"].family == "target.scale"
        assert cols["price_eur_mwh_rolling_mad_48h"].family == "target.scale"
        assert cols["residual_load_mw_recent_0h"].family == "external.residual"
        assert cols["residual_load_mw_recent_0h"].availability_lag_hours == 2
        assert cols["res_share_seasonal_week"].family == "external.residual"
        assert cols["load_mw_dev_48h"].family == "external.relative"
        assert cols["load_mw_dev_48h"].availability_lag_hours == 1
        assert cols["wind_mw_z_48h"].availability_lag_hours == 2
        assert cols["residual_load_mw_z_48h"].family == "external.relative"

    def test_no_temporary_columns_leak(self, built):
        """Negative: the period-level residual helpers are not in the superset."""
        frame, schema = built
        assert "residual_load_mw" not in frame.columns
        assert "res_share" not in frame.columns
        assert set(frame.columns) == set(schema.names())

    def test_residual_recent_matches_raw(self, built):
        """Positive: the recent residual equals load - wind - solar at the cutoff."""
        frame, _ = built
        raw = _raw().set_index("timestamp")
        row = frame.iloc[-1]
        # Generation lag 2 h: the cutoff is 09:00 local on D-1 (start of hour).
        day = pd.Timestamp(row["delivery_date"]) - pd.Timedelta(days=1)
        cutoff = (day + pd.Timedelta(hours=9)).tz_localize(TZ).tz_convert("UTC")
        expected = (
            raw.loc[cutoff, "load_mw"]
            - raw.loc[cutoff, "wind_mw"]
            - raw.loc[cutoff, "solar_mw"]
        )
        assert row["residual_load_mw_recent_0h"] == pytest.approx(expected)

    def test_new_columns_are_features(self, built):
        """Positive: every new column has the feature role."""
        _, schema = built
        features = set(schema.select(role=ColumnRole.FEATURE))
        assert {"load_mw_z_48h", "res_share_recent_0h"} <= features

    def test_residual_relative_columns(self, built):
        """Positive: one _rel{w}h column per residual column, new family, same lag."""
        frame, schema = built
        residual = [
            c for c, s in schema.columns.items() if s.family == "external.residual"
        ]
        rel = [
            c
            for c, s in schema.columns.items()
            if s.family == "external.residual_relative"
        ]
        assert sorted(rel) == sorted(f"{c}_rel48h" for c in residual)
        assert schema.columns["res_share_seasonal_fresh_rel48h"].alignment == "origin"
        assert (
            schema.columns["residual_load_mw_recent_0h_rel48h"].availability_lag_hours
            == 2
        )

    def test_residual_relative_is_level_invariant(self):
        """Positive: a constant load shift moves residual load but not its _rel."""
        raw = _raw()
        shifted = raw.copy()
        shifted["load_mw"] += 5_000.0
        kwargs = {
            "temporal": TemporalConfig(resolution="hourly"),
            "drop_na": False,
            "tz": TZ,
        }
        base, _ = build_features(raw, _features(), "price_eur_mwh", **kwargs)
        moved, _ = build_features(shifted, _features(), "price_eur_mwh", **kwargs)
        col = "residual_load_mw_recent_0h"
        assert not np.allclose(base[col], moved[col], equal_nan=True)
        np.testing.assert_allclose(
            base[f"{col}_rel48h"], moved[f"{col}_rel48h"], equal_nan=True
        )
