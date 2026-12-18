"""Contract: a row's features hold only what is known at its forecast origin.

The origin of a target period is 12:00 local on the day before its first
delivery day. At that moment the prices are known up to 23:00 local of that
day, and actual load, generation, flows and weather observations up to the
publication cutoff (``availability_lag_hours`` after the hour ends; 10:00
local for one hour).

The test corrupts every raw value that is *not* known at the origin of one
period ``P`` (prices after the price anchor, actuals and weather after the
cutoff), rebuilds the superset and asserts that no feature of ``P`` changes —
and that corrupting the last known hour does change it (so the check is not
vacuous). It runs the full ``build_features`` path at every resolution with
every feature leaf enabled, so any feature that reads past the origin fails
here.
"""

import numpy as np
import pandas as pd
import pytest

from src.common.clock import cutoff_utc, day_start_utc
from src.common.schema import ColumnRole
from src.config.models import FeaturesConfig, TemporalConfig
from src.features.build import build_features

TARGET = "price_eur_mwh"
TZ = "Europe/Warsaw"
EXTERNALS = ["load_mw", "wind_mw", "solar_mw", "flow_cz_mw"]
LOCATIONS = ["warsaw", "gdansk"]
VARIABLES = ["temperature_2m", "wind_speed_100m"]
LAG = 1

#: (resolution, days of raw data)
CASES = [("hourly", 30), ("daily", 120), ("weekly", 7 * 40)]


def _features() -> FeaturesConfig:
    """Every feature leaf enabled."""
    observed = {
        "recent_hours": [0, 1, 5],
        "rolling_windows": [3, 24],
        "seasonal": {"fresh": True, "weekly": True, "extra_periods": [2]},
    }
    return FeaturesConfig.model_validate(
        {
            "calendar": {
                "basic": {"enabled": True},
                "holiday_adjacent": {"enabled": True},
            },
            "weather": {
                "variables": VARIABLES,
                "locations": LOCATIONS,
                "availability_lag_hours": LAG,
                "level": {"enabled": True, **observed},
                "derivative": {
                    "enabled": True,
                    "variables": VARIABLES,
                    "order": [1, 2],
                    "smooth_windows": [1, 3],
                },
            },
            "target": {
                "recent": {"enabled": True, "hours": [0, 1, 23]},
                "rolling": {"enabled": True, "windows": [3, 24]},
                "derivative": {
                    "enabled": True,
                    "order": [1, 2],
                    "smooth_windows": [1, 3],
                },
                "seasonal": {"enabled": True, "extra_periods": [2]},
                "scale": {"enabled": True, "window_hours": 24},
            },
            "external": {
                "load": {"enabled": True, "availability_lag_hours": LAG, **observed},
                "generation": {
                    "enabled": True,
                    "sources": ["wind", "solar"],
                    "availability_lag_hours": LAG,
                    **observed,
                },
                "cross_border": {
                    "enabled": True,
                    "neighbours": ["CZ"],
                    "availability_lag_hours": LAG,
                    **observed,
                },
                "relative": {"enabled": True, "windows": [3, 24]},
                "residual": {"enabled": True, **observed},
                "residual_relative": {"enabled": True, "window_hours": 24},
            },
        }
    )


def _inputs(days: int) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Random hourly raw frame and weather over whole local days (from Monday)."""
    rng = np.random.default_rng(7)
    n = 24 * days
    ts = pd.date_range("2023-01-01 23:00", periods=n, freq="h", tz="UTC")
    raw = pd.DataFrame(
        {
            "timestamp": ts,
            TARGET: rng.normal(100.0, 20.0, n),
            "load_mw": rng.uniform(12_000.0, 22_000.0, n),
            "wind_mw": rng.uniform(0.0, 6_000.0, n),
            "solar_mw": rng.uniform(0.0, 4_000.0, n),
            "flow_cz_mw": rng.normal(0.0, 500.0, n),
        }
    )
    weather = {
        loc: pd.DataFrame(
            {"timestamp": ts, **{v: rng.normal(5.0, 3.0, n) for v in VARIABLES}}
        )
        for loc in LOCATIONS
    }
    return raw, weather


def _period_features(raw, weather, resolution, period_date) -> pd.DataFrame:
    """Feature columns of the rows of one period."""
    out, schema = build_features(
        raw.copy(),
        _features(),
        TARGET,
        temporal=TemporalConfig(resolution=resolution),
        weather={k: v.copy() for k, v in weather.items()},
        drop_na=False,
        tz=TZ,
    )
    columns = schema.select(role=ColumnRole.FEATURE)
    rows = out[out["delivery_date"] == period_date]
    assert len(rows) > 0 and columns
    return rows[columns].reset_index(drop=True).astype(float)


def _corrupt(raw, weather, price_end, cutoff):
    """Corrupt every value unknown at the origin (later than its anchor)."""
    raw = raw.copy()
    weather = {k: v.copy() for k, v in weather.items()}
    raw.loc[raw["timestamp"] > price_end, TARGET] += 1_000.0
    raw.loc[raw["timestamp"] > cutoff, EXTERNALS] += 1_000.0
    for frame in weather.values():
        frame.loc[frame["timestamp"] > cutoff, VARIABLES] += 1_000.0
    return raw, weather


@pytest.mark.parametrize(("resolution", "days"), CASES, ids=[c[0] for c in CASES])
def test_values_unknown_at_the_origin_never_reach_the_row(resolution, days):
    """Negative: corrupting everything after the anchors changes no feature."""
    raw, weather = _inputs(days)
    # A period in the second half, so every feature is warmed up; for weekly
    # resolution it must be a Monday (2023-01-02 is one).
    first = pd.Timestamp("2023-01-02")
    offset = (days * 2 // 3) // 7 * 7
    period_date = first + pd.Timedelta(days=offset)
    dates = pd.DatetimeIndex([period_date])
    price_end = day_start_utc(dates, TZ)[0] - pd.Timedelta(hours=1)
    cutoff = cutoff_utc(dates, TZ, LAG)[0]

    base = _period_features(raw, weather, resolution, period_date)
    raw_c, weather_c = _corrupt(raw, weather, price_end, cutoff)
    changed = _period_features(raw_c, weather_c, resolution, period_date)
    pd.testing.assert_frame_equal(base, changed)

    # Control: corrupting from the last known hours on does change the row.
    raw_k, weather_k = _corrupt(
        raw,
        weather,
        price_end - pd.Timedelta(hours=1),
        cutoff - pd.Timedelta(hours=1),
    )
    touched = _period_features(raw_k, weather_k, resolution, period_date)
    assert not np.allclose(base.to_numpy(), touched.to_numpy(), equal_nan=True)


def test_target_is_not_a_linear_function_of_the_features():
    """Negative: least squares on all features cannot reconstruct the target.

    The target is i.i.d. noise here, so honest features explain little of it;
    any column holding the row's own price would give R² ≈ 1.
    """
    raw, weather = _inputs(30)
    out, schema = build_features(
        raw,
        _features(),
        TARGET,
        temporal=TemporalConfig(resolution="hourly"),
        weather=weather,
        drop_na=True,
        tz=TZ,
    )
    X = out[schema.select(role=ColumnRole.FEATURE)].to_numpy(float)
    X = np.column_stack([X, np.ones(len(X))])
    y = out[TARGET].to_numpy(float)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    residual = y - X @ coef
    r2 = 1.0 - residual.var() / y.var()
    assert r2 < 0.99, f"features reconstruct the target (R²={r2:.6f})"
