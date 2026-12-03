"""Contract: a row's features never see that row's observed values.

A row with timestamp ``t`` is a forecast origin whose target is ``y_t``
(``training.horizon``). Observed series — the target and the external
actuals (load, generation, cross-border flows) — may enter its features
only up to ``t - 1`` period. Calendar and weather describe the target time
by design (known-future / forecastable) and are not perturbed here.

The test perturbs every observed raw value inside one period, rebuilds the
superset and asserts that no feature of that period's row, or of any earlier
row, changes — while the next row does (so the check is not vacuous). It
runs the full ``build_features`` path at every resolution, so any current or
future feature family that reads an observed series at ``t`` fails here.
"""

import numpy as np
import pandas as pd
import pytest

from src.common.schema import ColumnRole
from src.config.models import FeaturesConfig, TemporalConfig
from src.features.main import build_features

TARGET = "price_eur_mwh"
OBSERVED_RAW = ["price_eur_mwh", "load_mw", "wind_mw", "solar_mw", "flow_cz_mw"]
LOCATIONS = ["warsaw", "gdansk"]
VARIABLES = ["temperature_2m", "wind_speed_100m"]

#: (resolution, hours of raw data, period length, target lag periods,
#:  rolling windows)
CASES = [
    ("hourly", 24 * 21, pd.Timedelta(hours=1), [1, 2, 24], [3, 24]),
    ("daily", 24 * 120, pd.Timedelta(days=1), [1, 2, 7], [3, 7]),
    ("weekly", 24 * 7 * 40, pd.Timedelta(weeks=1), [1, 2, 4], [2, 4]),
]


def _features(periods: list[int], windows: list[int]) -> FeaturesConfig:
    """Every feature leaf enabled, sized for the synthetic history."""
    return FeaturesConfig.model_validate(
        {
            "calendar": {
                "basic": {"enabled": True},
                "holiday_adjacent": {"enabled": True},
            },
            "weather": {
                "variables": VARIABLES,
                "locations": LOCATIONS,
                "level": {"enabled": True},
                "derivative": {
                    "enabled": True,
                    "variables": VARIABLES,
                    "order": [1, 2],
                    "smooth_windows": [1, 3],
                },
            },
            "target": {
                "lag": {"enabled": True, "periods": periods},
                "rolling": {"enabled": True, "windows": windows},
                "derivative": {
                    "enabled": True,
                    "order": [1, 2],
                    "smooth_windows": [1, 3],
                },
            },
            "external": {
                "load": {"enabled": True, "availability_lag_hours": 1},
                "generation": {
                    "enabled": True,
                    "sources": ["wind", "solar"],
                    "availability_lag_hours": 1,
                },
                "cross_border": {
                    "enabled": True,
                    "neighbours": ["CZ"],
                    "availability_lag_hours": 1,
                },
            },
        }
    )


def _inputs(n_hours: int) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Random hourly raw frame (target + externals) and weather frames."""
    rng = np.random.default_rng(7)
    ts = pd.date_range("2023-01-02", periods=n_hours, freq="h", tz="UTC")
    raw = pd.DataFrame(
        {
            "timestamp": ts,
            "price_eur_mwh": rng.normal(100.0, 20.0, n_hours),
            "load_mw": rng.uniform(12_000.0, 22_000.0, n_hours),
            "wind_mw": rng.uniform(0.0, 6_000.0, n_hours),
            "solar_mw": rng.uniform(0.0, 4_000.0, n_hours),
            "flow_cz_mw": rng.normal(0.0, 500.0, n_hours),
        }
    )
    weather = {
        loc: pd.DataFrame(
            {
                "timestamp": ts,
                **{var: rng.normal(5.0, 3.0, n_hours) for var in VARIABLES},
            }
        )
        for loc in LOCATIONS
    }
    return raw, weather


def _feature_frame(
    raw: pd.DataFrame,
    weather: dict[str, pd.DataFrame],
    features: FeaturesConfig,
    resolution: str,
) -> pd.DataFrame:
    """Feature columns only, indexed by timestamp."""
    temporal = TemporalConfig(resolution=resolution)
    out, schema = build_features(
        raw.copy(),
        features,
        TARGET,
        temporal=temporal,
        weather={k: v.copy() for k, v in weather.items()},
        drop_na=False,
    )
    columns = schema.select(role=ColumnRole.FEATURE)
    assert columns, "no feature columns built"
    return out.set_index("timestamp")[columns]


@pytest.mark.parametrize(
    ("resolution", "n_hours", "period", "periods", "windows"),
    CASES,
    ids=[case[0] for case in CASES],
)
def test_observed_values_of_a_period_never_reach_its_own_row(
    resolution, n_hours, period, periods, windows
):
    """Negative: perturbing period P's observed values changes no row ≤ P."""
    raw, weather = _inputs(n_hours)
    features = _features(periods, windows)
    base = _feature_frame(raw, weather, features, resolution)

    # A period in the second half, so every feature is warmed up at P.
    p_start = base.index[len(base) * 2 // 3]
    in_period = (raw["timestamp"] >= p_start) & (
        raw["timestamp"] < p_start + period
    )
    perturbed = raw.copy()
    perturbed.loc[in_period, OBSERVED_RAW] *= 3.0
    perturbed.loc[in_period, OBSERVED_RAW] += 1_000.0
    changed = _feature_frame(perturbed, weather, features, resolution)

    up_to_p = base.index <= p_start
    pd.testing.assert_frame_equal(base[up_to_p], changed[up_to_p])

    next_row = base.index[base.index > p_start][0]
    differs = ~np.isclose(
        base.loc[next_row].to_numpy(float),
        changed.loc[next_row].to_numpy(float),
        equal_nan=True,
    )
    assert differs.any(), "perturbation did not reach the next row"


def test_target_is_not_a_linear_function_of_the_features():
    """Negative: least squares on all features cannot reconstruct y_t.

    The target is i.i.d. noise here, so honest features explain little of
    it; any column holding ``y_t`` (even inside a linear combination, like
    an unshifted smoothed difference plus a lag) would give R² ≈ 1. Hourly
    only: the daily/weekly fixtures have too few rows per feature for an
    unregularised fit to mean anything.
    """
    resolution, n_hours, _, periods, windows = CASES[0]
    raw, weather = _inputs(n_hours)
    temporal = TemporalConfig(resolution=resolution)
    out, schema = build_features(
        raw,
        _features(periods, windows),
        TARGET,
        temporal=temporal,
        weather=weather,
        drop_na=True,
    )
    X = out[schema.select(role=ColumnRole.FEATURE)].to_numpy(float)
    X = np.column_stack([X, np.ones(len(X))])
    y = out[TARGET].to_numpy(float)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    residual = y - X @ coef
    r2 = 1.0 - residual.var() / y.var()
    assert r2 < 0.99, f"features reconstruct the target (R²={r2:.6f})"
