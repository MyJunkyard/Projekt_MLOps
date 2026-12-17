"""Unit tests for features/forecast.py and the ``forecast.*`` leaves.

Synthetic hourly actuals (price, load, wind, solar) and forecast inputs for
one location; no caches, no network.
"""

import numpy as np
import pandas as pd
import pytest

from src.common.families import availability_of
from src.common.forecast_inputs import ForecastInputs
from src.config.models import PipelineConfig
from src.features.build import build_features
from src.features.forecast import (
    capacity_factor,
    clear_sky_ghi,
    forecast_history_hours,
    observed_history_hours,
    solar_proxy,
    trailing_mean,
)
from src.features.lookback import MARGIN_HOURS, required_history_hours
from src.modeling.bundle import build_horizon_bundle
from src.modeling.sequence import build_sequence_samples

TZ = "Europe/Warsaw"
START = pd.Timestamp("2024-05-01 00:00", tz="UTC")
HOURS = pd.date_range(START, periods=24 * 40, freq="h")
LAT, LON = 52.23, 21.01


def _config(**forecast) -> PipelineConfig:
    leaves = forecast or {
        "weather": {"enabled": True},
        "load": {"enabled": True, "dev_window_hours": 48, "dev_gap_hours": 24},
        "implied": {"enabled": True, "cf_window_hours": 96, "cf_gap_hours": 24},
    }
    return PipelineConfig.model_validate(
        {
            "data": {
                "target_col": "price_eur_mwh",
                "train_end": "2024-05-20",
                "val_end": "2024-05-30",
            },
            "features": {
                "weather": {"locations": ["warsaw"]},
                "external": {
                    "load": {"enabled": True},
                    "generation": {"enabled": True, "sources": ["solar", "wind"]},
                },
                "forecast": leaves,
            },
            "model": {"type": "sklearn.dummy.DummyRegressor"},
        }
    )


def _raw() -> pd.DataFrame:
    t = np.arange(len(HOURS), dtype=float)
    return pd.DataFrame(
        {
            "timestamp": HOURS,
            "price_eur_mwh": 80 + 20 * np.sin(t / 24 * 2 * np.pi),
            "load_mw": 15000 + 2000 * np.cos(t / 24 * 2 * np.pi),
            "wind_mw": 3000 + 1000 * np.sin(t / 50),
            "solar_mw": np.clip(4000 * np.sin((t % 24 - 5) / 14 * np.pi), 0, None),
        }
    )


def _inputs() -> ForecastInputs:
    t = np.arange(len(HOURS), dtype=float)
    weather = pd.DataFrame(
        {
            "timestamp": HOURS,
            "temperature_2m": 10 + 5 * np.sin(t / 24 * 2 * np.pi),
            "cloud_cover": 50 + 40 * np.sin(t / 30),
            "precipitation": 0.0,
            "wind_speed_10m": 15 + 5 * np.sin(t / 50),
        }
    )
    load = pd.DataFrame(
        {"timestamp": HOURS, "load_mw": 15100 + 2000 * np.cos(t / 24 * 2 * np.pi)}
    )
    return ForecastInputs(weather={"warsaw": weather}, load=load)


def _build(cfg=None, raw=None, inputs=None):
    cfg = cfg or _config()
    return build_features(
        _raw() if raw is None else raw,
        cfg.features,
        cfg.data.target_col,
        temporal=cfg.temporal,
        drop_na=False,
        tz=TZ,
        forecasts=_inputs() if inputs is None else inputs,
    )


class TestFormulas:
    def test_clear_sky_is_zero_at_night_and_peaks_in_summer(self):
        """Positive: sun geometry (Warsaw, local midnight vs noon, June vs December)."""
        june = pd.DatetimeIndex(["2024-06-21 22:00", "2024-06-21 10:30"], tz="UTC")
        december = pd.DatetimeIndex(["2024-12-21 10:30"], tz="UTC")
        night, noon = clear_sky_ghi(june, LAT, LON)
        assert night == 0.0
        assert noon > 700
        assert clear_sky_ghi(december, LAT, LON)[0] < noon / 2

    def test_overcast_keeps_a_quarter(self):
        """Positive: Kasten–Czeplak: 1 − 0.75 at full cloud cover."""
        stamps = pd.DatetimeIndex(["2024-06-21 10:00"], tz="UTC")
        clear = solar_proxy(stamps, pd.Series([0.0]), LAT, LON)[0]
        overcast = solar_proxy(stamps, pd.Series([100.0]), LAT, LON)[0]
        assert overcast == pytest.approx(0.25 * clear)

    def test_capacity_factor_recovers_a_constant_ratio(self):
        """Positive: observed = k × proxy gives k once the window is filled."""
        proxy = pd.Series(np.linspace(1, 2, 200))
        cf = capacity_factor(3.0 * proxy, proxy, window=24, gap=10)
        assert cf.iloc[:21].isna().all()
        assert np.allclose(cf.iloc[40:], 3.0)

    def test_windows_use_only_rows_gap_back(self):
        """Negative: a change after ``t − gap`` never reaches row ``t``."""
        base = pd.Series(np.arange(100, dtype=float))
        changed = base.copy()
        changed.iloc[60:] += 1000
        for fn in (
            lambda s: trailing_mean(s, 20, 24),
            lambda s: capacity_factor(s, base + 1, 20, 24),
        ):
            assert np.allclose(
                fn(base).iloc[:84], fn(changed).iloc[:84], equal_nan=True
            )
            assert not np.allclose(fn(base).iloc[84:], fn(changed).iloc[84:])


class TestLeaves:
    def test_columns_families_and_alignment(self):
        """Positive: 6 + 2 + 5 forecastable, target-aligned columns."""
        frame, schema = _build()
        families = pd.Series([spec.family for spec in schema.columns.values()])
        families = families.value_counts()
        assert families["forecast.weather"] == 6
        assert families["forecast.load"] == 2
        assert families["forecast.implied"] == 5
        for spec in schema.columns.values():
            if spec.family.startswith("forecast."):
                assert spec.alignment == "target"
                assert spec.availability == availability_of(spec.family)
        assert "forecast:warsaw__wind_speed_10m" in (
            schema.columns["forecast_warsaw__wind_speed_10m"].derived_from
        )
        assert schema.columns["forecast_load_mw"].derived_from == [
            "forecast:load_mw",
            "load_mw",
        ]

    def test_values_are_the_forecast_for_the_hour(self):
        """Positive: a forecast column is the input at the row's own hour."""
        frame, _ = _build()
        inputs = _inputs()
        row = frame[frame["timestamp"] == pd.Timestamp("2024-05-10 13:00", tz="UTC")]
        expected = inputs.load.set_index("timestamp").loc[
            pd.Timestamp("2024-05-10 13:00", tz="UTC"), "load_mw"
        ]
        assert row["forecast_load_mw"].iloc[0] == pytest.approx(expected)
        cube = (
            inputs.weather["warsaw"]
            .set_index("timestamp")
            .loc[pd.Timestamp("2024-05-10 13:00", tz="UTC"), "wind_speed_10m"]
        )
        assert row["forecast_warsaw__wind_cube"].iloc[0] == pytest.approx(cube**3)

    def test_implied_wind_is_proxy_times_capacity_factor(self):
        """Positive: the identity holds on every computed row."""
        frame, _ = _build()
        ok = (
            frame["implied_cf_wind"].notna()
            & frame["forecast_warsaw__wind_cube"].notna()
        )
        assert ok.sum() > 500
        assert np.allclose(
            frame.loc[ok, "implied_wind_mw"],
            frame.loc[ok, "forecast_warsaw__wind_cube"]
            * frame.loc[ok, "implied_cf_wind"],
        )

    def test_a_missing_day_does_not_stretch_the_windows(self):
        """Positive: windows run on the full slot grid, so a gap stays a gap."""
        raw = _raw()
        full, _ = _build(raw=raw)
        cut = raw[
            ~raw["timestamp"].between(
                "2024-05-15 22:00", "2024-05-16 21:00", inclusive="both"
            )
        ]
        gapped, _ = _build(raw=cut)
        key = ["delivery_date", "slot"]
        merged = full.merge(gapped, on=key, suffixes=("", "_g"))
        late = merged["delivery_date"] >= pd.Timestamp("2024-05-25")
        assert np.allclose(
            merged.loc[late, "forecast_load_mw_dev"],
            merged.loc[late, "forecast_load_mw_dev_g"],
            equal_nan=True,
        )

    def test_missing_inputs_raise(self):
        """Negative: an enabled leaf without its input is an error, not NaN."""
        with pytest.raises(ValueError, match="forecast"):
            _build(inputs=ForecastInputs(weather={}, load=_inputs().load))
        with pytest.raises(ValueError, match="load forecast"):
            _build(inputs=ForecastInputs(weather=_inputs().weather, load=None))
        cfg = _config()
        with pytest.raises(ValueError, match="no forecast inputs"):
            build_features(
                _raw(), cfg.features, cfg.data.target_col, drop_na=False, tz=TZ
            )

    def test_without_load_forecast_the_week_old_load_is_the_basis(self):
        """Positive: implied alone falls back to the load one week earlier."""
        cfg = _config(
            weather={"enabled": True},
            implied={"enabled": True, "cf_window_hours": 96, "cf_gap_hours": 24},
        )
        frame, schema = _build(
            cfg=cfg, inputs=ForecastInputs(weather=_inputs().weather)
        )
        assert "forecast_load_mw" not in frame.columns
        assert frame["implied_residual_dev"].notna().sum() > 0
        assert (
            "forecast:load_mw"
            not in schema.columns["implied_residual_dev"].derived_from
        )


class TestLookback:
    def test_forecast_windows_extend_the_lookback(self):
        """Positive: the longest window + gap reaches back from 00:00 of D."""
        cfg = PipelineConfig.model_validate(
            {
                **_config().model_dump(include={"data", "model"}),
                "features": {
                    **_config().features.model_dump(exclude={"forecast", "select"}),
                    "forecast": {
                        "weather": {"enabled": True},
                        "implied": {"enabled": True},
                        "load": {"enabled": True},
                    },
                },
            }
        )
        assert observed_history_hours(cfg.features) == 672 + 48
        assert forecast_history_hours(cfg.features) == 672 + 48
        assert required_history_hours(cfg.features) >= 720 + MARGIN_HOURS

    def test_no_forecast_leaf_no_reach(self):
        """Negative: disabled leaves read nothing."""
        cfg = PipelineConfig.model_validate(
            {
                "data": {
                    "target_col": "price_eur_mwh",
                    "train_end": "2024-05-20",
                    "val_end": "2024-05-30",
                },
                "model": {"type": "sklearn.dummy.DummyRegressor"},
            }
        )
        assert observed_history_hours(cfg.features) == 0
        assert forecast_history_hours(cfg.features) == 0


class TestSequenceSamples:
    """Forecast features as inputs of sequence models (``native``, H = 24)."""

    DAY = pd.Timestamp("2024-06-03")
    ENCODER = 48

    def _samples(self, raw: pd.DataFrame, inputs: ForecastInputs):
        """The encoder and decoder of origin ``DAY``."""
        cfg = _config()
        cfg = PipelineConfig.model_validate(
            {
                **cfg.model_dump(),
                "temporal": {"strategy": "native", "horizon": 24},
            }
        )
        frame, schema = _build(cfg, raw, inputs)
        columns = [
            name
            for name in schema.feature_names()
            if schema.columns[name].family.startswith("forecast.")
        ]
        bundle = build_horizon_bundle(frame, columns, schema.subset(columns), cfg)
        test = bundle.parts[2]
        samples = build_sequence_samples(bundle, 2, self.ENCODER, "price_eur_mwh")
        position = list(test.origin_dates).index(self.DAY)
        return samples.encoder[position], samples.decoder[position]

    def _changed_from(self, day: pd.Timestamp) -> ForecastInputs:
        """The forecasts with every value from local midnight of ``day`` changed."""
        start = day.tz_localize(TZ)
        inputs = _inputs()
        weather, load = inputs.weather["warsaw"], inputs.load
        variables = weather.columns.drop("timestamp")
        weather.loc[weather["timestamp"] >= start, variables] += 7.0
        load.loc[load["timestamp"] >= start, "load_mw"] += 900.0
        return inputs

    def test_nothing_made_after_the_origin_is_read(self):
        """Negative: later forecasts and later actuals change no input of D."""
        encoder, decoder = self._samples(_raw(), _inputs())
        raw = _raw()
        later = raw["timestamp"] >= self.DAY.tz_localize(TZ)
        raw.loc[later, ["load_mw", "wind_mw", "solar_mw"]] += 5000.0
        inputs = self._changed_from(self.DAY + pd.Timedelta(days=1))
        changed_encoder, changed_decoder = self._samples(raw, inputs)
        assert np.isfinite(encoder).all() and np.isfinite(decoder).all()
        np.testing.assert_array_equal(encoder, changed_encoder)
        np.testing.assert_array_equal(decoder, changed_decoder)

    def test_the_forecast_for_the_day_enters_the_decoder_only(self):
        """Positive: D's own forecast moves the decoder, not the history."""
        encoder, decoder = self._samples(_raw(), _inputs())
        changed_encoder, changed_decoder = self._samples(
            _raw(), self._changed_from(self.DAY)
        )
        np.testing.assert_array_equal(encoder, changed_encoder)
        assert not np.allclose(decoder, changed_decoder)
