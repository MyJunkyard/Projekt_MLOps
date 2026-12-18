"""Unit tests for ``features.build.build_features`` — the day-ahead information set.

Every row is one target period; its features must be what is known at the
period's origin (12:00 local on the day before): prices up to 23:00 local of
that day, actuals up to the publication cutoff.
"""

import numpy as np
import pandas as pd
import pytest

from src.config.models import FeaturesConfig
from src.features.build import build_features

TARGET = "price_eur_mwh"
TZ = "Europe/Warsaw"


def _raw(days: int = 10, start: str = "2024-01-01 23:00") -> pd.DataFrame:
    """Hourly raw frame over whole local (winter) days; values = hour index."""
    n = 24 * days
    ts = pd.date_range(start, periods=n, freq="h", tz="UTC")
    return pd.DataFrame(
        {
            "timestamp": ts,
            TARGET: np.arange(n, dtype=float),
            "load_mw": 10_000.0 + np.arange(n, dtype=float),
            "wind_mw": 500.0 + np.arange(n, dtype=float),
            "is_imputed": False,
        }
    )


def _features(**sections) -> FeaturesConfig:
    return FeaturesConfig.model_validate(sections)


def _hour_index(raw: pd.DataFrame, local: str) -> float:
    """The hour index (= value) of a local wall-clock time."""
    utc = pd.Timestamp(local, tz=TZ).tz_convert("UTC")
    return float(raw.index[raw["timestamp"] == utc][0])


class TestPriceHistory:
    def test_recent_prices_end_at_23_local_of_the_day_before(self):
        raw = _raw()
        features = _features(target={"recent": {"enabled": True, "hours": [0, 5]}})
        out, _ = build_features(raw, features, TARGET, drop_na=False, tz=TZ)
        day = out[out["delivery_date"] == "2024-01-05"]
        last = _hour_index(raw, "2024-01-04 23:00")
        assert (day["price_eur_mwh_recent_0h"] == last).all()
        assert (day["price_eur_mwh_recent_5h"] == last - 5).all()

    def test_seasonal_fresh_is_same_slot_of_the_day_before(self):
        raw = _raw()
        features = _features(target={"seasonal": {"enabled": True}})
        out, schema = build_features(raw, features, TARGET, drop_na=False, tz=TZ)
        day = out[out["delivery_date"] == "2024-01-09"].set_index("slot")
        fresh = _hour_index(raw, "2024-01-08 17:00")
        assert day.loc[17, "price_eur_mwh_seasonal_fresh"] == fresh
        assert day.loc[17, "price_eur_mwh_seasonal_week"] == fresh - 6 * 24
        assert schema.columns["price_eur_mwh_seasonal_week"].alignment == "weekly"

    def test_rolling_ends_at_the_last_known_price(self):
        raw = _raw()
        features = _features(target={"rolling": {"enabled": True, "windows": [24]}})
        out, _ = build_features(raw, features, TARGET, drop_na=False, tz=TZ)
        row = out[out["delivery_date"] == "2024-01-05"].iloc[0]
        end = _hour_index(raw, "2024-01-04 23:00")
        assert row["price_eur_mwh_rolling_mean_24h"] == pytest.approx(end - 11.5)


class TestExternalCutoff:
    def test_recent_load_ends_at_10_local_of_the_day_before(self):
        """Positive: a 1h publication delay puts the cutoff at 10:00 local."""
        raw = _raw()
        features = _features(external={"load": {"enabled": True, "recent_hours": [0]}})
        out, schema = build_features(raw, features, TARGET, drop_na=False, tz=TZ)
        day = out[out["delivery_date"] == "2024-01-05"]
        expected = 10_000.0 + _hour_index(raw, "2024-01-04 10:00")
        assert (day["load_mw_recent_0h"] == expected).all()
        spec = schema.columns["load_mw_recent_0h"]
        assert spec.availability_lag_hours == 1 and spec.derived_from == ["load_mw"]

    def test_longer_delay_moves_the_cutoff_back(self):
        raw = _raw()
        features = _features(
            external={
                "load": {
                    "enabled": True,
                    "recent_hours": [0],
                    "availability_lag_hours": 3,
                }
            }
        )
        out, _ = build_features(raw, features, TARGET, drop_na=False, tz=TZ)
        row = out[out["delivery_date"] == "2024-01-05"].iloc[0]
        expected = 10_000.0 + _hour_index(raw, "2024-01-04 08:00")
        assert row["load_mw_recent_0h"] == expected

    def test_fresh_same_slot_respects_the_cutoff(self):
        raw = _raw()
        features = _features(
            external={"load": {"enabled": True, "seasonal": {"weekly": False}}}
        )
        out, _ = build_features(raw, features, TARGET, drop_na=False, tz=TZ)
        day = out[out["delivery_date"] == "2024-01-05"].set_index("slot")
        known = 10_000.0 + _hour_index(raw, "2024-01-04 10:00")
        older = 10_000.0 + _hour_index(raw, "2024-01-03 11:00")
        assert day.loc[10, "load_mw_seasonal_fresh"] == known
        assert day.loc[11, "load_mw_seasonal_fresh"] == older

    def test_raw_columns_never_reach_the_superset(self):
        raw = _raw()
        features = _features(external={"load": {"enabled": True}})
        out, _ = build_features(raw, features, TARGET, drop_na=False, tz=TZ)
        assert not {"load_mw", "wind_mw"} & set(out.columns)

    def test_unconfigured_source_of_enabled_leaf_dropped(self):
        raw = _raw()
        features = _features(
            external={"generation": {"enabled": True, "sources": ["solar"]}}
        )
        raw = raw.rename(columns={"load_mw": "solar_mw"})
        out, _ = build_features(raw, features, TARGET, drop_na=False, tz=TZ)
        assert not any(c.startswith("wind_mw") for c in out.columns)
        assert any(c.startswith("solar_mw_") for c in out.columns)

    def test_enabled_leaf_without_raw_column_raises(self):
        raw = _raw().drop(columns=["load_mw"])
        features = _features(external={"load": {"enabled": True}})
        with pytest.raises(ValueError, match="make ingest"):
            build_features(raw, features, TARGET, tz=TZ)

    def test_unknown_raw_column_raises(self):
        raw = _raw()
        raw["mystery_mw"] = 1.0
        with pytest.raises(ValueError, match="mystery_mw"):
            build_features(raw, _features(), TARGET, tz=TZ)


class TestPeriodFrame:
    def test_24_slots_per_delivery_day(self):
        out, _ = build_features(_raw(days=3), _features(), TARGET, drop_na=False, tz=TZ)
        assert out.groupby("delivery_date").size().tolist() == [24, 24, 24]
        assert out["slot"].tolist() == list(range(24)) * 3

    def test_unsorted_input_is_sorted(self):
        raw = _raw(days=3).sample(frac=1.0, random_state=0)
        out, _ = build_features(raw, _features(), TARGET, drop_na=False, tz=TZ)
        assert out["timestamp"].is_monotonic_increasing

    def test_split_boundary_uses_preceding_actual_prices(self):
        """No-leakage: the first val day sees the last train day's prices."""
        raw = _raw()
        features = _features(target={"seasonal": {"enabled": True, "weekly": False}})
        out, _ = build_features(raw, features, TARGET, drop_na=False, tz=TZ)
        first = out[out["delivery_date"] == "2024-01-05"].iloc[0]
        assert first["price_eur_mwh_seasonal_fresh"] == _hour_index(
            raw, "2024-01-04 00:00"
        )

    def test_empty_result_raises_actionable_error(self):
        features = _features(target={"rolling": {"enabled": True, "windows": [1000]}})
        with pytest.raises(ValueError, match="longest configured window"):
            build_features(_raw(days=3), features, TARGET, tz=TZ)


class TestWeatherInputs:
    @staticmethod
    def _weather_features() -> FeaturesConfig:
        return _features(
            weather={
                "variables": ["temperature_2m"],
                "locations": ["warsaw"],
                "level": {"enabled": True},
            }
        )

    def test_enabled_without_data_raises(self):
        with pytest.raises(ValueError, match="no weather data"):
            build_features(_raw(), self._weather_features(), TARGET, tz=TZ)

    def test_missing_location_raises(self):
        weather = {"gdansk": pd.DataFrame({"timestamp": [], "temperature_2m": []})}
        with pytest.raises(ValueError, match="warsaw"):
            build_features(
                _raw(), self._weather_features(), TARGET, weather=weather, tz=TZ
            )

    def test_weather_cutoff_matches_external_cutoff(self):
        raw = _raw()
        weather = {
            "warsaw": pd.DataFrame(
                {
                    "timestamp": raw["timestamp"],
                    "temperature_2m": np.arange(len(raw), dtype=float),
                }
            )
        }
        out, schema = build_features(
            raw, self._weather_features(), TARGET, weather=weather, drop_na=False,
            tz=TZ,
        )
        row = out[out["delivery_date"] == "2024-01-05"].iloc[0]
        assert row["warsaw__temperature_2m_recent_0h"] == _hour_index(
            raw, "2024-01-04 10:00"
        )
        assert schema.columns["warsaw__temperature_2m_recent_0h"].availability == (
            "observed"
        )


class TestExternalLeafConfig:
    def test_zero_delay_allowed(self):
        """Positive: a value published as the hour ends moves the cutoff to 11:00."""
        features = _features(external={"load": {"availability_lag_hours": 0}})
        assert features.external.load.availability_lag_hours == 0

    def test_unknown_source_rejected(self):
        """Negative: a typo in generation sources fails at load."""
        with pytest.raises(ValueError):
            _features(external={"generation": {"sources": ["wnd"]}})

    def test_raw_columns_follow_config(self):
        """Positive: each leaf names exactly its configured raw columns."""
        external = _features(
            external={
                "generation": {"enabled": True, "sources": ["wind", "solar"]},
                "cross_border": {"neighbours": ["CZ"]},
            }
        ).external
        assert external.load.raw_columns() == ["load_mw"]
        assert external.generation.raw_columns() == ["solar_mw", "wind_mw"]
        assert external.cross_border.raw_columns() == ["flow_cz_mw"]


class TestColumnBlocks:
    """Leaf runners return column blocks; ``build_features`` joins them once."""

    @staticmethod
    def _spec(name: str):
        from src.common.schema import ColumnRole, ColumnSpec

        return ColumnSpec(name=name, role=ColumnRole.FEATURE, family="target.recent")

    def test_name_produced_twice_refused(self):
        """Negative: two leaves producing one column fail loudly."""
        from src.features.build import _extend

        block = {"a": (np.zeros(2), self._spec("a"))}
        with pytest.raises(ValueError, match="'a' is produced twice"):
            _extend(block, {"a": (np.ones(2), self._spec("a"))})

    def test_join_keeps_base_then_features_with_dtypes(self):
        """Positive: declared base columns first, features in run order."""
        from src.common.schema import ColumnRole, ColumnSpec
        from src.features.build import _join

        rows = pd.DataFrame({"timestamp": [1, 2], "raw_mw": [5.0, 6.0]})
        declared = {
            "timestamp": ColumnSpec(name="timestamp", role=ColumnRole.IDENTIFIER)
        }
        block = {
            "b": (np.array([1, 2], dtype=np.int64), self._spec("b")),
            "a": (np.array([0.5, 1.5]), self._spec("a")),
        }

        out = _join(rows, declared, block)

        assert list(out.columns) == ["timestamp", "b", "a"]  # raw_mw not declared
        assert list(declared) == ["timestamp", "b", "a"]
        assert declared["b"].dtype == "int64" and declared["a"].dtype == "float64"

    def test_join_refuses_a_base_name(self):
        """Negative: a feature named like a base column is produced twice."""
        from src.common.schema import ColumnRole, ColumnSpec
        from src.features.build import _join

        rows = pd.DataFrame({"timestamp": [1]})
        declared = {
            "timestamp": ColumnSpec(name="timestamp", role=ColumnRole.IDENTIFIER)
        }
        with pytest.raises(ValueError, match="produced twice"):
            _join(rows, declared, {"timestamp": (np.zeros(1), self._spec("timestamp"))})

    def test_no_fragmentation_warning(self):
        """Positive: 120 feature columns are joined once, not inserted one by one.

        Inserting more than 100 columns into a frame raises pandas'
        "highly fragmented" ``PerformanceWarning``.
        """
        import warnings

        features = FeaturesConfig.model_validate(
            {"target": {"recent": {"enabled": True, "hours": list(range(120))}}}
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", pd.errors.PerformanceWarning)
            out, _ = build_features(
                _raw(days=12), features, TARGET, drop_na=False, tz=TZ
            )
        assert out.shape[1] > 120
