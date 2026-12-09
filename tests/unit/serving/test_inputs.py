"""Unit tests for serving/inputs.py — the input snapshot of one forecast.

A synthetic raw store (prices, load, one weather location) is written to
``tmp_path``; the information store is filled directly. The key property is
parity: the features of ``D`` built from its snapshot alone equal the
features built from the whole raw history.
"""

import numpy as np
import pandas as pd
import pytest

from src.common.clock import DELIVERY_DATE_COL, day_start_utc
from src.common.schema import ColumnRole, ColumnSpec, FeatureSchema
from src.config.models import PipelineConfig
from src.features import lookback
from src.features.main import build_features
from src.ingestion.manifest import SOURCE_ENTSOE
from src.ingestion.weather.cache import _weather_cache
from src.ingestion.weather.forecast import SOURCE_OPEN_METEO_FORECAST
from src.ingestion.weather.openmeteo import SOURCE_OPEN_METEO
from src.serving import inputs as inputs_module
from src.serving.inputs import (
    MissingInputsError,
    build_archive_snapshot,
    build_live_snapshot,
    check_coverage,
    fill_short_gaps,
    load_snapshot,
    required_series,
    save_snapshot,
    series_cutoffs,
)
from src.store import KIND_ACTUAL, KIND_FORECAST, InformationStore, to_records

TZ = "Europe/Warsaw"
D = pd.Timestamp("2024-02-15")
START = pd.Timestamp("2024-01-01 00:00", tz="UTC")
END = pd.Timestamp("2024-02-20 23:00", tz="UTC")
NEEDED = ["load_mw", "price_eur_mwh", "warsaw__temperature_2m"]


def _config(tmp_path) -> PipelineConfig:
    return PipelineConfig.model_validate(
        {
            "data": {
                "raw_path": str(tmp_path / "raw"),
                "target_col": "price_eur_mwh",
                "train_end": "2024-01-20",
                "val_end": "2024-02-01",
            },
            "features": {
                "calendar": {"basic": {"enabled": True}},
                "target": {
                    "recent": {"enabled": True, "hours": [0, 1, 23]},
                    "rolling": {"enabled": True, "windows": [24, 168]},
                    "seasonal": {"enabled": True, "weekly": True},
                },
                "external": {
                    "load": {
                        "enabled": True,
                        "availability_lag_hours": 1,
                        "rolling_windows": [24],
                    },
                    "relative": {"enabled": True, "windows": [72]},
                },
                "weather": {
                    "locations": ["warsaw"],
                    "variables": ["temperature_2m"],
                    "level": {"enabled": True, "rolling_windows": [24]},
                },
            },
            "model": {"type": "sklearn.dummy.DummyRegressor"},
            "serving": {
                "forecast": {
                    "store_dir": str(tmp_path / "store"),
                    "inputs_dir": str(tmp_path / "inputs"),
                    "max_stale_hours": 6,
                }
            },
        }
    )


def _hours() -> pd.DatetimeIndex:
    return pd.date_range(START, END, freq="h", tz="UTC", unit="ns")


def _raw_frame() -> pd.DataFrame:
    hours = _hours()
    t = np.arange(len(hours), dtype=float)
    return pd.DataFrame(
        {
            "timestamp": hours,
            "price_eur_mwh": 80 + 20 * np.sin(t / 24 * 2 * np.pi) + t / 100,
            "load_mw": 15000 + 2000 * np.cos(t / 24 * 2 * np.pi) + (t % 7) * 10,
        }
    )


def _weather_frame() -> pd.DataFrame:
    hours = _hours()
    t = np.arange(len(hours), dtype=float)
    return pd.DataFrame(
        {"timestamp": hours, "temperature_2m": 2 + 5 * np.sin(t / 24 * 2 * np.pi)}
    )


@pytest.fixture
def raw_store(tmp_path):
    """The training raw store: prices + load CSV and the weather cache."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    _raw_frame().to_csv(raw_dir / "entsoe_prices.csv", index=False)
    _weather_cache(raw_dir).write(
        "warsaw",
        _weather_frame(),
        SOURCE_OPEN_METEO,
        ["temperature_2m"],
        window=(START, END),
    )
    return raw_dir


def _with_placeholders(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Append the NaN hours of D (what the forecast path adds)."""
    bounds = day_start_utc(pd.DatetimeIndex([D, D + pd.Timedelta(days=1)]), TZ)
    hours = pd.date_range(
        bounds[0], bounds[1] - pd.Timedelta(hours=1), freq="h", unit="ns"
    )
    blank = pd.DataFrame({"timestamp": hours, **dict.fromkeys(columns, np.nan)})
    return pd.concat([frame, blank], ignore_index=True)


def _features_of_d(cfg: PipelineConfig, raw: pd.DataFrame, weather: pd.DataFrame):
    built, schema = build_features(
        raw,
        cfg.features,
        cfg.data.target_col,
        temporal=cfg.temporal,
        weather={"warsaw": weather},
        drop_na=False,
        tz=TZ,
    )
    rows = built[built[DELIVERY_DATE_COL] == D].set_index("slot")
    return rows[schema.feature_names()].astype(float)


class TestCutoffs:
    """Nominal cutoffs per series."""

    def test_price_actual_and_weather_cutoffs(self, tmp_path):
        """Positive: 23:00 of D-1 for the price, 10:00 local for lag-1 actuals."""
        cutoffs = series_cutoffs(_config(tmp_path), D)
        assert cutoffs["price_eur_mwh"].cutoff == pd.Timestamp("2024-02-14 22:00Z")
        assert cutoffs["load_mw"].cutoff == pd.Timestamp("2024-02-14 09:00Z")
        assert cutoffs["warsaw__temperature_2m"].leaf == "weather"

    def test_disabled_leaves_have_no_cutoff(self, tmp_path):
        """Negative: generation is not an input of this config."""
        assert "wind_mw" not in series_cutoffs(_config(tmp_path), D)


class TestArchiveSnapshot:
    """The snapshot cut from the training raw store."""

    def test_features_of_d_equal_the_full_history(self, tmp_path, raw_store):
        """Positive: the snapshot holds everything the features of D read."""
        cfg = _config(tmp_path)
        full = _features_of_d(
            cfg,
            _raw_frame()[_raw_frame()["timestamp"] < day_start_utc([D], TZ)[0]].pipe(
                _with_placeholders, ["price_eur_mwh", "load_mw"]
            ),
            _weather_frame(),
        )
        snapshot = build_archive_snapshot(cfg, cfg, D)
        mine = _features_of_d(
            cfg,
            _with_placeholders(snapshot.raw, ["price_eur_mwh", "load_mw"]),
            _with_placeholders(snapshot.weather["warsaw"], ["temperature_2m"]),
        )
        assert not mine.isna().any().any()
        pd.testing.assert_frame_equal(mine, full, rtol=1e-9)

    def test_a_shorter_lookback_breaks_parity(self, tmp_path, raw_store, monkeypatch):
        """Negative: a day less of history leaves the 168 h window incomplete."""
        cfg = _config(tmp_path)
        needed = lookback.required_history_hours(cfg.features, cfg.temporal, 6)
        monkeypatch.setattr(
            inputs_module,
            "required_history_hours",
            lambda *_: needed - lookback.MARGIN_HOURS - 24,
        )
        snapshot = build_archive_snapshot(cfg, cfg, D)
        mine = _features_of_d(
            cfg,
            _with_placeholders(snapshot.raw, ["price_eur_mwh", "load_mw"]),
            _with_placeholders(snapshot.weather["warsaw"], ["temperature_2m"]),
        )
        assert mine.isna().any().any()

    def test_nothing_after_a_cutoff(self, tmp_path, raw_store):
        """Negative: load after 10:00 of D-1 and prices of D are never in it."""
        cfg = _config(tmp_path)
        snapshot = build_archive_snapshot(cfg, cfg, D)
        load = snapshot.series("load_mw").dropna()
        assert load.index.max() == pd.Timestamp("2024-02-14 09:00Z")
        assert snapshot.raw["timestamp"].max() == pd.Timestamp("2024-02-14 22:00Z")
        assert snapshot.meta["builder"] == "archive"
        assert snapshot.meta["last_hour"]["load_mw"] == "2024-02-14T09:00:00+00:00"


def _fill_store(
    cfg, knowledge: pd.Timestamp, actual_end: pd.Timestamp
) -> InformationStore:
    """Store actuals up to ``actual_end`` and one weather vintage, at ``knowledge``."""
    store = InformationStore(cfg.serving.forecast.store_dir)
    raw = _raw_frame()
    raw.loc[raw["timestamp"] > actual_end, "load_mw"] = np.nan
    store.append(to_records(raw, KIND_ACTUAL, SOURCE_ENTSOE, knowledge))
    weather = _weather_frame().rename(
        columns={"temperature_2m": "warsaw__temperature_2m"}
    )
    store.append(
        to_records(weather, KIND_FORECAST, SOURCE_OPEN_METEO_FORECAST, knowledge)
    )
    return store


class TestLiveSnapshot:
    """The snapshot read from the information store."""

    def test_as_known_at_the_decision_time(self, tmp_path):
        """Positive: actuals up to their edge, weather only for hours seen ending."""
        cfg = _config(tmp_path)
        knowledge = pd.Timestamp("2024-02-14 08:30Z")
        store = _fill_store(cfg, knowledge, pd.Timestamp("2024-02-14 07:00Z"))
        snapshot = build_live_snapshot(
            cfg, cfg, D, pd.Timestamp("2024-02-14 10:00Z"), store
        )
        assert snapshot.series("load_mw").dropna().index.max() == pd.Timestamp(
            "2024-02-14 07:00Z"
        )
        # The vintage (08:30) saw hours up to 06:00 end + 1 h lag; its later
        # hours are forecasts and stay out.
        weather = snapshot.series("warsaw__temperature_2m").dropna()
        assert weather.index.max() == pd.Timestamp("2024-02-14 06:00Z")
        assert snapshot.meta["weather_source"] == SOURCE_OPEN_METEO_FORECAST

    def test_nothing_known_after_the_decision_time(self, tmp_path):
        """Negative: a fetch after the decision time is invisible."""
        cfg = _config(tmp_path)
        store = _fill_store(cfg, pd.Timestamp("2024-02-14 12:00Z"), END)
        snapshot = build_live_snapshot(
            cfg, cfg, D, pd.Timestamp("2024-02-14 10:00Z"), store
        )
        assert snapshot.raw.drop(columns="timestamp").isna().all().all()

    def test_decision_time_is_capped_at_the_origin(self, tmp_path):
        """Negative: a late backfill does not see what arrived after 12:00 D-1."""
        cfg = _config(tmp_path)
        store = _fill_store(cfg, pd.Timestamp("2024-02-14 13:00Z"), END)
        snapshot = build_live_snapshot(
            cfg, cfg, D, pd.Timestamp("2024-02-20", tz="UTC"), store
        )
        assert snapshot.meta["decision_time"] == "2024-02-14T11:00:00+00:00"
        assert snapshot.raw["price_eur_mwh"].isna().all()

    def test_short_inner_gap_filled_edge_left_open(self, tmp_path):
        """Positive: a 1 h hole is filled like ingest; the edge is not extended."""
        cfg = _config(tmp_path)
        store = InformationStore(cfg.serving.forecast.store_dir)
        raw = _raw_frame()
        raw.loc[raw["timestamp"] == pd.Timestamp("2024-02-13 12:00Z"), "load_mw"] = (
            np.nan
        )
        raw.loc[raw["timestamp"] > pd.Timestamp("2024-02-14 05:00Z"), "load_mw"] = (
            np.nan
        )
        store.append(
            to_records(
                raw, KIND_ACTUAL, SOURCE_ENTSOE, pd.Timestamp("2024-02-14 09:00Z")
            )
        )
        snapshot = build_live_snapshot(
            cfg, cfg, D, pd.Timestamp("2024-02-14 10:00Z"), store
        )
        load = snapshot.series("load_mw")
        assert (
            load[pd.Timestamp("2024-02-13 12:00Z")]
            == load[pd.Timestamp("2024-02-13 11:00Z")]
        )
        assert load.dropna().index.max() == pd.Timestamp("2024-02-14 05:00Z")


class TestFillShortGaps:
    """The ingest gap rule, per series, inner gaps only."""

    def _series(self, values):
        index = pd.date_range("2024-01-01", periods=len(values), freq="h", tz="UTC")
        return pd.Series(values, index=index, dtype=float)

    def test_short_inner_runs_only(self):
        """Positive: runs of <= 2 inside are filled, a run of 3 is not."""
        series = self._series([1, np.nan, 3, np.nan, np.nan, np.nan, 7, np.nan, np.nan])
        filled = fill_short_gaps(series, 2, "ffill")
        assert filled.tolist()[:3] == [1, 1, 3]
        assert filled.iloc[3:6].isna().all()
        assert filled.iloc[7:].isna().all()  # the trailing edge stays open

    def test_interpolate(self):
        """Positive: linear interpolation between the neighbours."""
        filled = fill_short_gaps(self._series([1, np.nan, 3]), 2, "interpolate")
        assert filled.tolist() == [1, 2, 3]

    def test_unknown_method(self):
        """Negative: only the ingest methods are accepted."""
        with pytest.raises(ValueError, match="fill method"):
            fill_short_gaps(self._series([1, np.nan, 3]), 2, "bfill")


class TestCoverage:
    """Complete, stale within the bound, or missing."""

    def _snapshot(self, tmp_path, raw_store, **edits):
        cfg = _config(tmp_path)
        snapshot = build_archive_snapshot(cfg, cfg, D)
        frame = snapshot.raw.set_index("timestamp")
        for column, last in edits.items():
            if column in frame.columns:
                frame.loc[frame.index > pd.Timestamp(last), column] = np.nan
            else:
                weather = snapshot.weather["warsaw"].set_index("timestamp")
                weather.loc[weather.index > pd.Timestamp(last), "temperature_2m"] = (
                    np.nan
                )
                snapshot.weather["warsaw"] = weather.reset_index()
        snapshot.raw = frame.reset_index()
        return cfg, snapshot

    def test_complete(self, tmp_path, raw_store):
        """Positive: nothing behind, nothing stale."""
        cfg, snapshot = self._snapshot(tmp_path, raw_store)
        coverage = check_coverage(snapshot, cfg, NEEDED, 6)
        assert coverage.stale_hours == {}
        assert set(coverage.behind_hours.values()) == {0}

    def test_late_actual_within_the_bound_is_stale(self, tmp_path, raw_store):
        """Positive: load 3 h behind -> its leaf is featurised 3 h later."""
        cfg, snapshot = self._snapshot(tmp_path, raw_store, load_mw="2024-02-14 06:00Z")
        assert check_coverage(snapshot, cfg, NEEDED, 6).stale_hours == {"load": 3}

    def test_late_actual_beyond_the_bound_is_missing(self, tmp_path, raw_store):
        """Negative: 7 h behind with a 6 h bound names the series."""
        cfg, snapshot = self._snapshot(tmp_path, raw_store, load_mw="2024-02-14 02:00Z")
        with pytest.raises(MissingInputsError) as error:
            check_coverage(snapshot, cfg, NEEDED, 6)
        assert set(error.value.missing) == {"load_mw"}
        assert "7 h behind" in error.value.missing["load_mw"]

    def test_incomplete_prices_are_never_stale(self, tmp_path, raw_store):
        """Negative: one missing price hour of D-1 refuses the forecast."""
        cfg, snapshot = self._snapshot(
            tmp_path, raw_store, price_eur_mwh="2024-02-14 21:00Z"
        )
        with pytest.raises(MissingInputsError, match="price_eur_mwh"):
            check_coverage(snapshot, cfg, NEEDED, 6)

    def test_late_weather_is_missing(self, tmp_path, raw_store):
        """Negative: weather is never stale-shifted."""
        cfg, snapshot = self._snapshot(tmp_path, raw_store, weather="2024-02-14 08:00Z")
        with pytest.raises(MissingInputsError, match="warsaw__temperature_2m"):
            check_coverage(snapshot, cfg, NEEDED, 6)


class TestRequiredSeries:
    """Raw series behind the selected features."""

    def test_residual_series_expand_to_their_sources(self):
        """Positive: residual-load features need load, wind and solar."""
        schema = FeatureSchema(
            columns={
                "a": ColumnSpec(
                    name="a",
                    role=ColumnRole.FEATURE,
                    family="external.relative",
                    alignment="origin",
                    derived_from=["residual_load_mw"],
                ),
                "b": ColumnSpec(
                    name="b",
                    role=ColumnRole.FEATURE,
                    family="target.recent",
                    alignment="origin",
                    derived_from=["price_eur_mwh"],
                ),
            }
        )
        assert required_series(schema, ["a", "b", "horizon_step"]) == [
            "load_mw",
            "price_eur_mwh",
            "solar_mw",
            "wind_mw",
        ]

    def test_unselected_columns_need_nothing(self):
        """Negative: only the given columns count."""
        assert required_series(FeatureSchema(columns={}), ["x"]) == []


class TestPersistence:
    """Snapshots are written and read back unchanged."""

    def test_round_trip(self, tmp_path, raw_store):
        """Positive: raw, weather and meta survive."""
        cfg = _config(tmp_path)
        snapshot = build_archive_snapshot(cfg, cfg, D)
        path = save_snapshot(snapshot, cfg.serving.forecast.inputs_dir)
        assert path.name == "2024-02-15.parquet"
        back = load_snapshot(cfg.serving.forecast.inputs_dir, "archive", D)
        pd.testing.assert_frame_equal(back.raw, snapshot.raw)
        pd.testing.assert_frame_equal(
            back.weather["warsaw"], snapshot.weather["warsaw"]
        )
        assert back.meta == snapshot.meta

    def test_missing_snapshot_names_the_command(self, tmp_path):
        """Negative: no snapshot -> a hint how to build it."""
        with pytest.raises(FileNotFoundError, match="python -m src forecast"):
            load_snapshot(tmp_path, "live", D)
