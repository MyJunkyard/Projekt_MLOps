"""Unit tests for the serving input snapshot (inputs, coverage, snapshots).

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
from src.features.build import build_features
from src.ingestion.manifest import SOURCE_ENTSOE
from src.ingestion.weather.forecast import SOURCE_OPEN_METEO_FORECAST
from src.serving import coverage as coverage_module
from src.serving.coverage import (
    MissingInputsError,
    check_coverage,
    required_series,
    series_cutoffs,
)
from src.serving.inputs import (
    build_archive_snapshot,
    build_live_snapshot,
    fill_short_gaps,
)
from src.serving.snapshots import load_snapshot, save_snapshot
from src.store import KIND_ACTUAL, KIND_FORECAST, InformationStore, to_records
from tests.unit.serving._synthetic import (
    END,
    NEEDED,
    TZ,
    D,
    raw_frame,
    weather_frame,
)
from tests.unit.serving._synthetic import serving_config as _config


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


def _features_of_days(cfg, raw, weather, days) -> pd.DataFrame:
    """The feature rows of delivery days before D."""
    built, schema = build_features(
        raw,
        cfg.features,
        cfg.data.target_col,
        temporal=cfg.temporal,
        weather={"warsaw": weather},
        drop_na=False,
        tz=TZ,
    )
    rows = built[built[DELIVERY_DATE_COL].isin(days)]
    return rows[schema.feature_names()].astype(float).reset_index(drop=True)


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
            raw_frame()[raw_frame()["timestamp"] < day_start_utc([D], TZ)[0]].pipe(
                _with_placeholders, ["price_eur_mwh", "load_mw"]
            ),
            weather_frame(),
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
            coverage_module,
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

    def test_context_gives_the_encoder_days_their_features(
        self, tmp_path, raw_store
    ):
        """Positive: with 168 h of context the 7 days before D have theirs too."""
        cfg = _config(tmp_path)
        history = raw_frame()[raw_frame()["timestamp"] < day_start_utc([D], TZ)[0]]
        days = pd.date_range(D - pd.Timedelta(days=7), periods=7)
        full = _features_of_days(cfg, history, weather_frame(), days)

        snapshot = build_archive_snapshot(cfg, cfg, D, context_hours=168)
        mine = _features_of_days(cfg, snapshot.raw, snapshot.weather["warsaw"], days)
        assert len(mine) == 7 * 24
        assert not mine.isna().any().any()
        pd.testing.assert_frame_equal(mine, full, rtol=1e-9)
        assert snapshot.meta["context_hours"] == 168

        narrow = build_archive_snapshot(cfg, cfg, D)
        short = _features_of_days(cfg, narrow.raw, narrow.weather["warsaw"], days)
        assert short.isna().any().any()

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
    raw = raw_frame()
    raw.loc[raw["timestamp"] > actual_end, "load_mw"] = np.nan
    store.append(to_records(raw, KIND_ACTUAL, SOURCE_ENTSOE, knowledge))
    weather = weather_frame().rename(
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
        raw = raw_frame()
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

    def test_live_fill_follows_the_serving_setting(self, tmp_path):
        """Negative: ``serving.forecast.max_fill_hours: 0`` leaves the hole."""
        cfg = _config(tmp_path)
        cfg.serving.forecast.max_fill_hours = 0
        store = InformationStore(cfg.serving.forecast.store_dir)
        raw = raw_frame()
        hole = pd.Timestamp("2024-02-13 12:00Z")
        raw.loc[raw["timestamp"] == hole, "load_mw"] = np.nan
        store.append(
            to_records(
                raw, KIND_ACTUAL, SOURCE_ENTSOE, pd.Timestamp("2024-02-14 09:00Z")
            )
        )
        snapshot = build_live_snapshot(
            cfg, cfg, D, pd.Timestamp("2024-02-14 10:00Z"), store
        )
        assert np.isnan(snapshot.series("load_mw")[hole])


class TestFillShortGaps:
    """The live gap rule, per series, inner gaps only."""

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

    def test_late_weather_within_the_bound_is_stale(self, tmp_path, raw_store):
        """Positive: weather 1 h behind (always so before the origin) is shifted."""
        cfg, snapshot = self._snapshot(tmp_path, raw_store, weather="2024-02-14 08:00Z")
        assert check_coverage(snapshot, cfg, NEEDED, 6).stale_hours == {"weather": 1}

    def test_late_weather_beyond_the_bound_is_missing(self, tmp_path, raw_store):
        """Negative: weather 9 h behind with a 6 h bound names the series."""
        cfg, snapshot = self._snapshot(tmp_path, raw_store, weather="2024-02-14 00:00Z")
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
        inputs_dir = cfg.serving.forecast.inputs_dir
        path = save_snapshot(snapshot, inputs_dir, "xgboost")
        assert path.parts[-3:] == ("archive", "xgboost", "2024-02-15.parquet")
        back = load_snapshot(inputs_dir, "archive", "xgboost", D)
        pd.testing.assert_frame_equal(back.raw, snapshot.raw)
        pd.testing.assert_frame_equal(
            back.weather["warsaw"], snapshot.weather["warsaw"]
        )
        assert back.meta == snapshot.meta

    def test_model_types_do_not_share_a_snapshot(self, tmp_path, raw_store):
        """Negative: another type's snapshot of the day is neither read nor replaced."""
        cfg = _config(tmp_path)
        narrow = build_archive_snapshot(cfg, cfg, D)
        wide = build_archive_snapshot(cfg, cfg, D, context_hours=168)
        save_snapshot(narrow, tmp_path / "inputs", "xgboost")
        with pytest.raises(FileNotFoundError, match="tft"):
            load_snapshot(tmp_path / "inputs", "archive", "tft", D)
        save_snapshot(wide, tmp_path / "inputs", "tft")
        back = load_snapshot(tmp_path / "inputs", "archive", "xgboost", D)
        assert len(back.raw) == len(narrow.raw) == len(wide.raw) - 168

    def test_missing_snapshot_names_the_command(self, tmp_path):
        """Negative: no snapshot -> a hint how to build it."""
        with pytest.raises(
            FileNotFoundError, match="python -m src forecast .*--model-type lstm"
        ):
            load_snapshot(tmp_path, "live", "lstm", D)
