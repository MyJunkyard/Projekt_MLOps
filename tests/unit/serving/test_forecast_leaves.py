"""Serving with ``forecast.*`` leaves: snapshots, coverage, store groups, parity.

Synthetic raw store with wind/solar and the forecast caches
(``_synthetic.write_raw_store(forecast=True)``); MLflow and the network are
never touched.
"""

from unittest import mock

import numpy as np
import pandas as pd
import pytest

from src.common.clock import DELIVERY_DATE_COL, SLOT_COL
from src.ingestion.forecasts.previous_runs import (
    previous_runs_source,
    proper_lead_hours,
)
from src.modeling.horizon import assemble_grid, predict_origins
from src.serving.coverage import (
    Coverage,
    MissingInputsError,
    check_coverage,
    required_series,
)
from src.serving.forecast import forecast_day, forecast_layout
from src.serving.inputs import build_archive_snapshot, build_live_snapshot
from src.serving.snapshots import load_snapshot, save_snapshot
from src.store import KIND_ACTUAL, KIND_FORECAST, InformationStore, to_records
from src.store import fetch as store_fetch
from src.store.fetch import complete_hours, fetch_groups, fetch_window
from tests.unit.serving._synthetic import (
    D,
    forecast_inputs,
    full_features,
    raw_frame,
    served_model,
    serving_config,
    weather_frame,
    write_raw_store,
)

NO_STALE = Coverage(stale_hours={}, behind_hours={})


@pytest.fixture
def forecast_store(tmp_path):
    """The synthetic raw store with wind/solar and the forecast caches."""
    return write_raw_store(tmp_path / "raw", forecast=True)


def _reference(served) -> np.ndarray:
    """The evaluation-path forecast of origin D (sorted by lead, slot)."""
    frame, _ = full_features(served.run_cfg)
    layout = forecast_layout(served)
    if served.strategy == "single_step":
        rows = frame[frame[DELIVERY_DATE_COL] == D].sort_values(SLOT_COL)
        return served.model.predict(rows[served.feature_cols])
    from src.serving import forecast as forecast_module

    grid = assemble_grid(
        frame,
        served.base_cols,
        served.schema,
        served.run_cfg.data.target_col,
        layout,
        forecast_module._scoring_split(served.run_cfg, D),
    )
    position = grid.origin_dates.get_loc(D)
    X_steps = [X.iloc[[position]].reset_index(drop=True) for X in grid.X_steps]
    return predict_origins(served.model, served.strategy, X_steps, served.feature_cols)[
        0
    ]


class TestParity:
    @pytest.mark.parametrize("strategy", ["shared", "direct", "single_step"])
    def test_archive_forecast_equals_evaluation(
        self, tmp_path, forecast_store, strategy
    ):
        """Positive: forecast features of D built from the snapshot == superset."""
        served = served_model(tmp_path, strategy, 24, forecast=True)
        assert any(c.startswith("implied_") for c in served.feature_cols)
        snapshot = build_archive_snapshot(served.run_cfg, served.run_cfg, D)
        result = forecast_day(served, snapshot, NO_STALE)
        served_points = result.points.set_index([DELIVERY_DATE_COL, SLOT_COL])
        np.testing.assert_allclose(
            served_points.sort_index()["price_eur_mwh"].to_numpy(),
            np.asarray(_reference(served)),
            rtol=1e-9,
        )


class TestCoverage:
    def test_forecast_series_are_required(self, tmp_path):
        """Positive: the forecast inputs appear with their prefix."""
        served = served_model(tmp_path, forecast=True)
        names = required_series(served.schema, served.base_cols)
        assert "forecast:load_mw" in names
        assert "forecast:warsaw__wind_speed_10m" in names
        assert {"load_mw", "wind_mw", "solar_mw"} <= set(names)

    def test_complete_snapshot_passes(self, tmp_path, forecast_store):
        served = served_model(tmp_path, forecast=True)
        snapshot = build_archive_snapshot(served.run_cfg, served.run_cfg, D)
        names = required_series(served.schema, served.base_cols)
        assert check_coverage(snapshot, served.run_cfg, names, 6).stale_hours == {}

    def test_missing_hour_of_d_refuses(self, tmp_path, forecast_store):
        """Negative: a forecast cannot be stale-shifted; one missing hour refuses."""
        served = served_model(tmp_path, forecast=True)
        snapshot = build_archive_snapshot(served.run_cfg, served.run_cfg, D)
        load = snapshot.forecasts.load
        load.loc[load["timestamp"] == pd.Timestamp("2024-02-15 10:00Z"), "load_mw"] = (
            np.nan
        )
        names = required_series(served.schema, served.base_cols)
        with pytest.raises(MissingInputsError) as error:
            check_coverage(snapshot, served.run_cfg, names, 6)
        assert "1 of the 24 hours" in error.value.missing["forecast:load_mw"]

    def test_short_proxy_history_refuses(self, tmp_path, forecast_store):
        """Negative: the capacity factors need half their window of past forecasts."""
        served = served_model(tmp_path, forecast=True)
        snapshot = build_archive_snapshot(served.run_cfg, served.run_cfg, D)
        weather = snapshot.forecasts.weather["warsaw"]
        weather.loc[
            weather["timestamp"] < pd.Timestamp("2024-02-13 00:00Z"), "cloud_cover"
        ] = np.nan
        names = required_series(served.schema, served.base_cols)
        with pytest.raises(MissingInputsError) as error:
            check_coverage(snapshot, served.run_cfg, names, 6)
        assert "history" in error.value.missing["forecast:warsaw__cloud_cover"]


class TestSnapshotPersistence:
    def test_round_trip_keeps_the_forecasts(self, tmp_path, forecast_store):
        """Positive: forecasts saved beside the snapshot and read back."""
        served = served_model(tmp_path, forecast=True)
        snapshot = build_archive_snapshot(served.run_cfg, served.run_cfg, D)
        save_snapshot(snapshot, tmp_path / "inputs", "xgboost")
        loaded = load_snapshot(tmp_path / "inputs", "archive", "xgboost", D)
        pd.testing.assert_frame_equal(
            loaded.forecasts.load.reset_index(drop=True),
            snapshot.forecasts.load.reset_index(drop=True),
            check_dtype=False,
        )
        assert list(loaded.forecasts.weather) == ["warsaw"]
        assert len(loaded.raw) == len(snapshot.raw)


class TestLiveSnapshot:
    def _store(self, tmp_path, cfg, known):
        store = InformationStore(cfg.serving.forecast.store_dir)
        store.append(
            to_records(raw_frame(generation=True), KIND_ACTUAL, "entsoe", known)
        )
        observed = weather_frame().rename(
            columns={"temperature_2m": "warsaw__temperature_2m"}
        )
        store.append(to_records(observed, KIND_FORECAST, "openmeteo_forecast", known))
        inputs = forecast_inputs()
        prev = inputs.weather["warsaw"].rename(
            columns=lambda c: c if c == "timestamp" else f"warsaw__{c}"
        )
        store.append(
            to_records(prev, KIND_FORECAST, previous_runs_source("jma_gsm", 2), known)
        )
        store.append(to_records(inputs.load, KIND_FORECAST, "entsoe", known))
        return store

    def test_forecasts_read_from_the_store(self, tmp_path):
        """Positive: the newest vintage before the decision time is the input."""
        served = served_model(tmp_path, forecast=True)
        store = self._store(tmp_path, served.run_cfg, pd.Timestamp("2024-02-14 09:00Z"))
        snapshot = build_live_snapshot(
            served.run_cfg,
            served.run_cfg,
            D,
            decision_time=pd.Timestamp("2024-02-14 10:00Z"),
            store=store,
        )
        load = snapshot.series("forecast:load_mw")
        assert load.loc["2024-02-15 10:00Z"] == pytest.approx(
            forecast_inputs()
            .load.set_index("timestamp")
            .loc["2024-02-15 10:00Z", "load_mw"]
        )
        assert snapshot.series("forecast:warsaw__cloud_cover").notna().sum() > 24 * 7

    def test_vintage_after_the_decision_is_invisible(self, tmp_path):
        """Negative: a forecast fetched after the decision time is not an input."""
        served = served_model(tmp_path, forecast=True)
        store = self._store(tmp_path, served.run_cfg, pd.Timestamp("2024-02-14 11:30Z"))
        snapshot = build_live_snapshot(
            served.run_cfg,
            served.run_cfg,
            D,
            decision_time=pd.Timestamp("2024-02-14 10:00Z"),
            store=store,
        )
        assert snapshot.series("forecast:load_mw").dropna().empty


class TestStoreGroups:
    def test_groups_follow_the_feature_tree(self, tmp_path):
        """Positive: previous runs per location and the load forecast, once."""
        cfg = serving_config(tmp_path, forecast=True)
        names = [g.name for g in fetch_groups(cfg, collect=False)]
        assert "forecast:previous_runs:warsaw" in names
        assert names.count("forecast:load") == 1
        assert "forecast:wind_solar" not in names
        collected = [g.name for g in fetch_groups(cfg)]
        assert collected.count("forecast:load") == 1
        assert "forecast:wind_solar" in collected

    def test_without_forecast_leaves_no_input_groups(self, tmp_path):
        """Negative: a model without forecast leaves fetches none."""
        cfg = serving_config(tmp_path)
        names = [g.name for g in fetch_groups(cfg, collect=False)]
        assert not any(n.startswith("forecast:") for n in names)

    def test_previous_runs_group_drops_fallback_hours(self, tmp_path):
        """Negative: hours whose day-2 run does not exist yet are not stored."""
        cfg = serving_config(tmp_path, forecast=True)
        group = next(
            g for g in fetch_groups(cfg, collect=False) if "previous_runs" in g.name
        )
        frame = forecast_inputs().weather["warsaw"]
        last_run = pd.Timestamp("2024-02-13 06:00Z")
        with (
            mock.patch.object(
                store_fetch, "download_previous_runs", return_value=frame
            ),
            mock.patch.object(
                store_fetch,
                "model_last_run",
                return_value=(last_run, pd.Timedelta(hours=6)),
            ),
        ):
            out = group.download(fetch_window(cfg, pd.Timestamp("2024-02-14 10:00Z")))
        assert out["timestamp"].max() == pd.Timestamp("2024-02-15 11:00Z")
        assert "warsaw__cloud_cover" in out.columns
        assert group.source == "openmeteo_previous_runs_jma_gsm_day2"


class TestProperLeadHours:
    def test_intended_run_must_exist(self):
        stamps = pd.Series(
            pd.date_range("2024-02-15 00:00", periods=24, freq="h", tz="UTC")
        )
        keep = proper_lead_hours(
            stamps, 2, pd.Timestamp("2024-02-13 12:00Z"), pd.Timedelta(hours=6)
        )
        # 2024-02-15 17:59 - 2 days -> run 2024-02-13 12:00: kept; 18:00 -> 18Z: not.
        assert keep.sum() == 18


class TestCompleteHoursResolutionSwitch:
    def test_hourly_then_quarter_hourly_both_kept(self):
        """Positive: the step is inferred per day (the 2024 ENTSO-E switch)."""
        hourly = pd.date_range("2024-01-01", periods=48, freq="h", tz="UTC")
        quarter = pd.date_range("2024-01-03", periods=96 * 3, freq="15min", tz="UTC")
        frame = pd.DataFrame(
            {"v": np.ones(len(hourly) + len(quarter))}, index=hourly.append(quarter)
        )
        out = complete_hours(frame)
        assert len(out) == 48 + 72
