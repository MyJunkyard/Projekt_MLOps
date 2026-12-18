"""Unit tests for serving/forecast.py — the day-ahead forecast of one day.

Parity is the main property: a forecast from an archive snapshot equals what
the evaluation path computes for the same origin from the full history. The
models are deterministic linear stand-ins reading every feature.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from src.common.clock import DELIVERY_DATE_COL, SLOT_COL
from src.config.models import PipelineConfig
from src.modeling.bundle import build_horizon_bundle
from src.modeling.horizon import (
    StepLayout,
    assemble_grid,
    predict_origins,
)
from src.modeling.sequence import build_sequence_samples
from src.serving import forecast as forecast_module
from src.serving.coverage import Coverage, MissingInputsError, check_coverage
from src.serving.forecast import (
    UnservableModelError,
    append_log,
    check_servable,
    forecast_day,
    forecast_layout,
    forecast_snapshot,
    predict_day,
    read_forecast_log,
    run_forecast,
    stale_config,
    to_market_hours,
    tomorrow,
)
from src.serving.inputs import build_archive_snapshot
from src.serving.registry import ServedModel
from src.serving.snapshots import load_snapshot
from src.store import KIND_ACTUAL, KIND_FORECAST, InformationStore, to_records
from tests.unit.serving._synthetic import (
    NEEDED,
    TZ,
    D,
    full_features,
    raw_frame,
    served_model,
    serving_config,
    weather_frame,
    write_raw_store,
)

NO_STALE = Coverage(stale_hours={}, behind_hours={})


def _reference(served: ServedModel, run_cfg: PipelineConfig | None = None) -> pd.Series:
    """The evaluation-path forecast of origin D, keyed by (delivery_date, slot)."""
    run_cfg = run_cfg or served.run_cfg
    frame, _ = full_features(run_cfg)
    layout = forecast_layout(served)
    if served.strategy == "single_step":
        rows = frame[frame[DELIVERY_DATE_COL] == D].sort_values(SLOT_COL)
        values = served.model.predict(rows[served.feature_cols])
    else:
        grid = assemble_grid(
            frame,
            served.base_cols,
            served.schema,
            run_cfg.data.target_col,
            layout,
            forecast_module._scoring_split(run_cfg, D),
        )
        position = grid.origin_dates.get_loc(D)
        X_steps = [X.iloc[[position]].reset_index(drop=True) for X in grid.X_steps]
        values = predict_origins(
            served.model, served.strategy, X_steps, served.feature_cols
        )[0]
    index = pd.MultiIndex.from_arrays(
        [D + pd.to_timedelta(layout.lead, unit="D"), layout.slot],
        names=[DELIVERY_DATE_COL, SLOT_COL],
    )
    return pd.Series(values, index=index)


def _served_points(result) -> pd.Series:
    return result.points.set_index([DELIVERY_DATE_COL, SLOT_COL])["price_eur_mwh"]


class TestParity:
    """A served forecast equals the evaluation path's for the same origin."""

    @pytest.mark.parametrize(
        ("strategy", "horizon"),
        [("shared", 24), ("shared", 48), ("direct", 24), ("single_step", 24)],
    )
    def test_archive_forecast_equals_evaluation(
        self, tmp_path, raw_store, strategy, horizon
    ):
        """Positive: same features, same model, same numbers."""
        served = served_model(tmp_path, strategy, horizon)
        snapshot = build_archive_snapshot(served.run_cfg, served.run_cfg, D)
        result = forecast_day(served, snapshot, NO_STALE)
        reference = _reference(served)
        served_points = _served_points(result)
        assert len(served_points) == horizon
        pd.testing.assert_series_equal(
            served_points.sort_index(),
            reference.sort_index().rename("price_eur_mwh"),
            rtol=1e-9,
            check_index_type=False,
        )

    def test_stale_leaf_is_featurised_with_the_longer_lag(self, tmp_path, raw_store):
        """Positive: load 2 h late == the model fed features of a lag-3 config."""
        served = served_model(tmp_path)
        snapshot = build_archive_snapshot(served.run_cfg, served.run_cfg, D)
        frame = snapshot.raw.set_index("timestamp")
        frame.loc[frame.index > pd.Timestamp("2024-02-14 07:00Z"), "load_mw"] = np.nan
        snapshot.raw = frame.reset_index()
        coverage = check_coverage(snapshot, served.run_cfg, NEEDED, 6)
        assert coverage.stale_hours == {"load": 2}
        result = forecast_day(served, snapshot, coverage)
        reference = _reference(served, stale_config(served.run_cfg, {"load": 2}))
        np.testing.assert_allclose(
            _served_points(result).sort_index().to_numpy(),
            reference.sort_index().to_numpy(),
            rtol=1e-9,
        )
        assert result.stale_hours == {"load": 2}

    def test_stale_weather_is_featurised_with_the_longer_lag(self, tmp_path, raw_store):
        """Positive: weather 2 h late == features of a weather lag of 3 h."""
        served = served_model(tmp_path)
        snapshot = build_archive_snapshot(served.run_cfg, served.run_cfg, D)
        weather = snapshot.weather["warsaw"].set_index("timestamp")
        late = weather.index > pd.Timestamp("2024-02-14 07:00Z")
        weather.loc[late, "temperature_2m"] = np.nan
        snapshot.weather["warsaw"] = weather.reset_index()
        coverage = check_coverage(snapshot, served.run_cfg, NEEDED, 6)
        assert coverage.stale_hours == {"weather": 2}
        result = forecast_day(served, snapshot, coverage)
        reference = _reference(served, stale_config(served.run_cfg, {"weather": 2}))
        np.testing.assert_allclose(
            _served_points(result).sort_index().to_numpy(),
            reference.sort_index().to_numpy(),
            rtol=1e-9,
        )

    def test_gap_inside_the_history_names_the_series(self, tmp_path, raw_store):
        """Negative: a 6 h hole in load inside a window -> MissingInputsError."""
        served = served_model(tmp_path)
        snapshot = build_archive_snapshot(served.run_cfg, served.run_cfg, D)
        frame = snapshot.raw.set_index("timestamp")
        hole = (frame.index >= pd.Timestamp("2024-02-13 12:00Z")) & (
            frame.index < pd.Timestamp("2024-02-13 18:00Z")
        )
        frame.loc[hole, "load_mw"] = np.nan
        snapshot.raw = frame.reset_index()
        with pytest.raises(MissingInputsError) as error:
            forecast_day(served, snapshot, NO_STALE)
        assert "load_mw" in error.value.missing


def _sequence_reference(served: ServedModel, frame: pd.DataFrame) -> np.ndarray:
    """Evaluate's forecast of origin D: test-split samples of the full history."""
    bundle = build_horizon_bundle(
        frame, served.base_cols, served.schema, served.run_cfg
    )
    samples = build_sequence_samples(
        bundle, 2, served.encoder_length, served.run_cfg.data.target_col
    )
    position = pd.DatetimeIndex(bundle.parts[2].origin_dates).get_loc(D)
    return served.model.predict(samples)[position]


def _sequence_snapshot(served: ServedModel, context_hours: int | None = None):
    """The archive snapshot of D with the model's encoder window."""
    hours = served.context_hours if context_hours is None else context_hours
    return build_archive_snapshot(served.run_cfg, served.run_cfg, D, hours)


def _served_values(result) -> np.ndarray:
    return _served_points(result).sort_index().to_numpy()


class TestSequenceParity:
    """A sequence model's served forecast equals evaluate's for the same origin."""

    def test_context_is_the_encoder_in_whole_days(self, tmp_path):
        """Positive: 168 rows -> 168 h, 36 rows -> 48 h; tabular models 0."""
        assert served_model(tmp_path, "native").context_hours == 168
        assert served_model(tmp_path, "native", encoder_length=36).context_hours == 48
        assert served_model(tmp_path).context_hours == 0

    @pytest.mark.parametrize("forecast", [False, True])
    def test_archive_forecast_equals_evaluation(self, tmp_path, forecast):
        """Positive: with and without the forecast.* inputs."""
        write_raw_store(tmp_path / "raw", forecast=forecast)
        served = served_model(tmp_path, "native", forecast=forecast)
        result = forecast_day(served, _sequence_snapshot(served), NO_STALE)
        frame, _ = full_features(served.run_cfg)
        np.testing.assert_allclose(
            _served_values(result), _sequence_reference(served, frame), rtol=1e-9
        )
        assert result.encoder_filled == {}

    def test_run_forecast_builds_the_encoder_window(self, tmp_path, raw_store):
        """Positive: the archive run widens the window by the encoder days."""
        served = served_model(tmp_path, "native")
        cfg = serving_config(tmp_path)
        result = run_forecast(cfg, served, D, inputs="archive")
        snapshot = load_snapshot(cfg.serving.forecast.inputs_dir, "archive", "lstm", D)
        assert snapshot.meta["context_hours"] == 168
        frame, _ = full_features(served.run_cfg)
        np.testing.assert_allclose(
            _served_values(result), _sequence_reference(served, frame), rtol=1e-9
        )
        log = read_forecast_log(tmp_path / "forecasts", D)
        assert set(log["encoder_filled"]) == {"{}"}

    def test_window_one_day_short_is_refused(self, tmp_path, raw_store):
        """Negative: no forecast from an encoder without its own lookback."""
        served = served_model(tmp_path, "native")
        cfg = serving_config(tmp_path)
        snapshot = _sequence_snapshot(served, served.context_hours - 24)
        with pytest.raises(MissingInputsError) as error:
            forecast_snapshot(cfg, served, snapshot)
        assert "history" in error.value.missing
        assert "--model-type lstm" in error.value.missing["history"]

    def test_tabular_snapshot_is_refused(self, tmp_path, raw_store):
        """Negative: an xgboost-sized snapshot cannot serve the LSTM."""
        served = served_model(tmp_path, "native")
        cfg = serving_config(tmp_path)
        with pytest.raises(MissingInputsError, match="encoder"):
            forecast_snapshot(cfg, served, _sequence_snapshot(served, 0))

    def test_stale_leaf_shifts_only_the_rows_of_d(self, tmp_path, raw_store):
        """Positive: encoder rows nominal, D's rows with the longer lag."""
        served = served_model(tmp_path, "native")
        snapshot = _sequence_snapshot(served)
        frame = snapshot.raw.set_index("timestamp")
        frame.loc[frame.index > pd.Timestamp("2024-02-14 07:00Z"), "load_mw"] = np.nan
        snapshot.raw = frame.reset_index()
        coverage = check_coverage(snapshot, served.run_cfg, NEEDED, 6)
        assert coverage.stale_hours == {"load": 2}
        result = forecast_day(served, snapshot, coverage)
        nominal, _ = full_features(served.run_cfg)
        shifted, _ = full_features(stale_config(served.run_cfg, {"load": 2}))
        expected = pd.concat(
            [
                nominal.loc[nominal[DELIVERY_DATE_COL] < D],
                shifted.loc[shifted[DELIVERY_DATE_COL] >= D],
            ],
            ignore_index=True,
        )
        np.testing.assert_allclose(
            _served_values(result), _sequence_reference(served, expected), rtol=1e-9
        )
        every_row = _sequence_reference(served, shifted)
        assert not np.allclose(_served_values(result), every_row)


class TestEncoderCheck:
    """Gaps before D: refused or filled as in training, never unnoticed."""

    def _frame(self, served: ServedModel) -> pd.DataFrame:
        frame, _ = full_features(served.run_cfg)
        return frame.loc[frame[DELIVERY_DATE_COL] <= D].reset_index(drop=True)

    def _rows(self, frame: pd.DataFrame, day: str, slots: range) -> pd.Series:
        return (frame[DELIVERY_DATE_COL] == pd.Timestamp(day)) & frame[SLOT_COL].isin(
            slots
        )

    def test_feature_gap_is_filled_as_in_training_and_reported(self, tmp_path):
        """Positive: same forecast as evaluate on the same gap; hours named."""
        served = served_model(tmp_path, "native")
        frame = self._frame(served)
        column = next(c for c in served.base_cols if c.startswith("warsaw__"))
        gap = self._rows(frame, "2024-02-12", range(3, 8))
        frame.loc[gap, column] = np.nan
        values, filled = predict_day(served, frame, D)
        np.testing.assert_allclose(
            values, _sequence_reference(served, frame), rtol=1e-9
        )
        assert list(filled) == ["warsaw__temperature_2m"]
        assert filled["warsaw__temperature_2m"] == sorted(
            ts.isoformat() for ts in frame.loc[gap, "timestamp"]
        )

    def test_missing_encoder_price_is_refused(self, tmp_path):
        """Negative: every price before D is published at the origin."""
        served = served_model(tmp_path, "native")
        frame = self._frame(served)
        frame.loc[self._rows(frame, "2024-02-13", range(5, 6)), "price_eur_mwh"] = (
            np.nan
        )
        with pytest.raises(MissingInputsError) as error:
            predict_day(served, frame, D)
        assert "price_eur_mwh" in error.value.missing

    def test_feature_without_any_value_is_refused(self, tmp_path):
        """Negative: nothing to fill from."""
        served = served_model(tmp_path, "native")
        frame = self._frame(served)
        column = next(c for c in served.base_cols if c.startswith("warsaw__"))
        frame.loc[frame[DELIVERY_DATE_COL] < D, column] = np.nan
        with pytest.raises(MissingInputsError) as error:
            predict_day(served, frame, D)
        assert "warsaw__temperature_2m" in error.value.missing

    def test_missing_encoder_rows_are_refused(self, tmp_path):
        """Negative: the frame starts inside the encoder."""
        served = served_model(tmp_path, "native")
        frame = self._frame(served)
        frame = frame.loc[frame[DELIVERY_DATE_COL] >= pd.Timestamp("2024-02-10")]
        with pytest.raises(MissingInputsError, match="encoder hours"):
            predict_day(served, frame, D)


class TestStaleConfig:
    """The stale shift raises only the named leaves' lags."""

    def test_raises_the_named_leaf(self, tmp_path):
        """Positive: load 1 h -> 4 h; the weather lag is untouched."""
        cfg = serving_config(tmp_path)
        shifted = stale_config(cfg, {"load": 3})
        assert shifted.features.external.load.availability_lag_hours == 4
        assert shifted.features.weather.availability_lag_hours == 1

    def test_raises_the_weather_lag(self, tmp_path):
        """Positive: the weather leaf has its own lag."""
        cfg = serving_config(tmp_path)
        shifted = stale_config(cfg, {"weather": 2, "load": 1})
        assert shifted.features.weather.availability_lag_hours == 3
        assert shifted.features.external.load.availability_lag_hours == 2

    def test_no_stale_leaf_keeps_the_config(self, tmp_path):
        """Negative: nothing stale, nothing changed."""
        cfg = serving_config(tmp_path)
        assert stale_config(cfg, {}) is cfg


class TestMarketHours:
    """24 normalised slots become the day's real hours."""

    def _layout(self, days: int = 1) -> StepLayout:
        steps = np.arange(24 * days)
        return StepLayout("hourly", steps // 24, steps % 24)

    def test_normal_day_has_24_hours(self):
        """Positive: one point per slot, in UTC order."""
        points = to_market_hours(D, self._layout(), np.arange(24.0), TZ)
        assert len(points) == 24
        assert points["timestamp_utc"].iloc[0] == pd.Timestamp("2024-02-14 23:00Z")

    def test_spring_day_has_23_hours(self):
        """Negative: the interpolated slot 2 has no market hour."""
        points = to_market_hours(
            pd.Timestamp("2024-03-31"), self._layout(), np.arange(24.0), TZ
        )
        assert len(points) == 23
        assert 2 not in points[SLOT_COL].tolist()

    def test_autumn_day_has_25_hours(self):
        """Positive: both 02:00 hours carry the slot-2 forecast."""
        points = to_market_hours(
            pd.Timestamp("2024-10-27"), self._layout(), np.arange(24.0), TZ
        )
        assert len(points) == 25
        twice = points[points[SLOT_COL] == 2]
        assert len(twice) == 2
        assert twice["price_eur_mwh"].tolist() == [2.0, 2.0]
        assert twice["timestamp_utc"].diff().iloc[1] == pd.Timedelta(hours=1)

    def test_two_lead_days(self):
        """Positive: H = 48 covers D and D + 1."""
        points = to_market_hours(D, self._layout(2), np.arange(48.0), TZ)
        assert points[DELIVERY_DATE_COL].nunique() == 2
        assert len(points) == 48


class TestServable:
    """The served scope."""

    @pytest.mark.parametrize("strategy", ["single_step", "shared", "direct", "native"])
    def test_hourly_strategies_served(self, tmp_path, strategy):
        """Positive: every hourly strategy, sequence models included."""
        check_servable(served_model(tmp_path, strategy))

    def test_daily_models_refused(self, tmp_path):
        """Negative: only hourly runs are served."""
        served = served_model(tmp_path)
        cfg = served.run_cfg.model_copy(
            update={
                "temporal": served.run_cfg.temporal.model_copy(
                    update={"resolution": "daily", "horizon": 7}
                )
            }
        )
        with pytest.raises(UnservableModelError, match="hourly"):
            check_servable(served.__class__(**{**served.__dict__, "run_cfg": cfg}))


class TestLog:
    """The forecast log."""

    def _result(self, tmp_path, raw_store, served=None):
        served = served or served_model(tmp_path)
        snapshot = build_archive_snapshot(served.run_cfg, served.run_cfg, D)
        return forecast_day(served, snapshot, NO_STALE)

    def test_rerun_replaces_the_same_forecast(self, tmp_path, raw_store):
        """Positive: the reader keeps one forecast per model version and builder."""
        result = self._result(tmp_path, raw_store)
        first = append_log(result, tmp_path / "log")
        second = append_log(result, tmp_path / "log")
        assert first != second
        log = read_forecast_log(tmp_path / "log", D)
        assert len(log) == 24
        assert log["created_at"].nunique() == 1
        newest = pd.read_parquet(second)["created_at"].iloc[0]
        assert log["created_at"].iloc[0] == newest
        assert json.loads(log["stale_hours"].iloc[0]) == {}
        assert set(log["builder"]) == {"archive"}

    def test_another_version_is_kept_alongside(self, tmp_path, raw_store):
        """Positive: a second model version adds its own rows."""
        result = self._result(tmp_path, raw_store)
        append_log(result, tmp_path / "log")
        other = result.__class__(**{**result.__dict__, "model_version": "8"})
        append_log(other, tmp_path / "log")
        log = read_forecast_log(tmp_path / "log", D)
        assert sorted(log["model_version"].unique()) == ["7", "8"]

    def test_concurrent_writers_keep_every_forecast(self, tmp_path, raw_store):
        """Negative: model types logged at the same time never overwrite."""
        result = self._result(tmp_path, raw_store)
        results = [
            result.__class__(**{**result.__dict__, "model_type": name})
            for name in ("xgboost", "lstm", "tft", "catboost")
        ]
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda r: append_log(r, tmp_path / "log"), results))
        log = read_forecast_log(tmp_path / "log", D)
        expected = ["catboost", "lstm", "tft", "xgboost"]
        assert sorted(log["model_type"].unique()) == expected
        assert len(log) == 4 * 24
        assert not list((tmp_path / "log").rglob("*.tmp"))

    def test_legacy_day_file_is_read(self, tmp_path, raw_store):
        """Positive: a ``{D}.parquet`` from the single-file layout still counts."""
        result = self._result(tmp_path, raw_store)
        path = append_log(result, tmp_path / "log")
        legacy = pd.read_parquet(path).assign(model_version="6")
        legacy.to_parquet(tmp_path / "log" / "2024-02-15.parquet", index=False)
        log = read_forecast_log(tmp_path / "log", D)
        assert sorted(log["model_version"].unique()) == ["6", "7"]

    def test_nothing_logged(self, tmp_path):
        """Edge: a day without forecasts reads as an empty frame."""
        assert read_forecast_log(tmp_path / "log", D).empty


class TestRunForecast:
    """Inputs -> coverage -> forecast -> log."""

    def test_archive_run_writes_snapshot_and_log(self, tmp_path, raw_store):
        """Positive: both artifacts exist and the forecast has 24 hours."""
        served = served_model(tmp_path)
        cfg = serving_config(tmp_path)
        result = run_forecast(cfg, served, D, inputs="archive")
        assert len(result.points) == 24
        inputs_dir = cfg.serving.forecast.inputs_dir
        assert load_snapshot(inputs_dir, "archive", served.model_type, D).meta
        assert len(read_forecast_log(tmp_path / "forecasts", D)) == 24

    def test_live_run_from_the_store(self, tmp_path):
        """Positive: a store complete at the origin gives the same forecast."""
        served = served_model(tmp_path)
        cfg = serving_config(tmp_path)
        store = InformationStore(cfg.serving.forecast.store_dir)
        known = pd.Timestamp("2024-02-14 11:00Z")
        store.append(to_records(raw_frame(), KIND_ACTUAL, "entsoe", known))
        weather = weather_frame().rename(
            columns={"temperature_2m": "warsaw__temperature_2m"}
        )
        store.append(to_records(weather, KIND_FORECAST, "openmeteo_forecast", known))
        result = run_forecast(
            cfg, served, D, inputs="live", fetch=False, decision_time=known, store=store
        )
        assert result.builder == "live"
        np.testing.assert_allclose(
            _served_points(result).sort_index().to_numpy(),
            _reference(served).sort_index().to_numpy(),
            rtol=1e-9,
        )

    def test_incomplete_live_inputs_raise(self, tmp_path):
        """Negative: an empty store is no information set."""
        served = served_model(tmp_path)
        cfg = serving_config(tmp_path)
        with pytest.raises(MissingInputsError):
            run_forecast(cfg, served, D, inputs="live", fetch=False)

    def test_live_run_fetches_first(self, tmp_path):
        """Positive: the store is filled before the snapshot is taken."""
        served = served_model(tmp_path)
        cfg = serving_config(tmp_path)
        with (
            mock.patch.object(forecast_module, "run_fetch") as fetch,
            pytest.raises(MissingInputsError),
        ):
            fetch.return_value.failed = True
            fetch.return_value.log = pd.DataFrame({"status": ["error"], "group": ["x"]})
            run_forecast(cfg, served, D, inputs="live")
        fetch.assert_called_once()
        groups = [g.name for g in fetch.call_args.args[2]]
        assert not any(name.startswith("forecast:") for name in groups)


class TestTomorrow:
    """The default delivery day."""

    def test_next_local_day(self, tmp_path):
        """Positive: 23:30 UTC on Feb 14 is already Feb 15 in Warsaw."""
        cfg = serving_config(tmp_path)
        assert tomorrow(cfg, pd.Timestamp("2024-02-14 23:30Z")) == pd.Timestamp(
            "2024-02-16"
        )
        assert tomorrow(cfg, pd.Timestamp("2024-02-14 12:00Z")) == pd.Timestamp(
            "2024-02-15"
        )
