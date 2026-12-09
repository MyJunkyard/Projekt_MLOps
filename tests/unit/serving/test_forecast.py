"""Unit tests for serving/forecast.py — the day-ahead forecast of one day.

Parity is the main property: a forecast from an archive snapshot equals what
the evaluation path computes for the same origin from the full history. The
models are deterministic linear stand-ins reading every feature.
"""

import json
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from src.common.clock import DELIVERY_DATE_COL, SLOT_COL
from src.config.models import PipelineConfig
from src.features.main import build_features
from src.serving import forecast as forecast_module
from src.serving.forecast import (
    UnservableModelError,
    append_log,
    check_servable,
    forecast_day,
    forecast_layout,
    run_forecast,
    stale_config,
    to_market_hours,
    tomorrow,
)
from src.serving.inputs import (
    Coverage,
    MissingInputsError,
    build_archive_snapshot,
    check_coverage,
    load_snapshot,
)
from src.serving.registry import ServedModel
from src.store import KIND_ACTUAL, KIND_FORECAST, InformationStore, to_records
from src.training.ensemble import DirectEnsemble
from src.training.horizon import (
    HORIZON_STEP_COL,
    StepLayout,
    assemble_grid,
    predict_origins,
)
from tests.unit.serving._synthetic import (
    NEEDED,
    TZ,
    D,
    raw_frame,
    serving_config,
    weather_frame,
)

NO_STALE = Coverage(stale_hours={}, behind_hours={})


class _Linear:
    """A fixed linear model over named columns (plus an offset)."""

    def __init__(self, columns: list[str], offset: float = 0.0) -> None:
        self.columns = list(columns)
        self.weights = np.linspace(0.001, 0.01, len(self.columns))
        self.offset = offset

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        values = X[self.columns].to_numpy(dtype=float)
        return values @ self.weights + self.offset


def _run_config(cfg: PipelineConfig, strategy: str, horizon: int) -> PipelineConfig:
    return cfg.model_copy(
        update={
            "temporal": cfg.temporal.model_copy(
                update={"strategy": strategy, "horizon": horizon}
            )
        }
    )


def _full_features(run_cfg: PipelineConfig):
    """The features of the whole synthetic history (what evaluate reads)."""
    return build_features(
        raw_frame(),
        run_cfg.features,
        run_cfg.data.target_col,
        temporal=run_cfg.temporal,
        weather={"warsaw": weather_frame()},
        drop_na=False,
        tz=TZ,
    )


def _served(tmp_path, strategy: str = "shared", horizon: int = 24) -> ServedModel:
    run_cfg = _run_config(serving_config(tmp_path), strategy, horizon)
    _, schema = _full_features(run_cfg)
    base = schema.feature_names()
    if strategy == "shared":
        feature_cols = [*base, HORIZON_STEP_COL]
        model = _Linear(feature_cols)
    elif strategy == "direct":
        feature_cols = base
        model = DirectEnsemble([_Linear(base, offset=h) for h in range(horizon)])
    else:
        feature_cols = base
        model = _Linear(base)
    return ServedModel(
        model_type="xgboost",
        version="7",
        run_id="run-1",
        model=model,
        run_cfg=run_cfg,
        schema=schema.subset(base),
        feature_cols=feature_cols,
    )


def _reference(served: ServedModel, run_cfg: PipelineConfig | None = None) -> pd.Series:
    """The evaluation-path forecast of origin D, keyed by (delivery_date, slot)."""
    run_cfg = run_cfg or served.run_cfg
    frame, _ = _full_features(run_cfg)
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
        served = _served(tmp_path, strategy, horizon)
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
        served = _served(tmp_path)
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
        served = _served(tmp_path)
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
        served = _served(tmp_path)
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

    @pytest.mark.parametrize("strategy", ["native"])
    def test_sequence_models_refused(self, tmp_path, strategy):
        """Negative: LSTM/TFT wait for WS5."""
        served = _served(tmp_path)
        native = served.__class__(
            **{
                **served.__dict__,
                "run_cfg": _run_config(served.run_cfg, strategy, 24),
            }
        )
        with pytest.raises(UnservableModelError, match="WS5"):
            check_servable(native)

    def test_daily_models_refused(self, tmp_path):
        """Negative: only hourly runs are served."""
        served = _served(tmp_path)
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
        served = served or _served(tmp_path)
        snapshot = build_archive_snapshot(served.run_cfg, served.run_cfg, D)
        return forecast_day(served, snapshot, NO_STALE)

    def test_rerun_replaces_the_same_forecast(self, tmp_path, raw_store):
        """Positive: one forecast per model version and builder."""
        result = self._result(tmp_path, raw_store)
        append_log(result, tmp_path / "log")
        path = append_log(result, tmp_path / "log")
        log = pd.read_parquet(path)
        assert len(log) == 24
        assert json.loads(log["stale_hours"].iloc[0]) == {}
        assert set(log["builder"]) == {"archive"}

    def test_another_version_is_kept_alongside(self, tmp_path, raw_store):
        """Positive: a second model version adds its own rows."""
        result = self._result(tmp_path, raw_store)
        append_log(result, tmp_path / "log")
        other = result.__class__(**{**result.__dict__, "model_version": "8"})
        log = pd.read_parquet(append_log(other, tmp_path / "log"))
        assert sorted(log["model_version"].unique()) == ["7", "8"]


class TestRunForecast:
    """Inputs -> coverage -> forecast -> log."""

    def test_archive_run_writes_snapshot_and_log(self, tmp_path, raw_store):
        """Positive: both artifacts exist and the forecast has 24 hours."""
        served = _served(tmp_path)
        cfg = serving_config(tmp_path)
        result = run_forecast(cfg, served, D, inputs="archive")
        assert len(result.points) == 24
        assert load_snapshot(cfg.serving.forecast.inputs_dir, "archive", D).meta
        assert (tmp_path / "forecasts" / "2024-02-15.parquet").exists()

    def test_live_run_from_the_store(self, tmp_path):
        """Positive: a store complete at the origin gives the same forecast."""
        served = _served(tmp_path)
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
        served = _served(tmp_path)
        cfg = serving_config(tmp_path)
        with pytest.raises(MissingInputsError):
            run_forecast(cfg, served, D, inputs="live", fetch=False)

    def test_live_run_fetches_first(self, tmp_path):
        """Positive: the store is filled before the snapshot is taken."""
        served = _served(tmp_path)
        cfg = serving_config(tmp_path)
        with (
            mock.patch.object(forecast_module, "run_fetch") as fetch,
            pytest.raises(MissingInputsError),
        ):
            fetch.return_value.failed = True
            fetch.return_value.log = pd.DataFrame({"status": ["error"], "group": ["x"]})
            run_forecast(cfg, served, D, inputs="live")
        fetch.assert_called_once()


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
