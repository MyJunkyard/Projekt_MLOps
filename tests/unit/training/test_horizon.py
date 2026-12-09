"""Unit tests for training/horizon.py.

These tests pin the step layout (lead and slot of every step), the
alignment-driven feature assembly of each ``(origin, step)`` (origin-aligned
values from the origin's day, target-aligned values from the target period,
weekly values from the latest week known at the origin), key-based lookups
(gaps drop an origin instead of shifting values) and the split-boundary rule.
"""

import numpy as np
import pandas as pd
import pytest

from src.common.schema import ColumnRole, ColumnSpec, FeatureSchema
from src.config.models import DataConfig
from src.training.horizon import (
    HORIZON_STEP_COL,
    assemble_grid,
    lead0_steps,
    long_predictions,
    predict_origins,
    score_steps,
    source_offset,
    split_grid,
    stack_shared,
    step_layout,
    unstack_shared,
    validate_horizon,
    with_horizon_step,
)

TARGET = "price_eur_mwh"
TZ = "Europe/Warsaw"


def _data(train_end="2024-01-08", val_end="2024-01-12"):
    return DataConfig.model_validate(
        {"target_col": TARGET, "train_end": train_end, "val_end": val_end}
    )


def _spec(name, alignment, *, lag=0, derived=None, family="target.seasonal"):
    return ColumnSpec(
        name=name,
        role=ColumnRole.FEATURE,
        family=family,
        alignment=alignment,
        availability_lag_hours=lag,
        derived_from=derived if derived is not None else [TARGET],
    )


def _frame(days=16, start="2024-01-01"):
    """Hourly superset rows: target = 100*day + slot; features name their row."""
    dates = pd.date_range(start, periods=days, freq="D")
    rows = pd.DataFrame(
        [(d, s) for d in dates for s in range(24)], columns=["delivery_date", "slot"]
    )
    day = (rows["delivery_date"] - dates[0]).dt.days
    code = (100 * day + rows["slot"]).astype(float)
    local = pd.DatetimeIndex(rows["delivery_date"]) + pd.to_timedelta(
        rows["slot"].to_numpy(), unit="h"
    )
    rows["timestamp"] = (local - pd.Timedelta(hours=1)).tz_localize("UTC")
    rows[TARGET] = code
    for name in ("f_origin", "f_target", "f_week", "f_week_actual"):
        rows[name] = code
    return rows


def _schema():
    return FeatureSchema(
        columns={
            "f_origin": _spec("f_origin", "origin"),
            "f_target": _spec("f_target", "target", family="calendar.basic"),
            "f_week": _spec("f_week", "weekly"),
            "f_week_actual": _spec(
                "f_week_actual", "weekly", lag=1, derived=["load_mw"],
                family="external.load",
            ),
        }
    )


FEATURES = ["f_origin", "f_target", "f_week", "f_week_actual"]


class TestStepLayout:
    def test_hourly_two_days(self):
        layout = step_layout("hourly", 48)
        assert layout.lead.tolist() == [0] * 24 + [1] * 24
        assert layout.slot.tolist() == list(range(24)) * 2
        assert lead0_steps(layout).tolist() == list(range(24))

    def test_daily_and_weekly(self):
        assert step_layout("daily", 3).lead.tolist() == [0, 1, 2]
        weekly = step_layout("weekly", 2)
        assert weekly.slot.tolist() == [0, 0]
        assert weekly.period == pd.Timedelta(days=7)

    @pytest.mark.parametrize("horizon", [0, 6, 25, 192])
    def test_invalid_hourly_horizons(self, horizon):
        """Negative: hourly horizons are 1..7 whole delivery days."""
        with pytest.raises(ValueError):
            validate_horizon("hourly", horizon)


class TestSourceOffset:
    def test_origin_and_target(self):
        layout = step_layout("hourly", 48)
        assert source_offset(_spec("a", "origin"), layout, 30, TARGET) == 1
        assert source_offset(_spec("a", "target"), layout, 30, TARGET) == 0

    def test_weekly_price_keeps_the_weekday_up_to_six_days(self):
        layout = step_layout("hourly", 168)
        spec = _spec("w", "weekly")
        offsets = [source_offset(spec, layout, 24 * j, TARGET) for j in range(7)]
        assert offsets == [0] * 7

    def test_weekly_actual_after_cutoff_slot_needs_an_older_week(self):
        """Positive: lead 6, slot 11: T-7 = O-1 slot 11 is after the cutoff."""
        layout = step_layout("hourly", 168)
        spec = _spec("w", "weekly", lag=1, derived=["load_mw"], family="external.load")
        assert source_offset(spec, layout, 6 * 24 + 10, TARGET) == 0
        assert source_offset(spec, layout, 6 * 24 + 11, TARGET) == 7

    def test_missing_alignment_raises(self):
        spec = ColumnSpec(name="x", role=ColumnRole.FEATURE, family="target.recent")
        with pytest.raises(ValueError, match="alignment"):
            source_offset(spec, step_layout("hourly", 24), 0, TARGET)


class TestAssembleGrid:
    def test_features_come_from_their_aligned_rows(self):
        layout = step_layout("hourly", 48)
        grid = assemble_grid(_frame(), FEATURES, _schema(), TARGET, layout, _data())
        origin = 9  # 2024-01-10
        step = 24 + 5  # lead 1, slot 5 -> T = day 10
        X = grid.X_steps[step]
        assert grid.Y[origin, step] == 1005.0
        assert X.loc[origin, "f_target"] == 1005.0
        assert X.loc[origin, "f_origin"] == 905.0  # (O, slot)
        assert X.loc[origin, "f_week"] == 1005.0  # T's own lead-0 value
        assert grid.target_dates[origin, step] == np.datetime64("2024-01-11")

    def test_missing_period_drops_the_origin(self):
        """Negative: a gap gives NaN by key, never a neighbour's value."""
        frame = _frame().drop(index=[24 * 9 + 3])  # day 9 slot 3
        grid = assemble_grid(
            frame, FEATURES, _schema(), TARGET, step_layout("hourly", 24), _data()
        )
        assert not grid.valid[9]
        assert grid.valid[10]
        assert np.isnan(grid.Y[9, 3])

    def test_origins_crossing_a_split_are_dropped(self):
        """Negative: the last train origin's day-2 target lies in val."""
        grid = assemble_grid(
            _frame(), FEATURES, _schema(), TARGET, step_layout("hourly", 48), _data()
        )
        dates = pd.DatetimeIndex(grid.origin_dates)
        assert not grid.valid[dates.get_loc(pd.Timestamp("2024-01-07"))]
        assert grid.valid[dates.get_loc(pd.Timestamp("2024-01-06"))]
        assert not grid.valid[-1]  # its day-2 targets are beyond the data

    def test_bool_flags_stay_numeric_past_the_data_end(self):
        """Edge: a bool feature is a 0/1 float on every step, even where the
        later steps of the last origins are beyond the data (NaN)."""
        frame = _frame()
        frame["flag"] = frame["slot"] % 2 == 0
        schema = FeatureSchema(
            columns={
                **_schema().columns,
                "flag": _spec("flag", "target", family="calendar.basic"),
            }
        )
        grid = assemble_grid(
            frame, [*FEATURES, "flag"], schema, TARGET, step_layout("hourly", 48),
            _data(),
        )
        for X in (grid.X_steps[0], grid.X_steps[30]):
            assert X["flag"].dtype == float
        assert grid.X_steps[30]["flag"].isna().iloc[-1]
        Y = pd.DataFrame(grid.Y, columns=[f"y_h{h}" for h in range(1, 49)])
        stacked, _ = stack_shared(grid.X_steps, Y)
        assert stacked["flag"].dtype == float

    def test_split_grid_keeps_valid_origins(self):
        grid = assemble_grid(
            _frame(), FEATURES, _schema(), TARGET, step_layout("hourly", 24), _data()
        )
        val = split_grid(grid, 1, TZ)
        assert len(val) == 4  # 2024-01-08 .. 11
        assert val.origin_ts.iloc[0] == pd.Timestamp("2024-01-07 11:00", tz="UTC")
        assert val.Y.shape == (4, 24)
        assert len(val.X_steps) == 24 and len(val.X_steps[0]) == 4


class TestStackShared:
    def test_shapes_and_round_trip(self):
        X_steps = [pd.DataFrame({"f": [1.0, 2.0]}), pd.DataFrame({"f": [3.0, 4.0]})]
        Y = pd.DataFrame({"y_h1": [10.0, 20.0], "y_h2": [30.0, 40.0]})
        X_s, y_s = stack_shared(X_steps, Y)
        assert X_s[HORIZON_STEP_COL].tolist() == [1, 1, 2, 2]
        assert X_s["f"].tolist() == [1.0, 2.0, 3.0, 4.0]
        assert y_s.tolist() == [10.0, 20.0, 30.0, 40.0]
        np.testing.assert_array_equal(unstack_shared(y_s.to_numpy(), 2, 2), Y)

    def test_schema_gains_horizon_step(self):
        schema = FeatureSchema(columns={"f": _spec("f", "origin")})
        out = with_horizon_step(schema)
        assert out.feature_names() == ["f", HORIZON_STEP_COL]
        assert out.columns[HORIZON_STEP_COL].family == "horizon"


class _StepSum:
    """A shared model: f + 100 * horizon_step (records its input columns)."""

    def predict(self, X):
        self.columns = list(X.columns)
        return (X["f"] + 100 * X[HORIZON_STEP_COL]).to_numpy(dtype=float)


class _Direct:
    """A direct ensemble stub: step h predicts h * f."""

    def predict_steps(self, X_steps):
        return np.column_stack(
            [h * X["f"].to_numpy() for h, X in enumerate(X_steps, start=1)]
        )


class TestPredictOrigins:
    """One dispatch from per-step frames to an (n, H) forecast."""

    X_STEPS = [pd.DataFrame({"f": [1.0, 2.0]}), pd.DataFrame({"f": [3.0, 4.0]})]

    def test_shared_stacks_and_unstacks(self):
        """Positive: origins in rows, steps in columns, training column order."""
        model = _StepSum()
        out = predict_origins(model, "shared", self.X_STEPS, ["f", HORIZON_STEP_COL])
        np.testing.assert_array_equal(out, [[101.0, 203.0], [102.0, 204.0]])
        assert model.columns == ["f", HORIZON_STEP_COL]

    def test_direct_uses_predict_steps(self):
        """Positive: the ensemble's own per-step models."""
        out = predict_origins(_Direct(), "direct", self.X_STEPS, ["f"])
        np.testing.assert_array_equal(out, [[1.0, 6.0], [2.0, 8.0]])

    @pytest.mark.parametrize("strategy", ["native", "single_step"])
    def test_other_strategies_rejected(self, strategy):
        """Negative: sequence and single-step models have their own paths."""
        with pytest.raises(ValueError, match="direct or shared"):
            predict_origins(_Direct(), strategy, self.X_STEPS, ["f"])


class TestScoreSteps:
    def test_keys_and_mean(self):
        Y = np.array([[1.0, 2.0], [3.0, 4.0]])
        out = score_steps(Y, Y + np.array([[1.0, 3.0], [1.0, 3.0]]), ["mae"])
        assert out == {"mae_h1": 1.0, "mae_h2": 3.0, "mae_h_mean": 2.0}

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError, match="shapes differ"):
            score_steps(np.zeros((2, 2)), np.zeros((2, 3)), ["mae"])


class TestLongPredictions:
    def test_columns_and_target_keys(self):
        layout = step_layout("hourly", 48)
        grid = assemble_grid(_frame(), FEATURES, _schema(), TARGET, layout, _data())
        val = split_grid(grid, 1, TZ)
        Y_pred = val.Y.to_numpy() + 1.0
        out = long_predictions(val, layout, Y_pred)
        assert len(out) == 48 * len(val)
        first = out.iloc[24 + 5]
        assert first["horizon_step"] == 30
        assert first["lead"] == 1 and first["slot"] == 5
        assert first["delivery_date"] == pd.Timestamp("2024-01-09")
        assert str(out["timestamp"].dt.tz) == "UTC"
        assert (out["y_pred"] - out["y_true"]).eq(1.0).all()
