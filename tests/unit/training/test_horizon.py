"""Unit tests for training/horizon.py.

These tests pin the by-timestamp target lookup (never position-based, so
gaps cannot shift a target), the ``y_h1 == y_t`` convention and the one
split-boundary rule, applied to every split.
"""

import numpy as np
import pandas as pd
import pytest

from src.config.models import DataConfig
from src.training.horizon import (
    HORIZON_STEP_COL,
    build_horizon_targets,
    horizon_valid_mask,
    long_predictions,
    score_steps,
    stack_shared,
    unstack_shared,
    with_horizon_step,
)

H1 = pd.Timedelta(hours=1)

#: UTC starts of the local (UTC+1) delivery days 2024-01-01 and 2024-01-02,
#: i.e. the split boundaries of ``_data()``.
TRAIN_END_UTC = pd.Timestamp("2023-12-31 23:00", tz="UTC")
VAL_END_UTC = pd.Timestamp("2024-01-01 23:00", tz="UTC")


def _series(n=10, start="2024-01-01"):
    ts = pd.Series(pd.date_range(start, periods=n, freq="h", tz="UTC"))
    target = pd.Series(np.arange(n, dtype=float), index=ts)
    return ts, target


def _data(train_end="2024-01-01", val_end="2024-01-02"):
    return DataConfig.model_validate(
        {"target_col": "y", "train_end": train_end, "val_end": val_end}
    )


class TestHorizonTargetsByTime:
    """Targets are looked up by timestamp, ``y_h1 == y_t``."""

    def test_y_h1_is_the_origin_target(self):
        """Positive: step 1 is the origin's own target (single-step problem)."""
        ts, target = _series()
        Y = build_horizon_targets(ts, target, H1, horizon=3)
        assert list(Y.columns) == ["y_h1", "y_h2", "y_h3"]
        assert Y["y_h1"].tolist() == target.tolist()
        assert Y.loc[0, "y_h3"] == 2.0

    def test_gap_yields_nan_not_a_shifted_value(self):
        """Negative: a missing hour gives NaN instead of the next row's value."""
        ts, target = _series()
        target = target.drop(ts[3])  # hour 3 missing from the series
        Y = build_horizon_targets(ts, target, H1, horizon=2)
        assert pd.isna(Y.loc[2, "y_h2"])  # 02:00 + 1h = 03:00 is missing
        assert Y.loc[4, "y_h1"] == 4.0  # unaffected by the gap

    def test_daily_step(self):
        """Positive: the step follows the resolution."""
        ts = pd.Series(pd.date_range("2024-01-01", periods=5, freq="D", tz="UTC"))
        target = pd.Series([1.0, 2, 3, 4, 5], index=ts)
        Y = build_horizon_targets(ts, target, pd.Timedelta(days=1), horizon=2)
        assert Y["y_h2"].tolist()[:4] == [2.0, 3.0, 4.0, 5.0]

    def test_horizon_must_be_positive(self):
        """Negative: H < 1 is rejected."""
        ts, target = _series()
        with pytest.raises(ValueError, match="horizon must be >= 1"):
            build_horizon_targets(ts, target, H1, horizon=0)


class TestHorizonValidMask:
    """Origins are kept only when all H targets exist inside their split."""

    @staticmethod
    def _mask(horizon, n=72):
        ts, target = _series(n=n, start="2023-12-30 23:00")
        Y = build_horizon_targets(ts, target, H1, horizon)
        return ts, horizon_valid_mask(ts, Y, H1, horizon, _data())

    def test_train_tail_dropped(self):
        """Negative: the last H-1 train origins would reach into val."""
        ts, valid = self._mask(horizon=3)
        train_last = ts[ts < TRAIN_END_UTC].index[-1]
        assert not valid[train_last] and not valid[train_last - 1]
        assert valid[train_last - 2]

    def test_val_tail_dropped(self):
        """Negative: the val tail is trimmed too, not only train's."""
        ts, valid = self._mask(horizon=3)
        val_last = ts[ts < VAL_END_UTC].index[-1]
        assert not valid[val_last] and not valid[val_last - 1]
        assert valid[val_last - 2]

    def test_test_tail_dropped(self):
        """Negative: targets past the end of data are missing -> dropped."""
        ts, valid = self._mask(horizon=3)
        assert not valid[len(ts) - 1] and not valid[len(ts) - 2]

    def test_counts_per_split(self):
        """Positive: each 24-row split loses exactly H-1 origins."""
        ts, valid = self._mask(horizon=4)
        assert int(valid.sum()) == 72 - 3 * 3

    def test_horizon_one_keeps_everything(self):
        """Positive: H=1 (step 1 = origin) drops nothing."""
        _, valid = self._mask(horizon=1)
        assert valid.all()


class TestStackShared:
    """Per-split stacking for the ``shared`` strategy."""

    def test_shapes_and_round_trip(self):
        """Positive: n*H rows, horizon_step 1..H, unstack inverts predict order."""
        ts, target = _series(n=6)
        X = pd.DataFrame({"f": np.arange(6.0)})
        Y = build_horizon_targets(ts, target, H1, horizon=2).iloc[:5]
        X, ts = X.iloc[:5], ts.iloc[:5]
        X_s, y_s, ts_s = stack_shared(X, Y, ts)
        assert len(X_s) == 10 and len(y_s) == 10 and len(ts_s) == 10
        assert sorted(X_s[HORIZON_STEP_COL].unique()) == [1, 2]
        back = unstack_shared(y_s.to_numpy(), n_origins=5, horizon=2)
        np.testing.assert_array_equal(back, Y.to_numpy())

    def test_schema_gains_horizon_step(self):
        """Positive: the logged schema declares the extra feature."""
        from src.common.schema import ColumnRole, ColumnSpec, FeatureSchema

        schema = FeatureSchema(
            columns={
                "f": ColumnSpec(
                    name="f", role=ColumnRole.FEATURE, family="target.recent"
                )
            }
        )
        extended = with_horizon_step(schema)
        assert extended.feature_names() == ["f", HORIZON_STEP_COL]
        assert extended.columns[HORIZON_STEP_COL].family == "horizon"
        assert extended.columns[HORIZON_STEP_COL].availability == "known_future"
        assert schema.feature_names() == ["f"]  # input untouched


class TestScoreSteps:
    """Per-step metrics + their mean."""

    def test_keys_and_mean(self):
        """Positive: {m}_h{h} for each step and {m}_h_mean."""
        Y_true = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        Y_pred = Y_true + np.array([[1.0, 3.0]])
        out = score_steps(Y_true, Y_pred, ["mae"])
        assert out == {"mae_h1": 1.0, "mae_h2": 3.0, "mae_h_mean": 2.0}

    def test_shape_mismatch_raises(self):
        """Negative: misaligned matrices are refused."""
        with pytest.raises(ValueError, match="shapes differ"):
            score_steps(np.zeros((3, 2)), np.zeros((3, 3)), ["mae"])


class TestLongPredictions:
    """Long-format predictions artifact."""

    def test_columns_and_target_timestamps(self):
        """Positive: one row per (origin, step), target time = origin+(h-1)."""
        ts = pd.Series(pd.date_range("2024-01-01", periods=2, freq="h", tz="UTC"))
        out = long_predictions(ts, np.ones((2, 3)), np.zeros((2, 3)), H1)
        assert list(out.columns) == [
            "origin_timestamp", "horizon_step", "timestamp", "y_true", "y_pred"
        ]
        assert len(out) == 6
        row = out[(out.origin_timestamp == ts[0]) & (out.horizon_step == 3)].iloc[0]
        assert row.timestamp == ts[0] + 2 * H1
