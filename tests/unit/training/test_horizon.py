"""
Unit tests for training/horizon.py (Workstream 1).
"""

import pandas as pd
import pytest

from src.training.horizon import (
    build_horizon_targets,
    drop_split_tail,
    stack_shared_horizon,
)


class TestBuildHorizonTargets:
    def test_y_h1_equals_next_row_target(self):
        """y_h1 of row N equals target of row N+1."""
        df = pd.DataFrame({"target": [10.0, 20.0, 30.0, 40.0, 50.0]})
        result = build_horizon_targets(df, "target", horizon=1)
        assert result["y_h1"].iloc[0] == 20.0  # target of row 1
        assert result["y_h1"].iloc[1] == 30.0  # target of row 2
        assert pd.isna(result["y_h1"].iloc[-1])  # last row: no next

    def test_y_hh_equals_target_n_plus_h(self):
        """y_hH of row N equals target of row N+H."""
        df = pd.DataFrame({"target": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})
        result = build_horizon_targets(df, "target", horizon=3)
        assert result["y_h1"].iloc[0] == 2.0
        assert result["y_h2"].iloc[0] == 3.0
        assert result["y_h3"].iloc[0] == 4.0
        # Last H rows are NaN for each target
        assert pd.isna(result["y_h1"].iloc[-1])
        assert pd.isna(result["y_h2"].iloc[-2])
        assert pd.isna(result["y_h3"].iloc[-3])

    def test_horizon_must_be_positive(self):
        df = pd.DataFrame({"target": [1.0, 2.0]})
        with pytest.raises(ValueError, match="horizon must be >= 1"):
            build_horizon_targets(df, "target", horizon=0)


class TestDropSplitTail:
    def test_no_target_crosses_split_boundary(self):
        """No horizon target in train split reaches into val split."""
        df = pd.DataFrame({"target": range(10)})
        result = build_horizon_targets(df, "target", horizon=3)
        # Train split: first 7 rows; val: rows 7-9
        X_train = result.iloc[:7]
        y_train = result[["y_h1", "y_h2", "y_h3"]].iloc[:7]
        X_trimmed, y_trimmed = drop_split_tail(
            X_train, y_train, split_end_index=7, horizon=3
        )
        # After dropping trailing 3 rows from train, only 4 rows remain
        assert len(X_trimmed) == 4
        assert len(y_trimmed) == 4
        # No NaN targets in the trimmed train split
        assert not y_trimmed.isna().any().any()

    def test_horizon_less_than_split_keeps_all_rows(self):
        """When horizon is small relative to split, minimal rows dropped."""
        df = pd.DataFrame({"target": range(100)})
        result = build_horizon_targets(df, "target", horizon=1)
        X_trimmed, y_trimmed = drop_split_tail(
            result, result[["y_h1"]], split_end_index=100, horizon=1
        )
        assert len(X_trimmed) == 99  # only last row dropped


class TestStackSharedHorizon:
    def test_row_count_equals_n_times_h_minus_nan_tail(self):
        """Stacked dataset drops NaN targets from shift, so count < n*H."""
        df = pd.DataFrame({"target": range(10)})
        result = stack_shared_horizon(df, "target", horizon=3)
        # h=1: 9 valid rows (last is NaN), h=2: 8 valid, h=3: 7 valid
        assert len(result) == 9 + 8 + 7

    def test_horizon_step_in_1_to_h(self):
        """horizon_step feature ranges from 1 to H."""
        df = pd.DataFrame({"target": range(5)})
        result = stack_shared_horizon(df, "target", horizon=3)
        assert set(result["horizon_step"].unique()) == {1, 2, 3}

    def test_y_equals_target_shifted_by_horizon_step(self):
        """y equals target shifted by horizon_step."""
        df = pd.DataFrame({"target": [10.0, 20.0, 30.0, 40.0, 50.0]})
        result = stack_shared_horizon(df, "target", horizon=2)
        # pd.concat groups by h: all h=1 rows first, then h=2 rows
        # Row 0: t=0, h=1, y = target[1] = 20.0
        first = result.iloc[0]
        assert first["horizon_step"] == 1
        assert first["y"] == 20.0
        # Row 1: t=1, h=1, y = target[2] = 30.0
        second = result.iloc[1]
        assert second["horizon_step"] == 1
        assert second["y"] == 30.0
        # Row 9 (last h=1 row): t=9... wait, h=1 has 4 valid rows (t=0..4)
        # After 4 h=1 rows, h=2 rows start: t=0, h=2, y = target[2] = 30.0
        h2_first = result.iloc[4]
        assert h2_first["horizon_step"] == 2
        assert h2_first["y"] == 30.0

    def test_horizon_must_be_positive(self):
        df = pd.DataFrame({"target": [1.0, 2.0]})
        with pytest.raises(ValueError, match="horizon must be >= 1"):
            stack_shared_horizon(df, "target", horizon=0)
