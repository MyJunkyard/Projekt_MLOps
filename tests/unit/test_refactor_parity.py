"""``scripts/refactor_parity.py`` — the exact comparisons behind the parity check."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "refactor_parity.py"


@pytest.fixture(scope="module")
def parity():
    spec = importlib.util.spec_from_file_location("refactor_parity", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def frame():
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=3, freq="h", tz="UTC"),
            "price": [1.0, np.nan, 3.0],
            "count": pd.array([1, None, 3], dtype="Int64"),
            "flag": [True, False, True],
        }
    )


class TestFrameDifferences:
    """``frame_differences`` reports any change, exactly."""

    def test_identical_frames(self, parity, frame):
        """Positive: equal frames (NaN in the same places) have no differences."""
        assert parity.frame_differences(frame, frame.copy()) == []

    def test_value_change(self, parity, frame):
        """Negative: one changed float is reported with its column and size."""
        changed = frame.copy()
        changed.loc[2, "price"] = 3.5
        assert parity.frame_differences(frame, changed) == [
            "price: 1 values differ (max abs 0.5)"
        ]

    def test_nullable_int_change(self, parity, frame):
        """Edge: a nullable integer column with NA is compared without error."""
        changed = frame.copy()
        changed.loc[0, "count"] = 2
        assert parity.frame_differences(frame, changed) == [
            "count: 1 values differ (max abs 1)"
        ]

    def test_missing_column(self, parity, frame):
        """Negative: a dropped column is named."""
        assert parity.frame_differences(frame, frame.drop(columns="flag")) == [
            "missing columns ['flag']"
        ]

    def test_column_order_and_dtype(self, parity, frame):
        """Negative: reordered columns and a changed dtype are both reported."""
        changed = frame[["flag", "timestamp", "price", "count"]].astype(
            {"flag": "int64"}
        )
        assert parity.frame_differences(frame, changed) == [
            "column order differs",
            "flag: dtype bool -> int64",
        ]

    def test_row_count(self, parity, frame):
        """Negative: a different number of rows is reported."""
        assert parity.frame_differences(frame, frame.iloc[:2]) == [
            "rows: expected 3, got 2"
        ]


class TestInputsDigest:
    """``inputs_digest`` changes with any file of the raw store."""

    def test_same_files_same_digest(self, parity, tmp_path):
        """Positive: the digest is stable for unchanged files."""
        (tmp_path / "a.csv").write_text("x\n1\n")
        assert parity.inputs_digest(tmp_path) == parity.inputs_digest(tmp_path)

    def test_edit_and_new_file_change_digest(self, parity, tmp_path):
        """Negative: an edited or an added file changes the digest."""
        (tmp_path / "a.csv").write_text("x\n1\n")
        before = parity.inputs_digest(tmp_path)
        (tmp_path / "a.csv").write_text("x\n2\n")
        edited = parity.inputs_digest(tmp_path)
        (tmp_path / "sub").mkdir()
        (tmp_path / "sub" / "b.csv").write_text("y\n")
        assert len({before, edited, parity.inputs_digest(tmp_path)}) == 3


class TestMappingDifferences:
    """``mapping_differences`` lists changed, missing and extra keys."""

    def test_equal(self, parity):
        """Positive: equal mappings have no differences."""
        assert parity.mapping_differences({"a": 1}, {"a": 1}, "v") == []

    def test_changed_and_missing(self, parity):
        """Negative: a changed and a missing key are both reported."""
        assert parity.mapping_differences({"a": 1, "b": 2}, {"a": 3}, "v") == [
            "v a: expected 1, got 3",
            "v b: expected 2, got None",
        ]
