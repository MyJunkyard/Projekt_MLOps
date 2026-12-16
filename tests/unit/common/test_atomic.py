"""``src/common/atomic.py`` — writes that never leave a partial file."""

import pandas as pd
import pytest

from src.common.atomic import (
    replace_atomically,
    temporary_path,
    write_csv_atomic,
    write_parquet_atomic,
    write_text_atomic,
)


@pytest.fixture
def frame():
    return pd.DataFrame({"a": [1, 2], "b": [0.5, 1.5]})


class TestAtomicWrites:
    """Content lands whole, or the old file stays."""

    def test_parquet_csv_and_text_round_trip(self, tmp_path, frame):
        """Positive: each writer produces the normal file (dirs created)."""
        parquet = write_parquet_atomic(frame, tmp_path / "a" / "x.parquet", index=False)
        csv = write_csv_atomic(frame, tmp_path / "b" / "x.csv", index=False)
        text = write_text_atomic("hello", tmp_path / "c" / "x.json")
        pd.testing.assert_frame_equal(pd.read_parquet(parquet), frame)
        pd.testing.assert_frame_equal(pd.read_csv(csv), frame)
        assert text.read_text(encoding="utf-8") == "hello"

    def test_failed_write_keeps_the_old_file(self, tmp_path):
        """Negative: a write that dies halfway leaves the target unchanged."""
        target = write_text_atomic("old", tmp_path / "x.json")

        def half_then_crash(path):
            path.write_text("partial", encoding="utf-8")
            raise KeyboardInterrupt  # e.g. the process being stopped

        with pytest.raises(KeyboardInterrupt):
            replace_atomically(target, half_then_crash)
        assert target.read_text(encoding="utf-8") == "old"
        assert [p.name for p in tmp_path.iterdir()] == ["x.json"]

    def test_overwrite_replaces_whole_file(self, tmp_path, frame):
        """Positive: a second write replaces the first completely."""
        path = tmp_path / "x.parquet"
        write_parquet_atomic(frame, path, index=False)
        write_parquet_atomic(frame.iloc[:1], path, index=False)
        assert len(pd.read_parquet(path)) == 1

    def test_temporary_names_are_unique_and_hidden(self, tmp_path):
        """Edge: concurrent writers of one path never share a temporary file."""
        target = tmp_path / "x.parquet"
        first, second = temporary_path(target), temporary_path(target)
        assert first != second
        assert first.parent == target.parent
        assert first.name.startswith(".x.parquet.") and first.suffix == ".tmp"
