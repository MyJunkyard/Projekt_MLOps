"""Tests for ``src.tracking.artifacts`` — artifact names and the predictions file."""

import pandas as pd
import pytest

from src.tracking.artifacts import predictions_artifact, predictions_file


def _predictions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC"),
            "y_true": [40.0, 50.0, 60.0],
            "y_pred": [41.0, 49.0, 61.0],
        }
    )


class TestPredictionsArtifact:
    def test_name_per_split(self):
        """Positive: the DM comparison and evaluate read these exact names."""
        assert predictions_artifact("val") == "predictions_val.parquet"
        assert predictions_artifact("test") == "predictions_test.parquet"


class TestPredictionsFile:
    def test_exact_basename_and_content(self):
        """Positive: the file carries the artifact name and the frame."""
        frame = _predictions()
        with predictions_file(frame, "predictions_test.parquet") as path:
            assert path.name == "predictions_test.parquet"
            pd.testing.assert_frame_equal(pd.read_parquet(path), frame)

    def test_directory_removed_after_the_block(self):
        """Positive: nothing is left behind."""
        with predictions_file(_predictions(), "predictions_val.parquet") as path:
            directory = path.parent
        assert not directory.exists()

    def test_directory_removed_when_logging_fails(self):
        """Negative: a failed upload still cleans up."""
        with (
            pytest.raises(RuntimeError, match="upload"),
            predictions_file(_predictions(), "predictions_val.parquet") as path,
        ):
            directory = path.parent
            raise RuntimeError("upload failed")
        assert not directory.exists()
