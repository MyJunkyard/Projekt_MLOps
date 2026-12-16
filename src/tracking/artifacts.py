"""tracking/artifacts.py — run artifact names and the predictions file.

Exact names matter (docs/contracts.md §6): evaluation, serving and the DM
comparison read these artifacts back by name.
"""

import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

#: The config file train logs with every run.
LOGGED_CONFIG = "config/params.yaml"

#: Run-root artifacts written by train.
PREDICTIONS_VAL_ARTIFACT = "predictions_val.parquet"
LEARNING_CURVE_ARTIFACT = "learning_curve.json"
TRAINING_HISTORY_ARTIFACT = "training_history.json"
FEATURE_IMPORTANCES_ARTIFACT = "feature_importances/feature_importances.json"


def predictions_artifact(split: str) -> str:
    """The predictions artifact of a split (``predictions_{split}.parquet``)."""
    return f"predictions_{split}.parquet"


@contextmanager
def predictions_file(predictions: pd.DataFrame, artifact_name: str) -> Iterator[Path]:
    """Write a predictions frame to a temporary file named ``artifact_name``.

    ``log_artifact`` keeps the local file's basename, so the parquet is
    written under its exact final name inside a temporary directory (a
    ``mkstemp`` file would carry a random name, and
    ``predictions_val.parquet`` would never exist). The directory is removed
    when the block ends.

    Args:
        predictions: Frame with ``timestamp``, ``y_true``, ``y_pred`` (plus
            ``origin_timestamp`` / ``horizon_step`` for multi-step runs).
        artifact_name: Final artifact file name, e.g.
            ``predictions_val.parquet``.

    Yields:
        ``<tempdir>/<artifact_name>``, written and not yet logged.
    """
    with tempfile.TemporaryDirectory(prefix="predictions_") as tmp_dir:
        path = Path(tmp_dir) / artifact_name
        predictions.to_parquet(path, index=False)
        yield path
