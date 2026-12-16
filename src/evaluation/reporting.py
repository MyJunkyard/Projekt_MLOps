"""evaluation/reporting.py — the test frame and the metrics table of evaluate."""

import logging

import numpy as np
import pandas as pd

MODULE_LOGGER_NAME = "src.evaluation.reporting"
logger = logging.getLogger(MODULE_LOGGER_NAME)


def load_test_features(
    frame: pd.DataFrame, feature_cols: list[str], target_col: str
) -> tuple[np.ndarray, np.ndarray]:
    """Select the model's feature columns and the target from a clean frame.

    Args:
        frame: Row-aligned frame (superset restricted to the resolved
            selection, already NaN-filtered — see ``resolve_run_columns``).
        feature_cols: Resolved feature columns (the model's input contract).
        target_col: Name of the target column.

    Returns:
        A tuple ``(X_test, y_test)`` of numpy arrays: ``X_test`` of shape
        (n_test, n_features) and 1-D ``y_test`` of shape (n_test,).

    Raises:
        ValueError: If any resolved feature column is absent from the frame.
    """
    missing = [c for c in feature_cols if c not in frame.columns]
    if missing:
        raise ValueError(
            f"Test frame is missing {len(missing)} feature column(s) the model "
            f"was trained on: {missing}. The superset on disk no longer "
            "contains them — re-run `make featurise` with the relevant feature "
            "block enabled, or re-train against the current superset."
        )

    y_test = frame[target_col].values
    X_test = frame[feature_cols].values

    logger.info("Test set: %s rows, %d features", f"{len(frame):,}", len(feature_cols))
    return X_test, y_test


def log_results_table(metrics: dict[str, float]) -> None:
    """Log test-set evaluation metrics line by line.

    Args:
        metrics: Dict of metric name to value.
    """
    for name, value in metrics.items():
        logger.info("Test %s: %.4f", name, value)

