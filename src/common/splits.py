"""common/splits.py — Train/val/test split-mask logic.

The chronological split policy has a single source of truth here, shared by
featurisation, training, and evaluation. ``data.train_end`` and
``data.val_end`` are local delivery dates: a row belongs to the split of its
delivery date, so a delivery day is never cut between two splits.

Takes the ``DataConfig`` sub-model (the narrowest config it consumes).
"""

import numpy as np
import pandas as pd

from src.common.clock import delivery_dates, market_tz
from src.config.models import DataConfig


def split_ids_for_dates(
    dates: pd.Series | pd.DatetimeIndex | np.ndarray, data: DataConfig
) -> np.ndarray:
    """Return the split id of every local delivery date: 0 train, 1 val, 2 test.

    Args:
        dates: Tz-naive local delivery dates.
        data: ``DataConfig`` with the ``train_end`` and ``val_end`` boundaries.

    Returns:
        Integer array aligned with ``dates``.
    """
    values = pd.DatetimeIndex(np.asarray(dates).ravel())
    train_end = pd.Timestamp(data.train_end)
    val_end = pd.Timestamp(data.val_end)
    ids = np.where(values < train_end, 0, np.where(values < val_end, 1, 2))
    return ids.reshape(np.shape(dates))


def split_ids(timestamps: pd.Series | pd.DatetimeIndex, data: DataConfig) -> np.ndarray:
    """Return the split id of every timestamp: 0 train, 1 val, 2 test.

    Args:
        timestamps: Tz-aware UTC period starts.
        data: ``DataConfig`` with the ``train_end`` and ``val_end`` boundaries
            (local delivery dates) and the bidding zone.

    Returns:
        Integer array aligned with ``timestamps``.
    """
    dates = delivery_dates(timestamps, market_tz(data.entsoe.bidding_zone))
    return split_ids_for_dates(dates, data)


def get_split_masks(
    df: pd.DataFrame, data: DataConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return boolean masks for train/val/test splits based on config dates.

    Required DataFrame contract:
        - ``timestamp``: timezone-aware datetime column (UTC), one row
          per period, no duplicate timestamps.

    Args:
        df: DataFrame meeting the contract above.
        data: ``DataConfig`` with the ``train_end`` and ``val_end``
            boundaries (local delivery dates).

    Returns:
        A tuple ``(train_mask, val_mask, test_mask)`` of boolean numpy
        arrays, each of shape (n_samples,), mutually exclusive and
        collectively covering all rows of ``df``.
    """
    ids = split_ids(df["timestamp"], data)
    return ids == 0, ids == 1, ids == 2
