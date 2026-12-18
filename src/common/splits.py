"""common/splits.py — Train/val/test split-mask logic.

The chronological split policy has a single source of truth here, shared by
featurisation, training, and evaluation. The boundaries ``data.train_end``,
``data.val_end`` and ``data.test_end`` are local delivery dates and
half-open: a row belongs to the split of its delivery date, so a delivery day
is never cut between two splits.

Under ``data.split.mode: rolling`` the boundaries are not in the config. Each
stage resolves them once with :func:`resolve_split` (from the newest complete
delivery day of the data) and passes the resolved ``DataConfig`` on; the
masks below refuse an unresolved one. Train logs the resolved dates
(:func:`split_params`) and evaluate reads them back
(:func:`split_from_params`), so a run is always scored on its own window.

Takes the ``DataConfig`` sub-model (the narrowest config it consumes).
"""

import logging
from collections.abc import Mapping
from datetime import date, timedelta

import numpy as np
import pandas as pd

from src.common.clock import delivery_dates, market_tz
from src.common.columns import TIMESTAMP_COL
from src.config.models import DataConfig

MODULE_LOGGER_NAME = "src.common.splits"
logger = logging.getLogger(MODULE_LOGGER_NAME)

# Split ids. Rows on or after ``test_end`` belong to no split.
TRAIN, VAL, TEST, OUTSIDE = 0, 1, 2, 3

# Run params holding a run's resolved split (see :func:`split_params`).
SPLIT_MODE_PARAM = "split_mode"
TRAIN_END_PARAM = "train_end_resolved"
VAL_END_PARAM = "val_end_resolved"
TEST_END_PARAM = "test_end_resolved"
_OPEN_END = "null"


def _require_resolved(data: DataConfig) -> tuple[date, date]:
    """Return ``(train_end, val_end)``, failing on an unresolved split."""
    if data.train_end is None or data.val_end is None:
        logger.error("split boundaries are not resolved (mode=%s)", data.split.mode)
        raise ValueError(
            "data.train_end / data.val_end are not set: a rolling split must "
            "be resolved with src.common.splits.resolve_split before masking"
        )
    return data.train_end, data.val_end


def split_ids_for_dates(
    dates: pd.Series | pd.DatetimeIndex | np.ndarray, data: DataConfig
) -> np.ndarray:
    """Return the split id of every local delivery date.

    Args:
        dates: Tz-naive local delivery dates.
        data: ``DataConfig`` with resolved split boundaries.

    Returns:
        Integer array aligned with ``dates``: 0 train, 1 val, 2 test, and 3
        for dates on or after ``data.test_end`` (in no split).

    Raises:
        ValueError: If the boundaries are not resolved.
    """
    train_end, val_end = _require_resolved(data)
    values = pd.DatetimeIndex(np.asarray(dates).ravel())
    ids = np.where(
        values < pd.Timestamp(train_end),
        TRAIN,
        np.where(values < pd.Timestamp(val_end), VAL, TEST),
    )
    if data.test_end is not None:
        ids = np.where(values < pd.Timestamp(data.test_end), ids, OUTSIDE)
    return ids.reshape(np.shape(dates))


def split_ids(timestamps: pd.Series | pd.DatetimeIndex, data: DataConfig) -> np.ndarray:
    """Return the split id of every timestamp (see :func:`split_ids_for_dates`).

    Args:
        timestamps: Tz-aware UTC period starts.
        data: ``DataConfig`` with resolved split boundaries (local delivery
            dates) and the bidding zone.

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
        data: ``DataConfig`` with resolved split boundaries (local delivery
            dates).

    Returns:
        A tuple ``(train_mask, val_mask, test_mask)`` of boolean numpy
        arrays, each of shape (n_samples,) and mutually exclusive. They cover
        every row of ``df`` except rows on or after ``data.test_end``.
    """
    ids = split_ids(df[TIMESTAMP_COL], data)
    return ids == TRAIN, ids == VAL, ids == TEST


def last_complete_date(frame: pd.DataFrame, target_col: str, tz: str) -> date:
    """Return the newest delivery date whose every row has a target value.

    The superset has a fixed number of rows per delivery date (24 slots at
    hourly, one row at daily and weekly), so a day with a missing price
    shows up as a NaN target.

    Args:
        frame: Frame with a tz-aware UTC ``timestamp`` column and the target.
        target_col: Target column name.
        tz: Market timezone.

    Returns:
        The newest complete local delivery date.

    Raises:
        ValueError: If no delivery date is complete.
    """
    dates = delivery_dates(frame[TIMESTAMP_COL], tz)
    complete = frame[target_col].notna().groupby(np.asarray(dates)).all()
    complete_dates = complete.index[complete.to_numpy()]
    if len(complete_dates) == 0:
        logger.error("no delivery date has a complete %s series", target_col)
        raise ValueError(f"no delivery date has a complete {target_col!r} series")
    return pd.Timestamp(complete_dates.max()).date()


def resolve_split(
    data: DataConfig, data_end: date, data_start: date | None = None
) -> DataConfig:
    """Return ``data`` with concrete split boundaries.

    A fixed split is returned unchanged. A rolling split is anchored to
    ``data_end`` (half-open boundaries):

    - ``test_end = data_end + 1 day``;
    - ``val_end = test_end - test_days``;
    - ``train_end = val_end - val_days``.

    The returned copy keeps ``split.mode`` (it is not re-validated).

    Args:
        data: ``DataConfig`` from the config.
        data_end: The newest delivery day with a complete price series.
        data_start: The first delivery day of the data; when given, the
            training window must not be empty.

    Returns:
        The ``DataConfig`` with ``train_end``, ``val_end`` and ``test_end``
        set (``test_end`` stays as configured for a fixed split).

    Raises:
        ValueError: If a rolling split leaves no training data.
    """
    if data.split.mode == "fixed":
        return data
    test_end = data_end + timedelta(days=1)
    val_end = test_end - timedelta(days=data.split.test_days)
    train_end = val_end - timedelta(days=data.split.val_days)
    if data_start is not None and train_end <= data_start:
        logger.error(
            "rolling split leaves no training data (train_end=%s, data starts %s)",
            train_end,
            data_start,
        )
        raise ValueError(
            f"rolling split leaves no training data: train_end {train_end} is "
            f"not after the first delivery day {data_start} (val_days="
            f"{data.split.val_days}, test_days={data.split.test_days})"
        )
    logger.info(
        "Rolling split resolved: train < %s <= val < %s <= test < %s (data_end %s)",
        train_end,
        val_end,
        test_end,
        data_end,
    )
    return data.model_copy(
        update={"train_end": train_end, "val_end": val_end, "test_end": test_end}
    )


def resolve_split_for_frame(data: DataConfig, frame: pd.DataFrame) -> DataConfig:
    """Resolve the split from a frame's own data (see :func:`resolve_split`).

    A fixed split is returned unchanged without looking at ``frame``.

    Args:
        data: ``DataConfig`` from the config.
        frame: Frame with a tz-aware UTC ``timestamp`` column and the target
            (the superset, or the featurisation output).

    Returns:
        The ``DataConfig`` with concrete split boundaries.
    """
    if data.split.mode == "fixed":
        return data
    tz = market_tz(data.entsoe.bidding_zone)
    data_end = last_complete_date(frame, data.target_col, tz)
    data_start = pd.Timestamp(delivery_dates(frame[TIMESTAMP_COL], tz).min()).date()
    return resolve_split(data, data_end, data_start)


def split_params(data: DataConfig) -> dict[str, str]:
    """The run params that record a resolved split.

    Args:
        data: ``DataConfig`` with resolved split boundaries.

    Returns:
        ``{split_mode, train_end_resolved, val_end_resolved,
        test_end_resolved}`` as strings (ISO dates; ``"null"`` for an
        open-ended test set).
    """
    train_end, val_end = _require_resolved(data)
    return {
        SPLIT_MODE_PARAM: data.split.mode,
        TRAIN_END_PARAM: train_end.isoformat(),
        VAL_END_PARAM: val_end.isoformat(),
        TEST_END_PARAM: (
            _OPEN_END if data.test_end is None else data.test_end.isoformat()
        ),
    }


def split_from_params(
    data: DataConfig, params: Mapping[str, object]
) -> DataConfig | None:
    """Rebuild a run's resolved split from its params.

    Args:
        data: ``DataConfig`` from the current config (paths, zone, target).
        params: The run's params (:func:`split_params` keys).

    Returns:
        ``data`` with the run's split mode and boundaries, or ``None`` when
        the params do not hold a resolved split (runs logged before the
        params existed).
    """
    keys = (TRAIN_END_PARAM, VAL_END_PARAM, TEST_END_PARAM)
    values = [params.get(key) for key in keys]
    mode = params.get(SPLIT_MODE_PARAM)
    if mode not in ("fixed", "rolling") or not all(
        isinstance(value, str) for value in values
    ):
        return None
    train_end, val_end, test_end = (str(value) for value in values)
    try:
        boundaries = {
            "train_end": date.fromisoformat(train_end),
            "val_end": date.fromisoformat(val_end),
            "test_end": None if test_end == _OPEN_END else date.fromisoformat(test_end),
        }
    except ValueError:
        logger.warning("unreadable split params %s; ignoring them", values)
        return None
    split = data.split.model_copy(update={"mode": mode})
    return data.model_copy(update={"split": split, **boundaries})
