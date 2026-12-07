"""Unit tests for common/splits.py — fixed and rolling train/val/test splits.

Pins the fixed split (unchanged masks), the rolling arithmetic anchored to the
newest complete delivery day (including across a DST switch), the open/closed
test end, the unresolved-split guard and the run-param round trip.
"""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.common.clock import delivery_dates
from src.common.splits import (
    get_split_masks,
    last_complete_date,
    resolve_split,
    resolve_split_for_frame,
    split_from_params,
    split_ids_for_dates,
    split_params,
)
from src.config.models import DataConfig

TZ = "Europe/Warsaw"


def _fixed(**dates) -> DataConfig:
    return DataConfig.model_validate(
        {
            "target_col": "price_eur_mwh",
            "train_end": "2023-12-31",
            "val_end": "2024-01-01",
            **dates,
        }
    )


def _rolling(val_days: int = 2, test_days: int = 1) -> DataConfig:
    return DataConfig.model_validate(
        {
            "target_col": "price_eur_mwh",
            "split": {"mode": "rolling", "val_days": val_days, "test_days": test_days},
        }
    )


def _hourly(start_local: str, days: int) -> pd.DataFrame:
    """Hourly frame covering ``days`` whole local delivery days."""
    start = pd.Timestamp(start_local, tz=TZ)
    end = start + pd.DateOffset(days=days)
    stamps = pd.date_range(start, end, freq="h", inclusive="left").tz_convert("UTC")
    return pd.DataFrame(
        {"timestamp": stamps, "price_eur_mwh": np.arange(len(stamps), dtype=float)}
    )


class TestFixedSplit:
    """The fixed split keeps its masks; ``test_end`` optionally bounds test."""

    def test_masks_unchanged(self, sample_df):
        """Positive: one delivery day per split, every row covered."""
        train, val, test = get_split_masks(sample_df, _fixed())
        assert (train.sum(), val.sum(), test.sum()) == (24, 24, 24)
        assert (train | val | test).all()
        assert not (train & val).any() and not (val & test).any()

    def test_resolve_returns_config_unchanged(self, sample_df):
        """Positive: a fixed split is not re-resolved from the data."""
        data = _fixed()
        assert resolve_split(data, date(2030, 1, 1)) is data
        assert resolve_split_for_frame(data, sample_df) is data

    def test_test_end_excludes_later_rows(self, sample_df):
        """Negative: rows on/after test_end fall in no split."""
        data = _fixed(
            train_end="2023-12-30", val_end="2023-12-31", test_end="2024-01-01"
        )
        train, val, test = get_split_masks(sample_df, data)
        assert (train.sum(), val.sum(), test.sum()) == (0, 24, 24)
        assert (~(train | val | test)).sum() == 24


class TestLastCompleteDate:
    """``data_end`` = the newest delivery day with every price present."""

    def test_trailing_incomplete_day_skipped(self):
        """Positive: a day with a missing price is not complete."""
        frame = _hourly("2024-03-01", 3)
        frame.loc[frame.index[-1], "price_eur_mwh"] = np.nan
        assert last_complete_date(frame, "price_eur_mwh", TZ) == date(2024, 3, 2)

    def test_no_complete_day_raises(self):
        """Negative: an all-NaN target has no data_end."""
        frame = _hourly("2024-03-01", 1).assign(price_eur_mwh=np.nan)
        with pytest.raises(ValueError, match="complete"):
            last_complete_date(frame, "price_eur_mwh", TZ)


class TestRollingSplit:
    """Rolling boundaries are anchored to data_end (half-open, local dates)."""

    def test_arithmetic(self):
        """Positive: test = last test_days days, val = val_days before it."""
        data = resolve_split(_rolling(val_days=182, test_days=28), date(2026, 11, 30))
        assert data.test_end == date(2026, 12, 1)
        assert data.val_end == date(2026, 11, 3)
        assert data.train_end == date(2026, 5, 5)
        assert data.split.mode == "rolling"

    def test_masks_across_dst(self):
        """Positive: the autumn DST day (25 hours) stays whole in one split."""
        # Delivery days 2026-10-21 .. 2026-10-26; DST ends on 2026-10-25.
        frame = _hourly("2026-10-21", 6)
        data = resolve_split_for_frame(_rolling(val_days=2, test_days=2), frame)
        assert (data.train_end, data.val_end, data.test_end) == (
            date(2026, 10, 23),
            date(2026, 10, 25),
            date(2026, 10, 27),
        )
        train, val, test = get_split_masks(frame, data)
        dates = pd.Series(delivery_dates(frame["timestamp"], TZ))
        assert test.sum() == 25 + 24
        assert set(dates[test].dt.date) == {date(2026, 10, 25), date(2026, 10, 26)}
        assert train.sum() == 48 and val.sum() == 48

    def test_rows_after_data_end_in_no_split(self):
        """Negative: an incomplete trailing day is outside every split."""
        frame = _hourly("2024-03-01", 5)
        frame.loc[frame.index[-1], "price_eur_mwh"] = np.nan
        data = resolve_split_for_frame(_rolling(val_days=1, test_days=1), frame)
        train, val, test = get_split_masks(frame, data)
        assert (train.sum(), val.sum(), test.sum()) == (48, 24, 24)
        assert not (train | val | test)[-24:].any()

    def test_no_training_data_raises(self):
        """Negative: windows longer than the data leave train empty."""
        frame = _hourly("2024-03-01", 3)
        with pytest.raises(ValueError, match="no training data"):
            resolve_split_for_frame(_rolling(val_days=2, test_days=1), frame)

    def test_unresolved_split_refused(self, sample_df):
        """Negative: masks need concrete boundaries."""
        with pytest.raises(ValueError, match="resolve_split"):
            get_split_masks(sample_df, _rolling())
        with pytest.raises(ValueError, match="resolve_split"):
            split_ids_for_dates(pd.DatetimeIndex(["2024-01-01"]), _rolling())


class TestSplitParams:
    """The resolved split round-trips through run params."""

    def test_round_trip_rolling(self):
        """Positive: params rebuild the same boundaries and mode."""
        resolved = resolve_split(_rolling(), date(2024, 3, 10))
        params = split_params(resolved)
        assert params == {
            "split_mode": "rolling",
            "train_end_resolved": "2024-03-08",
            "val_end_resolved": "2024-03-10",
            "test_end_resolved": "2024-03-11",
        }
        rebuilt = split_from_params(_fixed(), params)
        assert rebuilt is not None
        assert rebuilt.split.mode == "rolling"
        assert (rebuilt.train_end, rebuilt.val_end, rebuilt.test_end) == (
            resolved.train_end,
            resolved.val_end,
            resolved.test_end,
        )

    def test_round_trip_fixed_open_end(self):
        """Positive: an open-ended fixed test set stays open."""
        params = split_params(_fixed())
        assert params["test_end_resolved"] == "null"
        rebuilt = split_from_params(_rolling(), params)
        assert rebuilt is not None and rebuilt.test_end is None
        assert rebuilt.train_end == date(2023, 12, 31)

    @pytest.mark.parametrize(
        "params",
        [
            {},
            {"split_mode": "fixed", "train_end_resolved": "2024-01-01"},
            {
                "split_mode": "weird",
                "train_end_resolved": "2024-01-01",
                "val_end_resolved": "2024-02-01",
                "test_end_resolved": "null",
            },
            {
                "split_mode": "fixed",
                "train_end_resolved": "not-a-date",
                "val_end_resolved": "2024-02-01",
                "test_end_resolved": "null",
            },
        ],
    )
    def test_missing_or_bad_params_give_none(self, params):
        """Negative: runs without (valid) split params are not rebuilt."""
        assert split_from_params(_fixed(), params) is None

    def test_unresolved_params_refused(self):
        """Negative: an unresolved rolling split cannot be logged."""
        with pytest.raises(ValueError):
            split_params(_rolling())
