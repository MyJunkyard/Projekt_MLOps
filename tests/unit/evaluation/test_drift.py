"""Unit tests for evaluation/drift.py — accuracy and input drift by distance.

Synthetic frames only (no MLflow, no superset): they pin the bucket
boundaries, the skill ratio, the HAC trend test and the input-drift shares.
"""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.common.schema import ColumnRole, ColumnSpec, FeatureSchema
from src.evaluation import drift

TRAIN_END = date(2024, 1, 1)


def _keys(days: int, slots: int = 2, start: str = "2024-01-01") -> pd.DataFrame:
    dates = pd.date_range(start, periods=days, freq="D")
    return pd.DataFrame(
        {
            "delivery_date": np.repeat(dates, slots),
            "slot": np.tile(np.arange(slots), days),
        }
    )


def _predictions(
    keys: pd.DataFrame, y_true: np.ndarray, err: np.ndarray
) -> pd.DataFrame:
    out = keys.copy()
    out["y_true"] = y_true
    out["y_pred"] = y_true + err
    return out


class TestBuckets:
    def test_bucket_days(self):
        """Positive: 3 average months = 91 days, 1 month = 30."""
        assert drift.bucket_days(3) == 91
        assert drift.bucket_days(1) == 30

    def test_bucket_days_rejects_zero(self):
        """Negative: a bucket of 0 months is invalid."""
        with pytest.raises(ValueError, match="months"):
            drift.bucket_days(0)

    def test_train_end_is_bucket_zero_and_boundaries(self):
        """Edge: train_end (first val day) = bucket 0; day 91 opens bucket 1;
        the last training day is negative."""
        dates = pd.to_datetime(["2023-12-31", "2024-01-01", "2024-03-31", "2024-04-01"])
        assert drift.distance_days(dates, TRAIN_END).tolist() == [-1, 0, 90, 91]
        assert drift.distance_buckets(dates, TRAIN_END, 3).tolist() == [-1, 0, 0, 1]


class TestErrorsAndSkill:
    @pytest.fixture
    def errors(self):
        keys = _keys(182)
        y = np.full(len(keys), 50.0)
        days = drift.distance_days(keys["delivery_date"], TRAIN_END)
        # Run "a": error 1 in bucket 0 and 3 in bucket 1; run "b": always 2.
        err_a = np.where(days < 91, 1.0, 3.0)
        preds = {
            "a": _predictions(keys, y, err_a),
            "b": _predictions(keys, y, np.full(len(keys), -2.0)),
        }
        base = pd.DataFrame(
            {drift.PERSISTENCE: y + 4.0, drift.SEASONAL_NAIVE: y + 8.0},
            index=pd.MultiIndex.from_frame(keys),
        )
        for p in preds.values():
            p[drift.SPLIT_COL] = np.where(days < 91, "val", "test")
        return drift.error_frame(preds, base)

    def test_error_frame_columns(self, errors):
        """Positive: absolute errors per run and baseline, split kept."""
        assert list(errors.columns) == [
            "y_true",
            "a",
            "b",
            drift.PERSISTENCE,
            drift.SEASONAL_NAIVE,
            drift.SPLIT_COL,
        ]
        assert (errors["b"] == 2.0).all()
        assert (errors[drift.PERSISTENCE] == 4.0).all()

    def test_error_frame_keeps_common_periods_only(self):
        """Edge: periods missing from one run are dropped for all runs."""
        keys = _keys(10)
        y = np.arange(len(keys), dtype=float)
        full = _predictions(keys, y, np.ones(len(keys)))
        frame = drift.error_frame({"a": full, "b": full.iloc[:6]})
        assert len(frame) == 6

    def test_error_frame_rejects_empty(self):
        """Negative: no runs at all."""
        with pytest.raises(ValueError, match="at least one run"):
            drift.error_frame({})

    def test_skill_by_bucket_is_mae_ratio(self, errors):
        """Positive: skill = run MAE / persistence MAE per bucket."""
        skill = drift.skill_by_bucket(errors, TRAIN_END, 3)
        assert skill.loc[0, "a"] == pytest.approx(0.25)
        assert skill.loc[1, "a"] == pytest.approx(0.75)
        assert skill.loc[0, "b"] == pytest.approx(0.5)
        assert skill.loc[0, "persistence_mae"] == pytest.approx(4.0)
        assert skill.loc[0, "n_days"] == 91
        assert skill.loc[0, drift.SPLIT_COL] == "val"
        assert skill.loc[1, drift.SPLIT_COL] == "test"

    def test_skill_vs_seasonal_naive(self, errors):
        """Positive: another reference changes the denominator."""
        skill = drift.skill_by_bucket(errors, TRAIN_END, 3, drift.SEASONAL_NAIVE)
        assert skill.loc[0, "a"] == pytest.approx(0.125)

    def test_skill_unknown_reference(self, errors):
        """Negative: the reference must be an error column."""
        with pytest.raises(KeyError, match="reference"):
            drift.skill_by_bucket(errors, TRAIN_END, 3, "nope")

    def test_same_season_table(self, errors):
        """Positive: (run, quarter) rows, one column per year."""
        table = drift.same_season(errors)
        assert list(table.columns) == [2024]
        assert table.loc[("a", "Q1"), 2024] == pytest.approx(0.25)
        assert table.loc[("b", "Q2"), 2024] == pytest.approx(0.5)


class TestBaselineForecasts:
    def test_persistence_and_seasonal_naive_lookup(self):
        """Positive: persistence = same slot D-1, seasonal naive = D-7."""
        hist_keys = _keys(20, slots=1)
        history = pd.Series(
            np.arange(20, dtype=float),
            index=pd.MultiIndex.from_frame(hist_keys),
        )
        target = hist_keys.iloc[[10]].reset_index(drop=True)
        out = drift.baseline_forecasts(
            target, history, resolution="hourly", season_length=7
        )
        assert out.loc[0, drift.PERSISTENCE] == 9.0
        assert out.loc[0, drift.SEASONAL_NAIVE] == 3.0


class TestTrend:
    def test_hac_slope_recovers_planted_slope(self):
        """Positive: a linear trend plus noise is recovered within 3 SE."""
        rng = np.random.default_rng(0)
        x = np.linspace(0, 3, 1000)
        y = 0.5 + 0.8 * x + rng.normal(0, 1, 1000)
        intercept, slope, se, lags = drift.hac_slope(y, x)
        assert abs(slope - 0.8) < 3 * se
        assert abs(intercept - 0.5) < 0.3
        assert lags > 0

    def test_hac_slope_rejects_constant_x(self):
        """Negative: x without variation has no slope."""
        with pytest.raises(ValueError, match="varying"):
            drift.hac_slope([1.0, 2.0, 3.0], [1.0, 1.0, 1.0])

    def test_gap_trend_detects_growing_gap(self):
        """Positive: run b degrades linearly against run a -> small p."""
        keys = _keys(730)
        rng = np.random.default_rng(1)
        days = drift.distance_days(keys["delivery_date"], TRAIN_END)
        y = np.zeros(len(keys))
        err_a = np.abs(rng.normal(0, 1, len(keys)))
        err_b = err_a + days / 365.25
        errors = drift.error_frame(
            {"a": _predictions(keys, y, err_a), "b": _predictions(keys, y, err_b)}
        )
        res = drift.gap_trend(errors, "a", "b", TRAIN_END)
        assert res.slope_per_year == pytest.approx(1.0, abs=1e-6)
        assert res.p_value < 1e-6
        assert res.n_days == 730

    def test_gap_trend_null(self):
        """Edge: no trend in the gap -> p well above 0.05 for this seed."""
        keys = _keys(730)
        rng = np.random.default_rng(2)
        y = np.zeros(len(keys))
        errors = drift.error_frame(
            {
                "a": _predictions(keys, y, rng.normal(0, 1, len(keys))),
                "b": _predictions(keys, y, rng.normal(0, 1, len(keys))),
            }
        )
        res = drift.gap_trend(errors, "a", "b", TRAIN_END)
        assert res.p_value > 0.05

    def test_gap_trend_unknown_run(self):
        """Negative: both labels must be in the error frame."""
        keys = _keys(10)
        errors = drift.error_frame({"a": _predictions(keys, np.zeros(20), np.ones(20))})
        with pytest.raises(KeyError, match="'b'"):
            drift.gap_trend(errors, "a", "b", TRAIN_END)


class TestInputDrift:
    @pytest.fixture
    def setup(self):
        rng = np.random.default_rng(3)
        n_train, n_later = 2000, 1000
        dates = pd.date_range("2018-07-06", periods=n_train + n_later, freq="D")
        stable = rng.normal(0, 1, n_train + n_later)
        shifted = np.concatenate([rng.normal(0, 1, n_train), rng.normal(5, 1, n_later)])
        frame = pd.DataFrame(
            {"delivery_date": dates, "temp": stable, "solar": shifted, "label": "x"}
        )
        schema = FeatureSchema(
            columns={
                "temp": ColumnSpec(
                    name="temp", role=ColumnRole.FEATURE, family="weather.level"
                ),
                "solar": ColumnSpec(
                    name="solar", role=ColumnRole.FEATURE, family="external.generation"
                ),
                "label": ColumnSpec(
                    name="label",
                    role=ColumnRole.FEATURE,
                    family="calendar.basic",
                    dtype="object",
                ),
            }
        )
        train_end = dates[n_train].date()
        train_mask = np.asarray(dates < pd.Timestamp(train_end))
        buckets = drift.distance_buckets(dates, train_end, 3)
        return frame, schema, train_mask, buckets

    def test_stable_column_stays_near_two_percent(self, setup):
        """Positive: an unchanged distribution leaves ~2 % outside [p1, p99]."""
        table = drift.column_drift(*setup)
        temp = table[table["column"] == "temp"]["share_outside"]
        assert temp.mean() == pytest.approx(0.02, abs=0.015)

    def test_shifted_column_is_flagged(self, setup):
        """Positive: a +5 SD shift puts nearly all values outside, shift ~5."""
        table = drift.column_drift(*setup)
        solar = table[table["column"] == "solar"]
        assert solar["share_outside"].min() > 0.9
        assert solar["shift"].mean() == pytest.approx(5.0, abs=0.3)

    def test_non_numeric_and_training_rows_ignored(self, setup):
        """Edge: object columns are skipped; only buckets >= 0 appear."""
        table = drift.column_drift(*setup)
        assert set(table["column"]) == {"temp", "solar"}
        assert table["bucket"].min() == 0

    def test_family_and_top_tables(self, setup):
        """Positive: family medians and the top-column ranking."""
        table = drift.column_drift(*setup)
        fam = drift.family_drift(table)
        assert fam.loc["external.generation"].min() > 0.9
        top = drift.top_drifting_columns(table, n=1)
        assert top.loc[0, "column"] == "solar"


class TestMarkdown:
    def test_renders_header_and_nan(self):
        """Positive: header row, separator, NaN as an em dash."""
        text = drift.to_markdown(pd.DataFrame({"x": [1.0, np.nan]}), index=False)
        lines = text.splitlines()
        assert lines[0] == "| x |"
        assert lines[2] == "| 1.000 |"
        assert lines[3] == "| — |"
