"""``evaluation.diagnostics`` and ``evaluation.diagnose`` — diagnostics beyond MAE."""

import json
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from src.config.models import PipelineConfig
from src.evaluation.diagnose import diagnose_split, own_day_periods
from src.evaluation.diagnostics import (
    compute_diagnostics,
    prefixed,
    write_diagnostic_artifacts,
)


def _frame(y, p, days=None, slots=None):
    n = len(y)
    days = days if days is not None else [pd.Timestamp("2024-01-01")] * n
    slots = slots if slots is not None else list(range(n))
    return pd.DataFrame(
        {"delivery_date": days, "slot": slots, "y_true": y, "y_pred": p}
    )


def _baselines(pers, seas):
    return pd.DataFrame({"persistence": pers, "seasonal_naive": seas})


class TestPointAndSkill:
    def test_hand_computed(self):
        """Positive: bias, MAE quantile pieces, skill, day win, thresholds."""
        y = np.array([10.0, 20.0, 30.0, 40.0])
        p = np.array([12.0, 18.0, 33.0, 40.0])  # errors +2, -2, +3, 0
        frame = _frame(y, p)
        base = _baselines(y + 4.0, y - 8.0)
        m = compute_diagnostics(
            frame, base, resolution="daily", tail_quantile=0.25
        ).metrics
        assert m["bias"] == pytest.approx(0.75)
        assert m["mae"] == pytest.approx(1.75)
        assert m["medae"] == pytest.approx(2.0)
        assert m["skill_persistence"] == pytest.approx(1.75 / 4.0)
        assert m["skill_seasonal"] == pytest.approx(1.75 / 8.0)
        assert m["day_win_persistence"] == 1.0
        assert m["top_threshold"] == pytest.approx(np.quantile(y, 0.75))
        assert m["n"] == 4.0
        assert m["mae_rel_level"] == pytest.approx(1.75 / 25.0)

    def test_perfect_forecast(self):
        """Edge: zero error, skill 0, correlation 1, R² 1."""
        y = np.array([5.0, 9.0, 1.0, 7.0])
        m = compute_diagnostics(
            _frame(y, y), _baselines(y + 1, y + 2), resolution="daily"
        ).metrics
        assert m["mae"] == 0.0 and m["skill_persistence"] == 0.0
        assert m["corr"] == pytest.approx(1.0) and m["r2_pooled"] == pytest.approx(1.0)

    def test_bad_tail_quantile(self):
        """Negative: the tail share must be in (0, 0.5)."""
        y = np.ones(4)
        with pytest.raises(ValueError, match="tail_quantile"):
            compute_diagnostics(
                _frame(y, y), _baselines(y, y), resolution="daily", tail_quantile=0.5
            )

    def test_misaligned_inputs(self):
        """Negative: baselines must align with the frame."""
        y = np.ones(4)
        with pytest.raises(ValueError, match="rows"):
            compute_diagnostics(
                _frame(y, y), _baselines(y[:3], y[:3]), resolution="daily"
            )

    def test_nan_baseline_rows_dropped(self):
        """Edge: periods without a baseline value are left out and counted."""
        y = np.array([1.0, 2.0, 3.0, 4.0])
        pers = np.array([np.nan, 2.0, 3.0, 4.0])
        m = compute_diagnostics(
            _frame(y, y + 1), _baselines(pers, y), resolution="daily"
        )
        assert m.metrics["n"] == 3.0


class TestNegativePrices:
    def test_precision_recall(self):
        """Positive: precision and recall of forecast negative prices."""
        y = np.array([-10.0, -5.0, 20.0, 30.0])
        p = np.array([-1.0, 5.0, -2.0, 30.0])  # TP 1, FN 1, FP 1
        m = compute_diagnostics(
            _frame(y, p), _baselines(y, y), resolution="daily"
        ).metrics
        assert m["neg_n"] == 2.0 and m["neg_pred_n"] == 2.0
        assert m["neg_recall"] == pytest.approx(0.5)
        assert m["neg_precision"] == pytest.approx(0.5)
        assert m["neg_bias"] == pytest.approx(((-1 + 10) + (5 + 5)) / 2)

    def test_no_negative_prices_omits_keys(self):
        """Edge: without negative prices the neg_* errors are absent, not NaN."""
        y = np.array([1.0, 2.0, 3.0, 4.0])
        m = compute_diagnostics(
            _frame(y, y), _baselines(y, y), resolution="daily"
        ).metrics
        assert "neg_mae" not in m and "neg_recall" not in m
        assert m["neg_pred_n"] == 0.0


class TestShapeAndDirection:
    def _two_days(self):
        days = [pd.Timestamp("2024-01-01")] * 3 + [pd.Timestamp("2024-01-02")] * 3
        y = np.array([1.0, 5.0, 3.0, 2.0, 2.0, 2.0])  # day 2 constant
        p = np.array([2.0, 6.0, 4.0, 1.0, 3.0, 2.0])
        return _frame(y, p, days=days, slots=[0, 1, 2] * 2), y, p

    def test_shape_skips_constant_days(self):
        """Edge: a day with a constant price has no profile correlation."""
        frame, y, p = self._two_days()
        result = compute_diagnostics(frame, _baselines(y, y), resolution="hourly")
        assert result.metrics["shape_corr_median"] == pytest.approx(1.0)
        assert result.metrics["daily_level_mae"] == pytest.approx(0.5)
        assert list(result.by_hour.index) == [0, 1, 2]

    def test_hourly_keys_absent_at_daily(self):
        """Negative: shape and hour tables only at hourly resolution."""
        frame, y, _ = self._two_days()
        result = compute_diagnostics(frame, _baselines(y, y), resolution="daily")
        assert "shape_corr_median" not in result.metrics
        assert result.by_hour is None

    def test_direction_against_persistence(self):
        """Positive: same sign of change from the persistence value."""
        y = np.array([12.0, 8.0, 10.0, 15.0])
        anchor = np.array([10.0, 10.0, 9.0, 10.0])
        p = np.array([11.0, 11.0, 8.0, 12.0])  # right, wrong, wrong, right
        m = compute_diagnostics(
            _frame(y, p), _baselines(anchor, y), resolution="daily"
        ).metrics
        assert m["direction_acc"] == pytest.approx(0.5)


class TestArtifactsAndKeys:
    def test_prefixed(self):
        """Positive: diag_{split}_ keys."""
        assert prefixed({"bias": 1.0}, "test") == {"diag_test_bias": 1.0}

    def test_write_artifacts(self, tmp_path):
        """Positive: JSON with model and baselines, regimes CSV, hour table + plot."""
        frame, y, _ = TestShapeAndDirection()._two_days()
        result = compute_diagnostics(frame, _baselines(y, y), resolution="hourly")
        paths = write_diagnostic_artifacts(result, "val", tmp_path)
        names = sorted(p.split("\\")[-1].split("/")[-1] for p in paths)
        assert names == [
            "val_diagnostics.json",
            "val_mae_by_hour.csv",
            "val_mae_by_hour.png",
            "val_regimes.csv",
        ]
        summary = json.loads((tmp_path / "val_diagnostics.json").read_text())
        assert set(summary) == {"model", "persistence", "seasonal"}


def _cfg(**evaluation):
    return PipelineConfig.model_validate(
        {
            "data": {
                "target_col": "price_eur_mwh",
                "train_end": "2024-01-02",
                "val_end": "2024-01-03",
            },
            "model": {"type": "sklearn.dummy.DummyRegressor"},
            "evaluation": evaluation,
        }
    )


def _history(days=10):
    dates = pd.date_range("2024-01-01", periods=days, freq="D")
    idx = pd.MultiIndex.from_product(
        [dates, range(24)], names=["delivery_date", "slot"]
    )
    return pd.Series(np.arange(len(idx), dtype=float), index=idx)


def _predictions(day="2024-01-09", lead=False):
    frame = pd.DataFrame(
        {
            "delivery_date": [pd.Timestamp(day)] * 24,
            "slot": range(24),
            "y_true": np.linspace(10, 40, 24),
            "y_pred": np.linspace(12, 38, 24),
        }
    )
    if lead:
        later = frame.assign(delivery_date=pd.Timestamp(day) + pd.Timedelta(days=1))
        frame = pd.concat([frame.assign(lead=0), later.assign(lead=1)])
    return frame


class TestDiagnoseSplit:
    def test_own_day_periods_keep_lead_zero(self):
        """Positive: multi-step frames keep only the origin's own day."""
        out = own_day_periods(_predictions(lead=True))
        assert len(out) == 24 and list(out.columns) == [
            "delivery_date",
            "slot",
            "y_true",
            "y_pred",
        ]

    def test_missing_keys(self):
        """Negative: predictions need period keys."""
        with pytest.raises(KeyError, match="slot"):
            own_day_periods(_predictions().drop(columns=["slot"]))

    def test_diagnose_logs_prefixed_metrics_and_artifacts(self, tmp_path):
        """Positive: diag_test_* metrics and the artifact files."""
        out = diagnose_split(_cfg(), _predictions(), _history(), "test", tmp_path)
        assert out is not None
        assert "diag_test_skill_persistence" in out.metrics
        assert len(out.artifact_paths) == 4

    def test_disabled(self, tmp_path):
        """Negative: evaluation.diagnostics.enabled false -> None."""
        cfg = _cfg(diagnostics={"enabled": False})
        assert diagnose_split(cfg, _predictions(), _history(), "test", tmp_path) is None

    def test_no_plots_no_files(self, tmp_path):
        """Edge: generate_plots false -> metrics, but no report files."""
        out = diagnose_split(
            _cfg(generate_plots=False), _predictions(), _history(), "val", tmp_path
        )
        assert out is not None and out.artifact_paths == []
        assert not any(tmp_path.iterdir())

    def test_failure_is_a_warning(self, tmp_path):
        """Negative: no history for the baselines -> None, never an exception."""
        with mock.patch("src.evaluation.diagnose.logger") as log:
            out = diagnose_split(
                _cfg(), _predictions(day="2030-01-01"), _history(), "test", tmp_path
            )
        assert out is None
        log.warning.assert_called_once()
