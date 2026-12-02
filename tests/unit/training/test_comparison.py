"""Unit tests for training/comparison.py — Diebold–Mariano pipeline.

All MLflow is mocked — no tracking server in unit tests.
"""

from __future__ import annotations

from unittest import mock

import numpy as np
import pandas as pd
import pytest

from src.config.models import PipelineConfig
from src.training.comparison import (
    DMRow,
    compare_runs,
    dm_test,
    load_predictions,
    log_dm_result,
    loss_from_errors,
)

# ---------------------------------------------------------------------------
# loss_from_errors
# ---------------------------------------------------------------------------


class TestLossFromErrorsAbs:
    def test_abs_binding(self):
        err = np.array([-3.0, 0.0, 2.0])
        result = loss_from_errors(err, "abs")
        assert np.array_equal(result, np.array([3.0, 0.0, 2.0]))

    def test_sq_binding(self):
        err = np.array([-3.0, 0.0, 2.0])
        result = loss_from_errors(err, "sq")
        assert np.array_equal(result, np.array([9.0, 0.0, 4.0]))

    def test_unknown_loss_raises(self):
        err = np.array([1.0, 2.0])
        with pytest.raises(ValueError, match="Unknown DM loss"):
            loss_from_errors(err, "huber")


# ---------------------------------------------------------------------------
# dm_test
# ---------------------------------------------------------------------------


class TestDMTestDegenerate:
    def test_identical_losses_no_significant_difference(self):
        loss_a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        loss_b = loss_a.copy()
        result = dm_test(loss_a, loss_b, h=1)
        assert result.statistic == 0.0
        assert result.p_value == 1.0
        assert result.verdict == "no significant difference"

    def test_constant_differential_no_significant_difference(self):
        # Constant non-zero differential -> long-run variance is 0 -> degenerate.
        loss_a = np.array([2.0, 2.0, 2.0, 2.0])
        loss_b = np.array([1.0, 1.0, 1.0, 1.0])
        result = dm_test(loss_a, loss_b, h=1)
        assert result.statistic == 0.0
        assert result.p_value == 1.0
        assert result.verdict == "no significant difference"

    def test_too_few_observations_raises(self):
        loss_a = np.array([1.0, 2.0])
        loss_b = np.array([1.0, 1.0])
        with pytest.raises(ValueError, match="at least 3 observations"):
            dm_test(loss_a, loss_b, h=1)


class TestDMTestHappyPath:
    def test_significant_better_candidate(self):
        # Candidate losses consistently lower than reference -> candidate better.
        rng = np.random.default_rng(42)
        loss_ref = rng.normal(5.0, 1.0, size=50)
        loss_cand = loss_ref - 0.8  # consistent improvement
        result = dm_test(loss_cand, loss_ref, h=1)
        assert result.p_value < 0.05
        assert "better" in result.verdict
        assert result.statistic < 0  # d_bar = cand - ref < 0

    def test_significant_worse_candidate(self):
        rng = np.random.default_rng(42)
        loss_ref = rng.normal(5.0, 1.0, size=50)
        loss_cand = loss_ref + 0.8  # consistent worsening
        result = dm_test(loss_cand, loss_ref, h=1)
        assert result.p_value < 0.05
        assert "worse" in result.verdict
        assert result.statistic > 0  # d_bar = cand - ref > 0

    def test_no_significant_difference(self):
        rng = np.random.default_rng(7)
        loss_ref = rng.normal(5.0, 1.0, size=50)
        loss_cand = loss_ref + rng.normal(0.0, 0.05, size=50)  # tiny noise
        result = dm_test(loss_cand, loss_ref, h=1)
        assert result.p_value >= 0.05
        assert result.verdict == "no significant difference"


# ---------------------------------------------------------------------------
# load_predictions
# ---------------------------------------------------------------------------


def _make_cfg(tmp_path) -> PipelineConfig:
    return PipelineConfig.model_validate(
        {
            "data": {
                "target_col": "price_eur_mwh",
                "train_end": "2023-12-31",
                "val_end": "2024-01-01",
            },
            "model": {"type": "sklearn.dummy.DummyRegressor"},
            "mlflow": {"tracking_uri": "http://localhost:5000"},
        }
    )


class TestLoadPredictionsMissingArtifact:
    @mock.patch("src.training.comparison.mlflow.artifacts.download_artifacts")
    def test_missing_artifact_raises_actionable(self, mock_download, tmp_path):
        mock_download.side_effect = Exception("artifact not found")
        cfg = _make_cfg(tmp_path)
        with pytest.raises(ValueError, match="Missing predictions artifact"):
            load_predictions(cfg, "run-123", "val")

    @mock.patch("src.training.comparison.mlflow.artifacts.download_artifacts")
    def test_missing_columns_raises(self, mock_download, tmp_path):
        local = tmp_path / "preds.parquet"
        pd.DataFrame({"a": [1]}).to_parquet(local)
        mock_download.return_value = str(local)
        cfg = _make_cfg(tmp_path)
        with pytest.raises(ValueError, match="missing columns"):
            load_predictions(cfg, "run-123", "val")


class TestLoadPredictionsHappyPath:
    @mock.patch("src.training.comparison.mlflow.artifacts.download_artifacts")
    def test_returns_expected_columns(self, mock_download, tmp_path):
        local = tmp_path / "preds.parquet"
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC"),
                "y_true": [1.0, 2.0, 3.0],
                "y_pred": [1.1, 2.1, 3.1],
            }
        )
        df.to_parquet(local, index=False)
        mock_download.return_value = str(local)
        cfg = _make_cfg(tmp_path)
        result = load_predictions(cfg, "run-123", "val")
        assert list(result.columns) == ["timestamp", "y_true", "y_pred"]
        assert len(result) == 3

    @mock.patch("src.training.comparison.mlflow.artifacts.download_artifacts")
    def test_long_format_keeps_step_one(self, mock_download, tmp_path):
        """Positive: multi-step predictions are reduced to horizon_step == 1."""
        local = tmp_path / "preds.parquet"
        ts = pd.date_range("2024-01-01", periods=2, freq="h", tz="UTC")
        pd.DataFrame(
            {
                "origin_timestamp": [ts[0], ts[0], ts[1], ts[1]],
                "horizon_step": [1, 2, 1, 2],
                "timestamp": [ts[0], ts[1], ts[1], ts[1] + pd.Timedelta(hours=1)],
                "y_true": [1.0, 2.0, 2.0, 3.0],
                "y_pred": [1.1, 2.2, 2.1, 3.3],
            }
        ).to_parquet(local, index=False)
        mock_download.return_value = str(local)
        result = load_predictions(_make_cfg(tmp_path), "run-123", "val")
        assert len(result) == 2
        assert (result["horizon_step"] == 1).all()
        assert list(result["y_pred"]) == [1.1, 2.1]


# ---------------------------------------------------------------------------
# compare_runs
# ---------------------------------------------------------------------------


class TestCompareRunsMissingArtifact:
    @mock.patch("src.training.comparison.load_predictions")
    def test_candidate_missing_artifact_returns_row(self, mock_load, tmp_path):
        cfg = _make_cfg(tmp_path)
        ref_df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC"),
                "y_true": [1.0, 2.0, 3.0],
                "y_pred": [1.1, 2.1, 3.1],
            }
        )
        # Reference loads fine; candidate raises.
        mock_load.side_effect = [ref_df, ValueError("missing")]
        rows = compare_runs(
            cfg,
            candidate_ids=["ref-run", "cand-missing"],
            reference_id="ref-run",
            split="val",
            loss="abs",
        )
        assert len(rows) == 2
        cand_row = rows[1]
        assert cand_row.candidate_id == "cand-missing"
        assert cand_row.statistic is None
        assert cand_row.p_value is None
        assert cand_row.verdict == "artifact missing"


class TestCompareRunsTimestampMismatch:
    @mock.patch("src.training.comparison.load_predictions")
    def test_timestamp_mismatch_raises(self, mock_load, tmp_path):
        cfg = _make_cfg(tmp_path)
        ref_df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC"),
                "y_true": [1.0, 2.0, 3.0],
                "y_pred": [1.1, 2.1, 3.1],
            }
        )
        cand_df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-02", periods=3, freq="h", tz="UTC"),
                "y_true": [1.0, 2.0, 3.0],
                "y_pred": [1.1, 2.1, 3.1],
            }
        )
        mock_load.side_effect = [ref_df, cand_df]
        with pytest.raises(ValueError, match="Timestamp mismatch"):
            compare_runs(
                cfg,
                candidate_ids=["cand"],
                reference_id="ref",
                split="val",
                loss="abs",
            )


class TestCompareRunsCandidateEqualsReference:
    @mock.patch("src.training.comparison.load_predictions")
    def test_candidate_is_reference_returns_special_row(self, mock_load, tmp_path):
        cfg = _make_cfg(tmp_path)
        ref_df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC"),
                "y_true": [1.0, 2.0, 3.0],
                "y_pred": [1.1, 2.1, 3.1],
            }
        )
        mock_load.return_value = ref_df
        rows = compare_runs(
            cfg,
            candidate_ids=["ref-run"],
            reference_id="ref-run",
            split="val",
            loss="abs",
        )
        assert len(rows) == 1
        row = rows[0]
        assert row.candidate_id == "ref-run"
        assert row.statistic is None
        assert row.p_value is None
        assert row.verdict == "candidate == reference"


class TestCompareRunsHappyPath:
    @mock.patch("src.training.comparison.load_predictions")
    def test_computes_dm_row(self, mock_load, tmp_path):
        cfg = _make_cfg(tmp_path)
        cfg.temporal.horizon = 1
        ref_df = pd.DataFrame(
            {
                "timestamp": pd.date_range(
                    "2024-01-01", periods=10, freq="h", tz="UTC"
                ),
                "y_true": np.linspace(1.0, 10.0, 10),
                "y_pred": np.linspace(1.0, 10.0, 10),  # zero error
            }
        )
        # Candidate has small errors -> loss_a > loss_b -> candidate worse.
        cand_df = pd.DataFrame(
            {
                "timestamp": pd.date_range(
                    "2024-01-01", periods=10, freq="h", tz="UTC"
                ),
                "y_true": np.linspace(1.0, 10.0, 10),
                "y_pred": np.linspace(1.0, 10.0, 10) + 0.5,
            }
        )
        mock_load.side_effect = [ref_df, cand_df]
        rows = compare_runs(
            cfg,
            candidate_ids=["cand"],
            reference_id="ref",
            split="val",
            loss="sq",
        )
        assert len(rows) == 1
        row = rows[0]
        assert row.statistic is not None
        assert row.p_value is not None
        assert row.verdict is not None
        # candidate predictions are worse (positive error diff) -> "worse" or NSD.
        assert "worse" in row.verdict or "no significant" in row.verdict


# ---------------------------------------------------------------------------
# log_dm_result
# ---------------------------------------------------------------------------


class TestLogDmResult:
    @mock.patch("src.training.comparison.mlflow")
    def test_logs_pvalue_and_params(self, mock_mlflow, tmp_path):
        cfg = _make_cfg(tmp_path)
        row = DMRow(
            candidate_id="cand-run",
            reference_id="ref-run",
            split="val",
            loss="abs",
            statistic=2.5,
            p_value=0.03,
            verdict="significant: candidate is better than reference (p=0.03)",
        )
        mock_run = mock.MagicMock()
        mock_mlflow.start_run.return_value.__enter__.return_value = mock_run

        log_dm_result(cfg, "cand-run", "ref-run", row)

        mock_mlflow.set_tracking_uri.assert_called_once_with("http://localhost:5000")
        mock_mlflow.log_metric.assert_called_once_with("dm_pvalue", 0.03)
        calls = {
            call.args[0]: call.args[1] for call in mock_mlflow.set_tag.call_args_list
        }
        assert calls["dm_verdict"] == row.verdict
        assert calls["dm_reference_run_id"] == "ref-run"

    @mock.patch("src.training.comparison.mlflow")
    def test_skips_pvalue_when_none(self, mock_mlflow, tmp_path):
        cfg = _make_cfg(tmp_path)
        row = DMRow(
            candidate_id="cand-run",
            reference_id="ref-run",
            split="val",
            loss="abs",
            statistic=None,
            p_value=None,
            verdict="artifact missing",
        )
        mock_run = mock.MagicMock()
        mock_mlflow.start_run.return_value.__enter__.return_value = mock_run

        log_dm_result(cfg, "cand-run", "ref-run", row)

        mock_mlflow.log_metric.assert_not_called()
        calls = {
            call.args[0]: call.args[1] for call in mock_mlflow.set_tag.call_args_list
        }
        assert calls["dm_verdict"] == "artifact missing"
