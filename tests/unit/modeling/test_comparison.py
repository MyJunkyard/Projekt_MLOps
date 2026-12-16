"""Unit tests for modeling/comparison.py — Diebold–Mariano pipeline.

All MLflow is mocked — no tracking server in unit tests.
"""

from __future__ import annotations

from unittest import mock

import numpy as np
import pandas as pd
import pytest
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST

from src.common.errors import TrackingUnavailableError
from src.config.models import PipelineConfig
from src.modeling.comparison import (
    DMRow,
    NoTrajectoryError,
    compare_frames,
    compare_runs,
    dm_test,
    load_predictions,
    log_dm_result,
    loss_from_errors,
    newey_west_lags,
    periods_spanned,
    trajectory_losses,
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
    @mock.patch("src.modeling.comparison.mlflow.artifacts.download_artifacts")
    def test_missing_artifact_raises_actionable(self, mock_download, tmp_path):
        """Negative: an absent artifact names the command that logs it."""
        mock_download.side_effect = MlflowException(
            "Failed to download artifacts", error_code=RESOURCE_DOES_NOT_EXIST
        )
        cfg = _make_cfg(tmp_path)
        with pytest.raises(ValueError, match="Missing predictions artifact"):
            load_predictions(cfg, "run-123", "val")

    @mock.patch("src.modeling.comparison.mlflow.artifacts.download_artifacts")
    def test_unreachable_server_is_not_a_missing_artifact(
        self, mock_download, tmp_path
    ):
        """Negative: an outage never reads as "run evaluate first"."""
        mock_download.side_effect = MlflowException("API request failed")
        cfg = _make_cfg(tmp_path)
        with pytest.raises(TrackingUnavailableError) as raised:
            load_predictions(cfg, "run-123", "val")
        assert raised.value.transient

    @mock.patch("src.modeling.comparison.mlflow.artifacts.download_artifacts")
    def test_missing_columns_raises(self, mock_download, tmp_path):
        local = tmp_path / "preds.parquet"
        pd.DataFrame({"a": [1]}).to_parquet(local)
        mock_download.return_value = str(local)
        cfg = _make_cfg(tmp_path)
        with pytest.raises(ValueError, match="missing columns"):
            load_predictions(cfg, "run-123", "val")


class TestLoadPredictionsHappyPath:
    @mock.patch("src.modeling.comparison.mlflow.artifacts.download_artifacts")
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

    @mock.patch("src.modeling.comparison.mlflow.artifacts.download_artifacts")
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


    @mock.patch("src.modeling.comparison.mlflow.artifacts.download_artifacts")
    def test_day_ahead_artifact_keeps_lead_zero(self, mock_download, tmp_path):
        """Positive: a day-ahead run contributes every hour of its own day."""
        local = tmp_path / "preds.parquet"
        _day_ahead(n_days=2, days_ahead=2).to_parquet(local, index=False)
        mock_download.return_value = str(local)
        result = load_predictions(_make_cfg(tmp_path), "run-123", "val")
        assert len(result) == 2 * 24
        assert (result["lead"] == 0).all()


def _day_ahead(n_days=30, days_ahead=1, seed=0):
    """Long-format day-ahead predictions: one origin per day, 24 slots/day."""
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(n_days):
        day = pd.Timestamp("2024-01-01") + pd.Timedelta(days=d)
        origin = pd.Timestamp(day - pd.Timedelta(hours=13), tz="UTC")
        for step in range(24 * days_ahead):
            lead, slot = divmod(step, 24)
            y = float(rng.normal(50, 5))
            rows.append(
                {
                    "origin_timestamp": origin,
                    "horizon_step": step + 1,
                    "lead": lead,
                    "timestamp": pd.Timestamp(
                        day + pd.Timedelta(days=lead, hours=slot - 1), tz="UTC"
                    ),
                    "delivery_date": day + pd.Timedelta(days=lead),
                    "slot": slot,
                    "y_true": y,
                    "y_pred": y + 1.0,
                }
            )
    return pd.DataFrame(rows)


class TestPeriodsSpanned:
    def test_day_ahead_spans_one_day(self):
        assert periods_spanned(_day_ahead(days_ahead=1, n_days=3)) == 1

    def test_three_days_ahead(self):
        assert periods_spanned(_day_ahead(days_ahead=3, n_days=3)) == 3

    def test_falls_back_to_steps_without_delivery_dates(self):
        df = _day_ahead(n_days=2).drop(columns=["delivery_date"])
        assert periods_spanned(df) == 24


# ---------------------------------------------------------------------------
# compare_runs
# ---------------------------------------------------------------------------


class TestCompareRunsMissingArtifact:
    @mock.patch("src.modeling.comparison.load_predictions")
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
    @mock.patch("src.modeling.comparison.load_predictions")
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
    @mock.patch("src.modeling.comparison.load_predictions")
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
    @mock.patch("src.modeling.comparison.load_predictions")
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
    @mock.patch("src.modeling.comparison.mlflow")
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
        mock_mlflow.log_metric.assert_called_once_with("dm_pvalue_one_step", 0.03)
        calls = {
            call.args[0]: call.args[1] for call in mock_mlflow.set_tag.call_args_list
        }
        assert calls["dm_verdict_one_step"] == row.verdict
        assert calls["dm_reference_run_id_one_step"] == "ref-run"

    @mock.patch("src.modeling.comparison.mlflow")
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
        assert calls["dm_verdict_one_step"] == "artifact missing"


    @mock.patch("src.modeling.comparison.mlflow")
    def test_keys_carry_the_mode(self, mock_mlflow, tmp_path):
        """Positive: a trajectory result never overwrites the one_step one."""
        row = DMRow(
            candidate_id="cand-run",
            reference_id="ref-run",
            split="test",
            loss="abs",
            statistic=1.0,
            p_value=0.2,
            verdict="no significant difference",
            mode="trajectory",
            lags=23,
            n_pairs=500,
        )
        log_dm_result(_make_cfg(tmp_path), "cand-run", "ref-run", row)
        metrics = {c.args[0]: c.args[1] for c in mock_mlflow.log_metric.call_args_list}
        assert metrics == {"dm_pvalue_trajectory": 0.2, "dm_lags_trajectory": 23}
        tags = {c.args[0] for c in mock_mlflow.set_tag.call_args_list}
        assert tags == {"dm_verdict_trajectory", "dm_reference_run_id_trajectory"}


# ---------------------------------------------------------------------------
# HAC lag rule
# ---------------------------------------------------------------------------


class TestNeweyWestLags:
    @pytest.mark.parametrize(
        ("n", "expected"), [(0, 0), (10, 2), (100, 4), (13_000, 11)]
    )
    def test_formula(self, n, expected):
        assert newey_west_lags(n) == expected

    def test_dm_test_reports_automatic_lags(self):
        rng = np.random.default_rng(0)
        loss = rng.normal(5.0, 1.0, size=1000)
        result = dm_test(loss + rng.normal(0, 1, 1000), loss, h=1)
        assert result.lags == newey_west_lags(1000)

    def test_explicit_lags_capped_at_t_minus_one(self):
        result = dm_test(np.array([1.0, 3.0, 2.0]), np.zeros(3), h=1, lags=10)
        assert result.lags == 2

    def test_negative_lags_rejected(self):
        with pytest.raises(ValueError, match=">= 0"):
            dm_test(np.ones(5), np.zeros(5), h=1, lags=-1)

    def test_autocorrelated_differential_rejects_less_with_hac(self):
        """Positive: HAC lags curb over-rejection on AR(1) noise with mean 0."""
        rng = np.random.default_rng(1)
        rejections_iid, rejections_hac = 0, 0
        for _ in range(200):
            e = rng.normal(size=400)
            d = np.empty(400)
            d[0] = e[0]
            for t in range(1, 400):
                d[t] = 0.8 * d[t - 1] + e[t]
            zeros = np.zeros(400)
            rejections_iid += dm_test(d, zeros, h=1, lags=0).p_value < 0.05
            rejections_hac += dm_test(d, zeros, h=1).p_value < 0.05
        assert rejections_hac < rejections_iid
        assert rejections_iid > 50  # far above the nominal 10 of 200

    def test_alternating_differential_keeps_positive_variance(self):
        """Positive: Bartlett weights keep the long-run variance >= 0."""
        d = np.tile([1.0, -1.0], 50) + 0.01
        result = dm_test(d, np.zeros_like(d), h=1, lags=10)
        assert 0.0 <= result.p_value <= 1.0
        assert np.isfinite(result.statistic)


# ---------------------------------------------------------------------------
# trajectory mode
# ---------------------------------------------------------------------------


def _long(n_origins=40, steps=3, seed=0, start="2024-01-01"):
    """Long-format predictions: n_origins hourly origins x steps."""
    rng = np.random.default_rng(seed)
    origins = pd.date_range(start, periods=n_origins, freq="h", tz="UTC")
    rows = []
    for origin in origins:
        for h in range(1, steps + 1):
            y = float(rng.normal(50, 5))
            rows.append(
                {
                    "origin_timestamp": origin,
                    "horizon_step": h,
                    "timestamp": origin + pd.Timedelta(hours=h - 1),
                    "y_true": y,
                    "y_pred": y + h,
                }
            )
    return pd.DataFrame(rows)


def _single(n=40):
    ts = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    return pd.DataFrame({"timestamp": ts, "y_true": 1.0, "y_pred": 1.5})


class TestTrajectoryLosses:
    def test_mean_over_steps_per_origin(self):
        df = _long(n_origins=2, steps=3)
        losses = trajectory_losses(df, "abs")
        assert len(losses) == 2
        assert losses.iloc[0] == pytest.approx(2.0)  # |errors| 1, 2, 3

    def test_incomplete_origin_raises(self):
        df = _long(n_origins=3, steps=3).iloc[:-1]
        with pytest.raises(ValueError, match="lack some"):
            trajectory_losses(df, "abs")


def _trajectory_loader(frames):
    """A load_trajectories stand-in serving ``frames[run_id]``."""

    def load(cfg, run_id, split):
        df = frames[run_id]
        if "horizon_step" not in df.columns:
            raise NoTrajectoryError(f"Run {run_id} has no multi-step trajectory")
        return df

    return load


class TestCompareRunsTrajectory:
    def _compare(self, tmp_path, frames, candidates):
        with mock.patch(
            "src.modeling.comparison.load_trajectories",
            side_effect=_trajectory_loader(frames),
        ):
            return compare_runs(
                _make_cfg(tmp_path),
                candidate_ids=candidates,
                reference_id="ref",
                split="test",
                loss="abs",
                mode="trajectory",
            )

    def test_pairs_origins_with_horizon_lags(self, tmp_path):
        ref = _long()
        noise = np.random.default_rng(9).normal(0, 0.3, len(ref))
        cand = ref.assign(y_pred=ref["y_pred"] + 0.5 + noise)
        frames = {"ref": ref, "cand": cand}
        (row,) = self._compare(tmp_path, frames, ["cand"])
        assert row.mode == "trajectory"
        assert row.n_pairs == 40
        assert row.lags == max(3 - 1, newey_west_lags(40))
        assert "worse" in row.verdict

    def test_day_ahead_lags_follow_days_not_hours(self, tmp_path):
        """Positive: 24 steps within one delivery day -> HLN h = 1, NW lags."""
        ref = _day_ahead(n_days=60)
        noise = np.random.default_rng(4).normal(0, 0.3, len(ref))
        cand = ref.assign(y_pred=ref["y_pred"] + 0.5 + noise)
        (row,) = self._compare(tmp_path, {"ref": ref, "cand": cand}, ["cand"])
        assert row.n_pairs == 60
        assert row.lags == newey_west_lags(60)

    def test_multi_day_trajectories_overlap(self, tmp_path):
        """Positive: 3-day trajectories from daily origins -> at least 2 lags."""
        ref = _day_ahead(n_days=10, days_ahead=3)
        noise = np.random.default_rng(5).normal(0, 0.3, len(ref))
        cand = ref.assign(y_pred=ref["y_pred"] + 0.5 + noise)
        (row,) = self._compare(tmp_path, {"ref": ref, "cand": cand}, ["cand"])
        assert row.lags == max(2, newey_west_lags(10))

    def test_single_step_candidate_not_applicable(self, tmp_path):
        frames = {"ref": _long(), "flat": _single()}
        (row,) = self._compare(tmp_path, frames, ["flat"])
        assert row.verdict == "not applicable (single_step run)"
        assert row.p_value is None

    def test_other_horizon_not_applicable(self, tmp_path):
        frames = {"ref": _long(steps=3), "h4": _long(steps=4)}
        (row,) = self._compare(tmp_path, frames, ["h4"])
        assert row.verdict == "not applicable (steps 1..4, reference 1..3)"

    def test_single_step_reference_raises(self, tmp_path):
        frames = {"ref": _single(), "cand": _long()}
        with pytest.raises(ValueError, match="multi-step reference"):
            self._compare(tmp_path, frames, ["cand"])

    def test_origin_mismatch_raises(self, tmp_path):
        frames = {"ref": _long(), "cand": _long(start="2024-02-01")}
        with pytest.raises(ValueError, match="origin mismatch"):
            self._compare(tmp_path, frames, ["cand"])


class TestCompareRunsOneStepRule:
    @mock.patch("src.modeling.comparison.load_predictions")
    def test_hln_h1_and_automatic_lags(self, mock_load, tmp_path):
        """Positive: one_step ignores temporal.horizon (HLN h=1, NW lags)."""
        cfg = _make_cfg(tmp_path)
        cfg.temporal.horizon = 168
        ts = pd.date_range("2024-01-01", periods=200, freq="h", tz="UTC")
        rng = np.random.default_rng(3)
        y = rng.normal(50, 5, 200)
        ref = pd.DataFrame({"timestamp": ts, "y_true": y, "y_pred": y + 1.0})
        cand = ref.assign(y_pred=y + rng.normal(0, 1, 200))
        mock_load.side_effect = [ref, cand]
        with mock.patch(
            "src.modeling.comparison.dm_test", wraps=dm_test
        ) as spy:
            (row,) = compare_runs(
                cfg, candidate_ids=["cand"], reference_id="ref",
                split="test", loss="abs",
            )
        assert spy.call_args.args[2] == 1
        assert spy.call_args.kwargs["lags"] is None
        assert row.lags == newey_west_lags(200)
        assert row.n_pairs == 200
        assert row.mode == "one_step"


class TestPairingOnSharedKeys:
    @staticmethod
    def _frame(ts, seed):
        rng = np.random.default_rng(seed)
        y = rng.normal(50, 5, len(ts))
        return pd.DataFrame(
            {"timestamp": ts, "y_true": y, "y_pred": y + rng.normal(0, 1, len(ts))}
        )

    @mock.patch("src.modeling.comparison.load_predictions")
    def test_shorter_multi_step_run_is_paired(self, mock_load, tmp_path):
        """Positive: a direct run lacking its last H-1 targets still compares."""
        ts = pd.date_range("2024-01-01", periods=400, freq="h", tz="UTC")
        ref = self._frame(ts, 1)
        cand = self._frame(ts[:-23], 2).assign(y_true=ref["y_true"][:-23])
        mock_load.side_effect = [ref, cand]
        (row,) = compare_runs(
            _make_cfg(tmp_path), candidate_ids=["cand"], reference_id="ref",
            split="test", loss="abs",
        )
        assert row.n_pairs == 377
        assert row.p_value is not None

    @mock.patch("src.modeling.comparison.load_predictions")
    def test_daily_against_hourly_rejected(self, mock_load, tmp_path):
        """Negative: 1-in-24 shared timestamps is a resolution mismatch."""
        hourly = pd.date_range("2024-01-01", periods=24 * 20, freq="h", tz="UTC")
        daily = pd.date_range("2024-01-01", periods=20, freq="D", tz="UTC")
        mock_load.side_effect = [self._frame(hourly, 1), self._frame(daily, 2)]
        with pytest.raises(ValueError, match="Timestamp mismatch.*20 shared"):
            compare_runs(
                _make_cfg(tmp_path), candidate_ids=["cand"], reference_id="ref",
                split="test", loss="abs",
            )


# ---------------------------------------------------------------------------
# compare_frames (in-memory predictions)
# ---------------------------------------------------------------------------


def _long_frame(error: float, n_origins: int = 20, steps: int = 24, seed: int = 0):
    """Long-format predictions with absolute errors around ``error``."""
    rng = np.random.default_rng(seed)
    origins = pd.date_range("2026-01-01 11:00", periods=n_origins, freq="D", tz="UTC")
    rows = [
        {
            "origin_timestamp": origin,
            "horizon_step": step,
            "lead": 0 if step <= 24 else 1,
            "timestamp": origin + pd.Timedelta(hours=12 + step),
            "y_true": 50.0,
            "y_pred": 50.0 + error + rng.normal(0.0, 1.0),
        }
        for origin in origins
        for step in range(1, steps + 1)
    ]
    return pd.DataFrame(rows)


class TestCompareFrames:
    """DM comparison of two in-memory prediction frames."""

    def test_trajectory(self):
        """Positive: one loss per origin; a worse candidate has a positive stat."""
        result = compare_frames(
            _long_frame(3.0, seed=1), _long_frame(1.0, seed=2),
            loss="abs", mode="trajectory",
        )
        assert result.mode == "trajectory"
        assert result.n_pairs == 20
        assert result.result.statistic > 0
        assert result.result.p_value < 0.05

    def test_one_step_uses_lead_zero(self):
        """Positive: one_step pairs the lead-0 hours only."""
        result = compare_frames(
            _long_frame(1.0, steps=48, seed=1), _long_frame(1.0, steps=48, seed=2),
            loss="abs", mode="one_step",
        )
        assert result.n_pairs == 20 * 24

    def test_single_step_frame_in_trajectory_mode_raises(self):
        """Negative: no trajectory columns -> NoTrajectoryError."""
        single = _long_frame(1.0).drop(columns=["origin_timestamp", "horizon_step"])
        with pytest.raises(NoTrajectoryError):
            compare_frames(single, _long_frame(1.0), loss="abs", mode="trajectory")

    def test_different_horizons_raise(self):
        """Negative: steps 1..24 vs 1..48 -> NoTrajectoryError."""
        with pytest.raises(NoTrajectoryError, match="steps"):
            compare_frames(
                _long_frame(1.0), _long_frame(1.0, steps=48),
                loss="abs", mode="trajectory",
            )

    def test_disjoint_windows_raise(self):
        """Negative: frames on different windows cannot be paired."""
        other = _long_frame(1.0)
        other["origin_timestamp"] += pd.Timedelta(days=100)
        with pytest.raises(ValueError, match="mismatch"):
            compare_frames(_long_frame(1.0), other, loss="abs", mode="trajectory")
