"""Unit tests for evaluation/report.py — the cross-run comparison table.

The plain table builder is a pure reader of the MLflow store (``--dm`` records
its result on candidate runs); all MLflow is mocked so no tracking server is
needed in unit tests. These pin the filter string, the run selection, the
table shape, and the ``--dm`` comparison.
"""

from unittest import mock

import pytest

from src.config.models import PipelineConfig
from src.evaluation.report import (
    REPORT_PARAM_COLUMNS,
    _build_filter_string,
    _format_row,
    build_parser,
    build_report,
    log_dm_result,
)
from src.modeling import comparison


@pytest.fixture
def sample_config():
    """Minimal config with the two metric columns the table shows."""
    return PipelineConfig.model_validate(
        {
            "data": {
                "target_col": "price_eur_mwh",
                "train_end": "2023-12-31",
                "val_end": "2024-01-01",
            },
            "model": {"type": "sklearn.dummy.DummyRegressor"},
            "evaluation": {"metrics": ["rmse", "mae"]},
        }
    )


def _fake_run(run_id, name, params=None, metrics=None):
    """Build a MagicMock shaped like an MLflow run (data.tags/params/metrics)."""
    run = mock.MagicMock()
    run.info.run_id = run_id
    run.data.tags = {"mlflow.runName": name}
    run.data.params = params or {}
    run.data.metrics = metrics or {}
    return run


class TestBuildFilterString:
    """The series/exp_id → MLflow filter-string mapping."""

    def test_none(self):
        """Positive: no selectors → no filter (whole experiment)."""
        assert _build_filter_string(series=None, exp_id=None) is None

    def test_series_only(self):
        """Positive: series maps to the series run tag."""
        assert (
            _build_filter_string(series="B", exp_id=None)
            == "tags.`series` = 'B'"
        )

    def test_exp_id_only(self):
        """Positive: exp_id maps to the exp_id run tag."""
        assert (
            _build_filter_string(series=None, exp_id="EXP-010")
            == "tags.`exp_id` = 'EXP-010'"
        )

    def test_both_combined_with_and(self):
        """Positive: both selectors combine with 'and'."""
        result = _build_filter_string(series="B", exp_id="EXP-010")
        assert "`series`" in result and "`exp_id`" in result
        assert " and " in result


class TestFormatRow:
    """One run → a row of display strings, blank when a value is absent."""

    def test_params_and_metrics(self):
        """Positive: params and metrics land in the row; metrics are 4dp."""
        run = _fake_run(
            "r1",
            "xgboost-single_step",
            params={
                "temporal.strategy": "single_step",
                "features.target.derivative.order": "1,2",
            },
            metrics={"rmse": 1.23456},
        )
        row = _format_row(run, ["rmse", "mae"])
        assert row["run_name"] == "xgboost-single_step"
        assert row["temporal.strategy"] == "single_step"
        assert row["features.target.derivative.order"] == "1,2"
        assert row["rmse"] == "1.2346"
        assert row["mae"] == ""  # missing metric → blank, not 0

    def test_multi_step_mean_shown_under_metric(self):
        """Positive: a direct/shared run's ``mae_h_mean`` fills the mae column."""
        run = _fake_run(
            "r3", "xgboost-direct-h24", metrics={"mae_h_mean": 2.5, "mae_h1": 1.0}
        )
        assert _format_row(run, ["mae"])["mae"] == "2.5000"

    def test_plain_metric_wins_over_mean(self):
        """Negative: a single-step metric is never replaced by a mean."""
        run = _fake_run("r4", "x", metrics={"mae": 1.0, "mae_h_mean": 9.0})
        assert _format_row(run, ["mae"])["mae"] == "1.0000"

    def test_missing_params_blank(self):
        """Positive: a param the run did not log shows as blank."""
        run = _fake_run("r2", "baseline", params={}, metrics={})
        row = _format_row(run, ["rmse"])
        for col in REPORT_PARAM_COLUMNS:
            assert row[col] == ""


class TestBuildReport:
    """build_report: selection wiring, table shape, and the --dm reservation."""

    @mock.patch("src.evaluation.report.connect")
    def test_run_id_selects_single_run(self, mock_connect, sample_config):
        """Positive: an explicit run_id fetches exactly that run."""
        client = mock_connect.return_value
        client.get_experiment_by_name.return_value = mock.MagicMock(
            experiment_id="exp-1"
        )
        client.get_run.return_value = _fake_run(
            "r-target", "arm-c", {"temporal.strategy": "direct"}, {"rmse": 2.0}
        )

        table = build_report(sample_config, run_id="r-target")

        client.get_run.assert_called_once_with("r-target")
        # search_runs is NOT used when a run_id is given.
        client.search_runs.assert_not_called()
        assert "arm-c" in table
        assert "direct" in table

    @mock.patch("src.evaluation.report.connect")
    def test_series_filter_builds_filter_string(self, mock_connect, sample_config):
        """Positive: series/exp_id reach search_runs as a filter string."""
        client = mock_connect.return_value
        client.get_experiment_by_name.return_value = mock.MagicMock(
            experiment_id="exp-1"
        )
        client.search_runs.return_value = [_fake_run("r1", "arm-a", {}, {"rmse": 1.0})]

        build_report(sample_config, series="B", exp_id="EXP-010")

        _, kwargs = client.search_runs.call_args
        assert "`series`" in kwargs["filter_string"]
        assert "`exp_id`" in kwargs["filter_string"]

    @mock.patch("src.evaluation.report.connect")
    def test_table_has_header_and_metric_columns(self, mock_connect, sample_config):
        """Positive: the table has a markdown header incl. the metric columns."""
        client = mock_connect.return_value
        client.get_experiment_by_name.return_value = mock.MagicMock(
            experiment_id="exp-1"
        )
        client.search_runs.return_value = [
            _fake_run("r1", "arm-a", {}, {"rmse": 1.0, "mae": 0.5})
        ]

        table = build_report(sample_config)

        header = table.splitlines()[0]
        assert "run_name" in header
        assert "rmse" in header and "mae" in header
        # The experiment params are columns too.
        assert "temporal.strategy" in header

    @mock.patch("src.evaluation.report.connect")
    def test_diagnostics_table(self, mock_connect, sample_config):
        """Positive: --diagnostics shows the diag columns; missing ones as "—"."""
        client = mock_connect.return_value
        client.get_experiment_by_name.return_value = mock.MagicMock(
            experiment_id="exp-1"
        )
        run = _fake_run(
            "r1", "arm-a", {}, {"mae_h_mean": 25.5, "diag_test_bias": -0.12}
        )
        run.data.tags["exp_id"] = "EXP-025"
        baseline = _fake_run("b1", "baseline-persistence", {}, {"mae": 17.7})
        baseline.data.tags["is_baseline"] = "true"
        client.search_runs.return_value = [run, baseline]

        table = build_report(sample_config, diagnostics=True)

        header, _, row = table.splitlines()[:3]
        assert "diag_test_p90_ae" in header and "temporal.strategy" not in header
        assert "EXP-025" in row and "25.5000" in row and "-0.120" in row
        assert "—" in row  # diag metrics this run does not have
        assert "baseline-persistence" not in table  # baselines left out

    @mock.patch("src.evaluation.report.connect")
    def test_kind_tagged_runs_left_out(self, mock_connect, sample_config):
        """Negative: promotion and monitoring runs are not training rows."""
        client = mock_connect.return_value
        client.get_experiment_by_name.return_value = mock.MagicMock(
            experiment_id="exp-1"
        )
        promotion = _fake_run("p1", "promote-xgboost", {}, {"mae": 1.0})
        promotion.data.tags["kind"] = "promotion"
        monitoring = _fake_run("m1", "monitor-xgboost", {}, {"drift_share": 0.1})
        monitoring.data.tags["kind"] = "monitoring"
        client.search_runs.return_value = [
            _fake_run("r1", "arm-a", {}, {"mae": 0.5}),
            promotion,
            monitoring,
        ]

        table = build_report(sample_config)

        assert "arm-a" in table
        assert "promote-xgboost" not in table
        assert "monitor-xgboost" not in table

    @mock.patch("src.evaluation.report.connect")
    def test_experiment_missing_returns_note(self, mock_connect, sample_config):
        """Negative: a missing experiment returns a note, does not raise."""
        client = mock_connect.return_value
        client.get_experiment_by_name.return_value = None

        table = build_report(sample_config)

        assert "not found" in table

    def test_dm_no_longer_raises_renders_table(self, sample_config, caplog):
        """Positive: --dm delegates to build_dm_report."""
        with mock.patch("src.evaluation.report.connect") as mock_connect:
            client = mock_connect.return_value
            client.get_experiment_by_name.return_value = mock.MagicMock(
                experiment_id="exp-1"
            )
            client.search_runs.return_value = [
                _fake_run("r-cand", "candidate-a", {}, {}),
            ]

            with mock.patch.object(comparison, "load_predictions") as mock_load:
                mock_load.return_value = mock.MagicMock()
                with mock.patch.object(comparison, "compare_runs") as mock_cmp:
                    mock_cmp.return_value = [
                        comparison.DMRow(
                            candidate_id="r-cand",
                            reference_id="r-ref",
                            split="test",
                            loss="abs",
                            statistic=1.5,
                            p_value=0.03,
                            verdict="candidate better",
                        )
                    ]
                    with mock.patch("src.evaluation.report.log_dm_result"):
                        table = build_report(
                            sample_config,
                            dm=True,
                            reference="r-ref",
                        )

        mock_cmp.assert_called_once()
        assert "candidate" in table
        assert "r-cand" in table
        assert "r-ref" in table
        assert "0.0300" in table
        assert "candidate better" in table
        assert "_F8:" in table

    def test_dm_no_reference_raises(self, sample_config):
        """Negative: no --reference and no config value → actionable error."""
        sample_config.evaluation.dm_reference_run_id = None
        with pytest.raises(ValueError, match="dm_reference_run_id"):
            build_report(sample_config, dm=True)

    def test_dm_config_reference_used(self, sample_config):
        """Positive: config dm_reference_run_id is used when --reference is absent."""
        sample_config.evaluation.dm_reference_run_id = "r-cfg-ref"
        with mock.patch("src.evaluation.report.connect") as mock_connect:
            client = mock_connect.return_value
            client.get_experiment_by_name.return_value = mock.MagicMock(
                experiment_id="exp-1"
            )
            client.search_runs.return_value = [
                _fake_run("r-cand", "candidate-a", {}, {}),
            ]

            with mock.patch.object(comparison, "load_predictions"):
                with mock.patch.object(comparison, "compare_runs") as mock_cmp:
                    mock_cmp.return_value = []
                    with mock.patch("src.evaluation.report.log_dm_result"):
                        build_report(
                            sample_config,
                            dm=True,
                        )
        assert mock_cmp.call_args[0][2] == "r-cfg-ref"

    def test_dm_reference_missing_predictions_raises(self, sample_config):
        """Negative: reference without predictions → whole command raises."""
        sample_config.evaluation.dm_reference_run_id = "r-ref-no-pred"
        with mock.patch("src.evaluation.report.connect") as mock_connect:
            client = mock_connect.return_value
            client.get_experiment_by_name.return_value = mock.MagicMock(
                experiment_id="exp-1"
            )
            client.search_runs.return_value = [
                _fake_run("r-cand", "candidate-a", {}, {}),
            ]

            with mock.patch.object(
                comparison, "load_predictions", side_effect=ValueError("no artifact")
            ):
                with pytest.raises(ValueError, match="predictions_test.parquet"):
                    build_report(sample_config, dm=True)

    def test_dm_candidate_missing_predictions_artifact_missing_row(self, sample_config):
        """Candidate without predictions → row 'artifact missing', exit 0."""
        sample_config.evaluation.dm_reference_run_id = "r-ref"
        with mock.patch("src.evaluation.report.connect") as mock_connect:
            client = mock_connect.return_value
            client.get_experiment_by_name.return_value = mock.MagicMock(
                experiment_id="exp-1"
            )
            client.search_runs.return_value = [
                _fake_run("r-cand-no-pred", "cand-no-pred", {}, {}),
            ]

            def _load_side_effect(cfg, run_id, split):
                if run_id == "r-ref":
                    return mock.MagicMock()
                raise ValueError("no artifact")

            with mock.patch.object(
                comparison, "load_predictions", side_effect=_load_side_effect
            ):
                with mock.patch.object(comparison, "compare_runs") as mock_cmp:
                    mock_cmp.return_value = [
                        comparison.DMRow(
                            candidate_id="r-cand-no-pred",
                            reference_id="r-ref",
                            split="test",
                            loss="abs",
                            statistic=None,
                            p_value=None,
                            verdict="artifact missing",
                        )
                    ]
                    with mock.patch("src.evaluation.report.log_dm_result"):
                        table = build_report(sample_config, dm=True)

        mock_cmp.assert_called_once()
        assert "artifact missing" in table

    def test_dm_candidate_equals_reference_refused(self, sample_config):
        """Negative: candidate == reference is refused."""
        sample_config.evaluation.dm_reference_run_id = "r-same"
        with pytest.raises(ValueError, match="same as the reference"):
            build_report(sample_config, dm=True, run_id="r-same")

    def test_dm_test_false_note_plus_regular_table(self, sample_config, caplog):
        """Negative: dm_test: false → WARNING + regular table + note."""
        sample_config.evaluation.dm_test = False
        with mock.patch("src.evaluation.report.connect") as mock_connect:
            client = mock_connect.return_value
            client.get_experiment_by_name.return_value = mock.MagicMock(
                experiment_id="exp-1"
            )
            client.search_runs.return_value = [
                _fake_run("r1", "arm-a", {}, {"rmse": 1.0}),
            ]

            with caplog.at_level("WARNING"):
                table = build_report(sample_config, dm=True)

        assert "DM disabled by evaluation.dm_test" in table
        assert "arm-a" in table
        assert "DM requested but evaluation.dm_test is false" in caplog.text



class TestDmMode:
    """``--dm-mode`` / ``evaluation.dm_mode`` select the DM comparison mode."""

    def _run(self, sample_config, **kwargs):
        sample_config.evaluation.dm_reference_run_id = "r-ref"
        with mock.patch("src.evaluation.report.connect") as mock_connect:
            client = mock_connect.return_value
            client.get_experiment_by_name.return_value = mock.MagicMock(
                experiment_id="exp-1"
            )
            client.search_runs.return_value = [_fake_run("r-cand", "cand", {}, {})]
            with (
                mock.patch.object(comparison, "load_predictions") as one_step,
                mock.patch.object(comparison, "load_trajectories") as trajectory,
                mock.patch.object(comparison, "compare_runs") as cmp,
                mock.patch("src.evaluation.report.log_dm_result"),
            ):
                cmp.return_value = [
                    comparison.DMRow(
                        candidate_id="r-cand",
                        reference_id="r-ref",
                        split="test",
                        loss="abs",
                        statistic=1.0,
                        p_value=0.2,
                        verdict="no significant difference",
                        mode=kwargs.get("dm_mode") or "one_step",
                        lags=23,
                        n_pairs=480,
                    )
                ]
                table = build_report(sample_config, dm=True, **kwargs)
        return table, cmp, one_step, trajectory

    def test_default_mode_is_one_step(self, sample_config):
        table, cmp, one_step, trajectory = self._run(sample_config)
        assert cmp.call_args.kwargs["mode"] == "one_step"
        one_step.assert_called_once()
        trajectory.assert_not_called()
        assert "Mode one_step" in table

    def test_argument_overrides_config(self, sample_config):
        sample_config.evaluation.dm_mode = "one_step"
        table, cmp, _, trajectory = self._run(sample_config, dm_mode="trajectory")
        assert cmp.call_args.kwargs["mode"] == "trajectory"
        trajectory.assert_called_once()
        assert "Mode trajectory" in table
        assert "| 480 |" in table and "| 23 |" in table

    def test_single_step_reference_in_trajectory_mode_raises(self, sample_config):
        sample_config.evaluation.dm_reference_run_id = "r-ref"
        with mock.patch("src.evaluation.report.connect") as mock_connect:
            client = mock_connect.return_value
            client.get_experiment_by_name.return_value = mock.MagicMock(
                experiment_id="exp-1"
            )
            client.search_runs.return_value = [_fake_run("r-cand", "cand", {}, {})]
            with mock.patch.object(
                comparison,
                "load_trajectories",
                side_effect=comparison.NoTrajectoryError("single_step"),
            ):
                with pytest.raises(ValueError, match="single_step run"):
                    build_report(sample_config, dm=True, dm_mode="trajectory")

    def test_parser_accepts_dm_mode(self):
        args = build_parser().parse_args(["--dm", "--dm-mode", "trajectory"])
        assert args.dm_mode == "trajectory"


# ---------------------------------------------------------------------------
# log_dm_result
# ---------------------------------------------------------------------------


def _dm_cfg() -> PipelineConfig:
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


class TestLogDmResult:
    @mock.patch("src.tracking.runs.mlflow")
    @mock.patch("src.tracking.runs.connect")
    def test_logs_pvalue_and_params(self, mock_connect, mock_mlflow, tmp_path):
        cfg = _dm_cfg()
        row = comparison.DMRow(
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

        mock_connect.assert_called_once_with(cfg.mlflow)
        mock_mlflow.log_metric.assert_called_once_with("dm_pvalue_one_step", 0.03)
        calls = {
            call.args[0]: call.args[1] for call in mock_mlflow.set_tag.call_args_list
        }
        assert calls["dm_verdict_one_step"] == row.verdict
        assert calls["dm_reference_run_id_one_step"] == "ref-run"

    @mock.patch("src.tracking.runs.mlflow")
    @mock.patch("src.tracking.runs.connect")
    def test_skips_pvalue_when_none(self, mock_connect, mock_mlflow, tmp_path):
        cfg = _dm_cfg()
        row = comparison.DMRow(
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


    @mock.patch("src.tracking.runs.mlflow")
    @mock.patch("src.tracking.runs.connect")
    def test_keys_carry_the_mode(self, mock_connect, mock_mlflow, tmp_path):
        """Positive: a trajectory result never overwrites the one_step one."""
        row = comparison.DMRow(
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
        log_dm_result(_dm_cfg(), "cand-run", "ref-run", row)
        metrics = {c.args[0]: c.args[1] for c in mock_mlflow.log_metric.call_args_list}
        assert metrics == {"dm_pvalue_trajectory": 0.2, "dm_lags_trajectory": 23}
        tags = {c.args[0] for c in mock_mlflow.set_tag.call_args_list}
        assert tags == {"dm_verdict_trajectory", "dm_reference_run_id_trajectory"}
