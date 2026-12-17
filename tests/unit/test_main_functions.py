"""Unit tests for the main() CLI entry points of each pipeline module.

These exercise the orchestration functions by mocking load_config and
external services, so no real config or MLflow server is needed (training
logs to an in-memory ``FakeTracker``).
"""

import json
from unittest import mock

import numpy as np
import pandas as pd
import pytest

import src.evaluation.main as evaluate_mod
import src.features.main as featurise_mod
import src.ingestion.main as ingest_mod
import src.workflows.train as train_workflow
from src.config.models import PipelineConfig
from src.tracking import runs
from tests.fakes.tracker import FakeTracker


class TestIngestMain:
    @mock.patch("src.ingestion.main.load_config")
    def test_main_runs_pipeline(self, mock_load_config, tmp_path, sample_df):
        """Positive: ingest.main() processes, validates, and saves data."""
        raw_dir = tmp_path / "raw"
        mock_load_config.return_value = PipelineConfig.model_validate(
            {
                "data": {
                    "raw_path": str(raw_dir) + "/",
                    "target_col": "price_eur_mwh",
                    "train_end": "2023-12-31",
                    "val_end": "2024-01-01",
                },
                "model": {"type": "sklearn.dummy.DummyRegressor"},
            }
        )

        with mock.patch(
            "src.ingestion.entsoe.download_entsoe_data", return_value=sample_df
        ):
            ingest_mod.main()

        out = raw_dir / "entsoe_prices.csv"
        assert out.exists()
        loaded = pd.read_csv(out, parse_dates=["timestamp"])
        assert len(loaded) == len(sample_df)
        # Manifest is also written
        assert (raw_dir / "manifest.json").exists()


class TestFeaturiseMain:
    @mock.patch("src.features.main.load_config")
    def test_main_runs_pipeline(self, mock_load_config, tmp_path, sample_df):
        """Positive: featurise.main() featurises and materialises the superset.

        The featurise outputs are the superset parquet + its schema sidecar
        + manifest, plus the reference dataset. No single
        ``features.parquet`` is written.
        """
        raw_dir = tmp_path / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        sample_df.to_csv(raw_dir / "entsoe_prices.csv", index=False)

        superset_dir = tmp_path / "processed" / "superset"
        reference = tmp_path / "reference" / "reference.parquet"

        mock_load_config.return_value = PipelineConfig.model_validate(
            {
                "data": {
                    "raw_path": str(raw_dir) + "/",
                    "superset_dir": str(superset_dir) + "/",
                    "reference_path": str(reference),
                    "target_col": "price_eur_mwh",
                    "train_end": "2023-12-31",
                    "val_end": "2024-01-01",
                },
                "features": {
                    "calendar": {
                        "basic": {"enabled": True},
                        "holiday_adjacent": {"enabled": True},
                    },
                    "target": {
                        "recent": {"enabled": True, "hours": [0, 1, 23]},
                        "rolling": {"enabled": True, "windows": [24]},
                        "derivative": {
                            "enabled": False,
                            "order": [1, 2],
                            "smooth_windows": [3],
                        },
                    },
                },
                "model": {"type": "sklearn.dummy.DummyRegressor"},
            }
        )

        featurise_mod.main()

        parquet = superset_dir / "features_hourly.parquet"
        assert parquet.exists()
        assert (superset_dir / "features_hourly_schema.json").exists()
        assert (superset_dir / "features_hourly_manifest.json").exists()
        assert reference.exists()
        # Scheme B: the legacy single-file artifact must be gone.
        assert not (tmp_path / "processed" / "features.parquet").exists()

        features = pd.read_parquet(parquet)
        assert "hour" in features.columns
        assert "price_eur_mwh_recent_0h" in features.columns


class TestTrainMain:
    @pytest.fixture(autouse=True)
    def tracker(self, monkeypatch) -> FakeTracker:
        """The tracker ``train.main()`` logs to (instead of the MLflow server)."""
        fake = FakeTracker()
        monkeypatch.setattr(train_workflow, "MlflowTracker", lambda mlflow_cfg: fake)
        return fake

    @staticmethod
    def _materialise_superset(tmp_path, cfg):
        """Build the superset + reference that ``train.main()`` reads.

        96 hours of history (local delivery days 2023-12-29 .. 2024-01-01):
        the 24h lag warm-up NaNs eat the first day, so the per-selection
        dropna leaves a 24-row train/val/test split each.
        Mutates ``cfg.data`` in place (superset_dir + reference_path under
        ``tmp_path``) and returns ``(paths, reference)``. Also pins
        ``evaluation.naive_period`` to 1 day: 96 hours hold no weekly-season
        history for the seasonal-naive baseline.
        """
        cfg.evaluation.naive_period = 1
        from src.common.superset import (
            build_manifest,
            superset_paths,
            write_manifest,
        )
        from src.features.main import (
            build_features,
            save_reference_data,
            train_val_test_split,
        )

        raw = pd.DataFrame(
            {
                "timestamp": pd.date_range(
                    "2023-12-28 23:00:00", periods=96, freq="h", tz="UTC"
                ),
                "price_eur_mwh": np.linspace(40, 60, 96),
            }
        )

        superset_dir = tmp_path / "processed" / "superset"
        reference = tmp_path / "reference" / "reference.parquet"
        superset_dir.mkdir(parents=True, exist_ok=True)

        cfg.data.superset_dir = str(superset_dir) + "/"
        cfg.data.reference_path = str(reference)

        # Featurise materialises the superset (parquet + schema + manifest)
        # plus the reference dataset.
        frame, schema = build_features(
            raw, cfg.features, cfg.data.target_col, weather=None, drop_na=False,
            tz="Europe/Warsaw",
        )
        paths = superset_paths(cfg)
        frame.to_parquet(paths.parquet, index=False)
        schema.save(paths.schema)
        write_manifest(paths, build_manifest(paths, cfg, raw_csv_path=None))
        save_reference_data(
            train_val_test_split(frame.dropna(), cfg.data)[0], str(reference)
        )
        return paths, reference

    @mock.patch("src.workflows.train.load_config")
    def test_main_trains_and_logs(
        self, mock_load_config, tmp_path, sample_config, tracker
    ):
        """Positive: train.main() loads features, trains, and logs to MLflow."""
        cfg = sample_config
        paths, reference = self._materialise_superset(tmp_path, cfg)
        # Pin the val-split analysis OFF — this test pins the
        # train-and-log flow only; the flag defaults to true in config.
        cfg.evaluation.run_analysis_after_train = False

        mock_load_config.return_value = cfg

        run_id = train_workflow.main()

        assert paths.parquet.exists()
        assert paths.schema.exists()
        assert paths.manifest.exists()
        assert reference.exists()
        assert not (tmp_path / "processed" / "features.parquet").exists()

        features = pd.read_parquet(paths.parquet)
        assert "hour" in features.columns
        assert "price_eur_mwh_recent_0h" in features.columns

        # Three runs — primary model + persistence + seasonal naive.
        assert len(tracker.runs) == 3
        # Every run logs the primary metric (only primary_metric is
        # guaranteed in the list).
        for run in tracker.runs.values():
            assert cfg.evaluation.primary_metric in run.metrics
        # Run name is derived from model_type + strategy.
        assert [run.run_name for run in tracker.runs.values()] == [
            f"{cfg.model.model_type}-single_step",
            "baseline-persistence",
            "baseline-seasonal-naive",
        ]
        # The primary run is returned and its version becomes the challenger;
        # the baselines are registered without aliases.
        primary = tracker.runs[run_id]
        assert primary.run_name == f"{cfg.model.model_type}-single_step"
        model_type = str(cfg.model.model_type)
        challenger = tracker.version_by_alias(model_type, cfg.mlflow.challenger_alias)
        assert challenger is not None and challenger.run_id == run_id
        assert set(tracker.versions) == {
            model_type,
            "baseline_persistence",
            "baseline_seasonal_naive",
        }
        assert set(tracker.aliases) <= {
            (model_type, cfg.mlflow.challenger_alias),
            (model_type, cfg.mlflow.champion_alias),
        }

    @mock.patch("src.workflows.train.run_analysis")
    @mock.patch("src.training.main.log_training_run")
    @mock.patch("src.training.main.score_baseline")
    @mock.patch("src.training.main.compute_metrics")
    @mock.patch("src.training.main.get_split_masks")
    @mock.patch("src.training.main.load_model")
    @mock.patch("src.training.main.load_superset_features")
    @mock.patch("src.training.main.resolve_naive_period")
    @mock.patch("src.workflows.train.load_config")
    def test_main_threads_naive_period_to_metrics_and_baselines(
        self,
        mock_load_config,
        mock_resolve_naive_period,
        mock_load_superset_features,
        mock_load_model,
        mock_get_split_masks,
        mock_compute_metrics,
        mock_score_baseline,
        mock_log,
        mock_run_analysis,
        tmp_path,
        sample_config,
    ):
        """Positive: the resolved naive_period reaches metrics and baselines.

        resolve_naive_period is invoked with temporal resolution +
        evaluation.naive_period; the resolved season (in days) becomes the
        seasonal baseline's season, and its row lag (24 rows per day at
        hourly) reaches compute_metrics and both baselines' metrics.
        """
        cfg = sample_config
        cfg.evaluation.run_analysis_after_train = False
        cfg.evaluation.naive_period = 28  # non-default, to prove config flows in

        mock_load_config.return_value = cfg
        mock_resolve_naive_period.return_value = 999  # sentinel lag

        n_val = 12
        X_splits = [np.zeros((8, 2)), np.zeros((n_val, 2)), np.zeros((8, 2))]
        y_splits = [np.zeros(8), np.zeros(n_val), np.zeros(8)]
        mock_load_superset_features.return_value = (
            X_splits,
            y_splits,
            ["f1", "f2"],
            object(),
            pd.DataFrame(
                {
                    "timestamp": pd.date_range(
                        "2023-12-30", periods=28, freq="h", tz="UTC"
                    ),
                    "delivery_date": pd.Timestamp("2023-12-30")
                    + pd.to_timedelta(np.arange(28) // 24, unit="D"),
                    "slot": np.arange(28) % 24,
                    cfg.data.target_col: np.arange(28, dtype=float),
                }
            ),
        )

        mock_get_split_masks.return_value = (
            np.array([True] * 8 + [False] * 12 + [False] * 8),
            np.array([False] * 8 + [True] * 12 + [False] * 8),
            np.array([False] * 8 + [False] * 12 + [True] * 8),
        )

        canned_model = mock.Mock()
        canned_model.predict.return_value = np.zeros(n_val)
        # No early stopping: a Mock is not an xgboost/lightgbm/catboost model,
        # and fitting.fit_model refuses early stopping for unknown
        # families.
        mock_fit_options = mock.Mock()
        mock_fit_options.early_stopping_rounds = None
        mock_fit_options.eval_metric = None
        mock_load_model.return_value = (canned_model, mock_fit_options)

        mock_compute_metrics.return_value = {"rmse": 1.0, "mae": 0.5}
        mock_score_baseline.return_value = (
            np.zeros((n_val, 1)),
            {"rmse": 1.0, "mae": 0.5},
        )
        mock_log.return_value = "run-123"

        train_workflow.main()

        # Config (temporal.resolution + evaluation.naive_period) reaches the resolver.
        mock_resolve_naive_period.assert_called_once_with(
            cfg.temporal.resolution, cfg.evaluation.naive_period
        )

        # XGBoost validation metrics: resolved lag + config metrics.
        _, compute_kwargs = mock_compute_metrics.call_args
        assert mock_compute_metrics.call_args[0][2] == cfg.evaluation.metrics
        assert compute_kwargs["naive_period"] == 999 * 24
        assert "y_train" in compute_kwargs  # mase needs it

        # Both baselines: metrics_list + naive_period threaded in; the
        # seasonal season is the resolved lag.
        assert mock_score_baseline.call_count == 2
        models = [c.args[0] for c in mock_score_baseline.call_args_list]
        assert models[1].season_length == 999
        for call in mock_score_baseline.call_args_list:
            assert call.kwargs["metrics_list"] == cfg.evaluation.metrics
            assert call.kwargs["naive_period"] == 999 * 24
            assert len(call.args[1]) == n_val  # the val target periods

        # Baseline runs log their val predictions (DM reference candidates).
        records = [c.args[2] for c in mock_log.call_args_list]
        baseline_logs = [record for record in records if record.is_baseline]
        assert len(baseline_logs) == 2
        for record in baseline_logs:
            preds = record.predictions
            assert list(preds.columns) == [
                "timestamp",
                "delivery_date",
                "slot",
                "y_true",
                "y_pred",
            ]
            assert len(preds) == n_val

    @mock.patch("src.workflows.train.log_evaluation_results")
    @mock.patch("src.workflows.train.run_analysis")
    @mock.patch("src.workflows.train.load_config")
    def test_main_runs_val_analysis_when_flag_true(
        self,
        mock_load_config,
        mock_run_analysis,
        mock_log_eval_results,
        tmp_path,
        sample_config,
        tracker,
    ):
        """Positive: flag true → val split analysed, artifacts on the primary run."""
        from src.evaluation.analysis import AnalysisResult

        cfg = sample_config
        self._materialise_superset(tmp_path, cfg)
        cfg.evaluation.run_analysis_after_train = True
        cfg.evaluation.generate_plots = False  # hermetic (mocked anyway)
        mock_load_config.return_value = cfg
        canned = AnalysisResult(
            metrics={"rmse": 1.0},
            artifact_paths=("val_residual_breakdown.csv",),
            predictions=pd.DataFrame(),
        )
        mock_run_analysis.return_value = canned

        run_id = train_workflow.main()

        mock_run_analysis.assert_called_once()
        args, kwargs = mock_run_analysis.call_args
        # The fitted primary model, the val split of the SAME clean frame
        # train just fitted on, and the model's own feature columns.
        primary = tracker.runs[run_id]
        assert args[1] is primary.model
        assert isinstance(args[2], pd.DataFrame) and len(args[2]) == 24
        assert args[3] == "val"  # split prefix drives the artifact names
        logged = json.loads(primary.artifacts["config/features_schema.json"])
        assert set(args[4]) == set(logged["columns"])
        # The row lag of the season (1 day pinned by the fixture helper).
        assert kwargs == {"naive_period": 24}
        # Artifacts-only attach (empty metrics) to the PRIMARY run id, then
        # the val diagnostics (diag_val_*) onto the same run.
        analysis_call, diagnostics_call = mock_log_eval_results.call_args_list
        assert analysis_call == mock.call(
            cfg, {}, list(canned.artifact_paths), run_id=run_id
        )
        assert diagnostics_call.kwargs == {"run_id": run_id}
        assert "diag_val_skill_persistence" in diagnostics_call.args[1]

    @mock.patch("src.workflows.train.run_analysis")
    @mock.patch("src.workflows.train.load_config")
    def test_main_skips_val_analysis_when_flag_false(
        self,
        mock_load_config,
        mock_run_analysis,
        tmp_path,
        sample_config,
    ):
        """Negative: flag false → training completes with no analysis call."""
        cfg = sample_config
        self._materialise_superset(tmp_path, cfg)
        cfg.evaluation.run_analysis_after_train = False
        mock_load_config.return_value = cfg

        train_workflow.main()

        mock_run_analysis.assert_not_called()

    @mock.patch(
        "src.workflows.train.log_evaluation_results",
        side_effect=Exception("mlflow down"),
    )
    @mock.patch("src.workflows.train.run_analysis")
    @mock.patch("src.workflows.train.load_config")
    def test_main_survives_artifact_attach_failure(
        self,
        mock_load_config,
        mock_run_analysis,
        mock_log_eval_results,
        tmp_path,
        sample_config,
    ):
        """Negative: a failing artifact attach is a WARNING, never a failed run."""
        from src.evaluation.analysis import AnalysisResult

        cfg = sample_config
        self._materialise_superset(tmp_path, cfg)
        cfg.evaluation.run_analysis_after_train = True
        cfg.evaluation.generate_plots = False
        mock_load_config.return_value = cfg
        mock_run_analysis.return_value = AnalysisResult(
            metrics={"rmse": 1.0},
            artifact_paths=("val_residual_breakdown.csv",),
            predictions=pd.DataFrame(),
        )

        train_workflow.main()  # must not raise

        mock_run_analysis.assert_called_once()
        # Both attaches (analysis, then val diagnostics) fail and are swallowed.
        assert mock_log_eval_results.call_count == 2


def _config_columns(cfg, schema, run_id=None):
    """The champion run's logged columns: here the config's selection."""
    return runs.resolve_run_columns(cfg, schema, run_id=None)


def _config_temporal(cfg, run_id):
    """The champion run's strategy and horizon: here the config's."""
    return cfg.temporal.strategy, cfg.temporal.horizon


def _config_split(cfg, run_id, frame):
    """The champion run's split: here the config's."""
    return runs.get_run_split(cfg, None, frame)


class TestEvaluateMain:
    # The champion resolves to "run-1"; its logged columns, strategy and split
    # are stood in by the config's (no live MlflowClient call). Inside
    # resolve_run_columns, src.tracking.runs.get_model_run_id is
    # patched to None so the columns come from features.select.
    @mock.patch("src.evaluation.main.get_model_run_id", return_value="run-1")
    @mock.patch("src.evaluation.main.resolve_run_columns", new=_config_columns)
    @mock.patch("src.evaluation.main.get_run_temporal", new=_config_temporal)
    @mock.patch("src.evaluation.main.get_run_split", new=_config_split)
    @mock.patch("src.tracking.runs.get_model_run_id", return_value=None)
    @mock.patch("src.evaluation.main.log_evaluation_results")
    @mock.patch("src.evaluation.main.load_model_from_registry")
    @mock.patch("src.evaluation.main.load_config")
    def test_main_evaluates(
        self,
        mock_load_config,
        mock_load_model,
        mock_log_results,
        mock_reporting_run_id,
        mock_main_run_id,
        tmp_path,
        sample_config,
    ):
        """Positive: evaluate.main() loads test features and prints metrics."""
        from src.common.superset import build_manifest, superset_paths, write_manifest
        from src.features.main import build_features

        raw_dir = tmp_path / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        sample_df_96 = pd.DataFrame(
            {
                "timestamp": pd.date_range(
                    "2023-12-28 23:00:00", periods=96, freq="h", tz="UTC"
                ),
                "price_eur_mwh": np.linspace(40, 60, 96),
            }
        )
        sample_df_96.to_csv(raw_dir / "entsoe_prices.csv", index=False)

        superset_dir = tmp_path / "processed" / "superset"
        superset_dir.mkdir(parents=True, exist_ok=True)

        cfg = sample_config
        cfg.data.raw_path = str(raw_dir) + "/"
        cfg.data.superset_dir = str(superset_dir) + "/"
        # Keep the test hermetic: plots would otherwise be written into the
        # project's reports/ directory.
        cfg.evaluation.generate_plots = False

        # Featurise materialises the superset. A 96-row frame keeps a
        # non-empty 24-row test split after the warm-up NaN drop.
        frame, schema = build_features(
            sample_df_96,
            cfg.features,
            cfg.data.target_col,
            weather=None,
            drop_na=False,
            tz="Europe/Warsaw",
        )
        paths = superset_paths(cfg)
        frame.to_parquet(paths.parquet, index=False)
        schema.save(paths.schema)
        write_manifest(paths, build_manifest(paths, cfg, raw_csv_path=None))

        mock_load_config.return_value = cfg
        mock_model = mock.MagicMock()
        mock_model.predict.return_value = np.full(24, 50.0)
        mock_load_model.return_value = mock_model

        evaluate_mod.main()

        mock_model.predict.assert_called_once()
        mock_log_results.assert_called_once()

    @mock.patch("src.evaluation.main.get_model_run_id", return_value="run-1")
    @mock.patch("src.evaluation.main.resolve_run_columns", new=_config_columns)
    @mock.patch("src.evaluation.main.get_run_temporal", new=_config_temporal)
    @mock.patch("src.evaluation.main.get_run_split", new=_config_split)
    @mock.patch("src.tracking.runs.get_model_run_id", return_value=None)
    @mock.patch("src.evaluation.main.log_evaluation_results")
    @mock.patch("src.evaluation.main.load_model_from_registry")
    @mock.patch("src.evaluation.main.load_config")
    def test_main_delegates_to_run_analysis(
        self,
        mock_load_config,
        mock_load_model,
        mock_log_results,
        mock_reporting_run_id,
        mock_main_run_id,
        superset_dir,
        sample_config,
        tmp_path,
    ):
        """Positive: the test split is delegated to ``run_analysis``.

        The canned result's metrics and split-prefixed artifact paths must
        reach ``log_evaluation_results`` untouched — this pins the
        delegation seam between ``main`` and the orchestrator.
        """
        from pathlib import Path

        from src.evaluation.analysis import AnalysisResult

        cfg = sample_config  # superset_dir already repointed at tmp_path
        # Hermetic: no reports/ writes (run_analysis is mocked anyway).
        cfg.evaluation.generate_plots = False
        mock_load_config.return_value = cfg
        mock_model = mock.MagicMock()
        mock_load_model.return_value = mock_model
        canned = AnalysisResult(
            metrics={"rmse": 1.0, "mae": 0.5},
            artifact_paths=("test_residual_breakdown.csv",),
            predictions=pd.DataFrame(),
        )
        with mock.patch(
            "src.evaluation.main.run_analysis", return_value=canned
        ) as mock_run:
            evaluate_mod.main()

        args, kwargs = mock_run.call_args
        assert args[1] is mock_model  # the registry-loaded model
        assert isinstance(args[2], pd.DataFrame) and len(args[2]) > 0
        assert args[3] == "test"  # split prefix drives the artifact names
        assert isinstance(args[4], list) and args[4]  # resolved feature cols
        assert kwargs == {"output_dir": Path("reports"), "naive_period": 168}
        mock_log_results.assert_called_once()
        log_args, log_kwargs = mock_log_results.call_args
        assert log_args[:2] == (cfg, canned.metrics)
        assert log_args[2][:-1] == list(canned.artifact_paths)
        pred_path = Path(log_args[2][-1])
        assert pred_path.name == "predictions_test.parquet"
        assert log_kwargs == {"run_id": "run-1"}
        assert not pred_path.parent.exists()  # temp prediction dir cleaned up

    @mock.patch("src.evaluation.main.get_model_run_id", return_value="run-1")
    @mock.patch("src.evaluation.main.resolve_run_columns", new=_config_columns)
    @mock.patch("src.evaluation.main.get_run_temporal", new=_config_temporal)
    @mock.patch("src.evaluation.main.get_run_split", new=_config_split)
    @mock.patch("src.tracking.runs.get_model_run_id", return_value=None)
    @mock.patch(
        "src.evaluation.main.log_evaluation_results",
        side_effect=RuntimeError("mlflow down"),
    )
    @mock.patch("src.evaluation.main.load_model_from_registry")
    @mock.patch("src.evaluation.main.load_config")
    def test_mlflow_logging_failure_fails_evaluate(
        self,
        mock_load_config,
        mock_load_model,
        mock_log_results,
        mock_reporting_run_id,
        mock_main_run_id,
        superset_dir,
        sample_config,
        tmp_path,
    ):
        """Negative: nothing logged -> the command fails (and cleans up)."""
        from pathlib import Path

        from src.evaluation.analysis import AnalysisResult

        sample_config.evaluation.generate_plots = False
        mock_load_config.return_value = sample_config
        canned = AnalysisResult(
            metrics={"mae": 0.5}, artifact_paths=(), predictions=pd.DataFrame()
        )
        with (
            mock.patch("src.evaluation.main.run_analysis", return_value=canned),
            pytest.raises(RuntimeError, match="mlflow down"),
        ):
            evaluate_mod.main()
        pred_path = Path(mock_log_results.call_args.args[2][-1])
        assert pred_path.name == "predictions_test.parquet"
        assert not pred_path.parent.exists()


class TestCliDispatch:
    """``python -m src`` dispatch: evaluate --run-id and report.

    MLflow is mocked throughout — no tracking server in unit tests.
    """

    def test_evaluate_run_id_reaches_evaluation_main(self):
        """Positive: `evaluate --run-id X` calls evaluation.main(run_id='X')."""
        import src.cli as cli

        with mock.patch.object(cli, "evaluate_main") as mock_eval:
            with mock.patch("sys.argv", ["src", "evaluate", "--run-id", "abc123"]):
                cli.main()
        mock_eval.assert_called_once_with(run_id="abc123", challenger=False)

    def test_evaluate_default_run_id_none(self):
        """Positive: bare `evaluate` passes run_id=None (champion alias)."""
        import src.cli as cli

        with mock.patch.object(cli, "evaluate_main") as mock_eval:
            with mock.patch("sys.argv", ["src", "evaluate"]):
                cli.main()
        mock_eval.assert_called_once_with(run_id=None, challenger=False)

    def test_report_dispatches_to_report_main(self):
        """Positive: `report --series B` reaches report.main with the flag."""
        import src.cli as cli

        with mock.patch.object(cli, "report_main") as mock_report:
            with mock.patch("sys.argv", ["src", "report", "--series", "B"]):
                cli.main()
        mock_report.assert_called_once()
        argv = mock_report.call_args.kwargs["argv"]
        assert "--series" in argv and "B" in argv

    def test_report_dm_forwards_dm_reference_split(self):
        """Positive: `report --dm --reference X --split val` forwards flags."""
        import src.cli as cli

        captured = {}

        def _capture(argv):
            captured["argv"] = argv

        with mock.patch.object(cli, "report_main", side_effect=_capture):
            with mock.patch(
                "sys.argv",
                ["src", "report", "--dm", "--reference", "abc123", "--split", "val"],
            ):
                cli.main()
        argv = captured["argv"]
        assert "--dm" in argv
        assert "--reference" in argv and "abc123" in argv
        assert "--split" in argv and "val" in argv
