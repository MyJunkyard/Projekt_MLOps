"""Unit tests for monitoring/main.py — input-drift reports with Evidently.

Evidently runs for real on small synthetic frames; the superset, the run
provenance (columns, split, champion) and MLflow are mocked.
"""

from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from src.common.clock import delivery_dates, market_tz
from src.common.schema import ColumnRole, ColumnSpec, FeatureSchema
from src.features.asof import relative_features
from src.monitoring import main as mon
from src.workflows import train as train_workflow

TARGET = "price_eur_mwh"
FEATURES = ["a", "b", "c", "d"]
FAMILIES = {
    "a": "external.load",
    "b": "external.load",
    "c": "weather.level",
    "d": "weather.level",
}


def _schema(families: dict[str, str]) -> FeatureSchema:
    columns = {
        name: ColumnSpec(name=name, role=ColumnRole.FEATURE, family=family)
        for name, family in families.items()
    }
    columns[TARGET] = ColumnSpec(name=TARGET, role=ColumnRole.TARGET)
    return FeatureSchema(columns=columns)


def _normal(n: int, cols: list[str], seed: int, shift: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({c: rng.normal(shift, 1.0, n) for c in cols})


def _superset(days: int = 20, start: str = "2023-12-20") -> pd.DataFrame:
    """Hourly superset (UTC) with four features and the target."""
    timestamps = pd.date_range(f"{start} 23:00", periods=days * 24, freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"timestamp": timestamps})
    for col in FEATURES:
        frame[col] = rng.normal(0.0, 1.0, len(frame))
    frame[TARGET] = rng.normal(80.0, 10.0, len(frame))
    return frame


@pytest.fixture
def cfg(sample_config, tmp_path):
    """sample_config (train_end 2023-12-31) with reports under tmp_path."""
    return sample_config.model_copy(
        update={
            "monitoring": sample_config.monitoring.model_copy(
                update={
                    "report_dir": str(tmp_path / "reports"),
                    "current_window_days": 3,
                }
            ),
            "data": sample_config.data.model_copy(
                update={"reference_path": str(tmp_path / "reference.parquet")}
            ),
        }
    )


# ---------------------------------------------------------------------------
# Frames
# ---------------------------------------------------------------------------


class TestBuildReference:
    def test_train_rows_and_run_columns_only(self, cfg):
        """Positive: rows before train_end, the run's columns, no horizon_step."""
        frame = _superset()
        reference = mon.build_reference(frame, ["a", "c", "horizon_step"], cfg.data)

        assert list(reference.columns) == ["a", "c"]
        days = delivery_dates(
            frame["timestamp"], market_tz(cfg.data.entsoe.bidding_zone)
        )
        n_train = int((days < pd.Timestamp(cfg.data.train_end)).sum())
        assert len(reference) == n_train

    def test_nan_drop_follows_selected_columns(self, cfg):
        """Edge: NaN in an unselected column keeps the row; in a selected
        column or the target it drops the row."""
        frame = _superset()
        frame.loc[0, "b"] = np.nan  # unselected → kept
        frame.loc[1, "a"] = np.nan  # selected → dropped
        frame.loc[2, TARGET] = np.nan  # target → dropped
        full = mon.build_reference(_superset(), ["a"], cfg.data)
        reference = mon.build_reference(frame, ["a"], cfg.data)
        assert len(reference) == len(full) - 2


class TestBuildCurrent:
    def test_newest_days_and_nan_target_kept(self, cfg):
        """Positive: exactly the newest N delivery days; a NaN target stays."""
        frame = _superset(days=10)
        frame.loc[len(frame) - 1, TARGET] = np.nan
        current = mon.build_current(frame, ["a", "b"], cfg.data, window_days=3)

        assert list(current.columns) == ["a", "b"]
        days = delivery_dates(
            frame["timestamp"], market_tz(cfg.data.entsoe.bidding_zone)
        )
        newest = np.sort(days.unique())[-3:]
        assert len(current) == int(days.isin(newest).sum())
        assert current["a"].iloc[-1] == frame["a"].iloc[-1]

    def test_nan_feature_row_dropped(self, cfg):
        """Edge: a row with a NaN feature is left out of the window."""
        frame = _superset(days=10)
        full = mon.build_current(frame, ["a"], cfg.data, window_days=3)
        frame.loc[len(frame) - 1, "a"] = np.nan
        assert len(mon.build_current(frame, ["a"], cfg.data, 3)) == len(full) - 1

    def test_no_complete_row_raises(self, cfg):
        """Negative: an all-NaN column leaves nothing to monitor."""
        frame = _superset(days=5)
        frame["a"] = np.nan
        with pytest.raises(ValueError, match="complete"):
            mon.build_current(frame, ["a"], cfg.data, window_days=3)


# ---------------------------------------------------------------------------
# Drift statistics
# ---------------------------------------------------------------------------


class TestEvidentlyDrift:
    def test_shift_in_half_the_columns(self):
        """Positive: +3σ in two of four columns → share 0.5, both listed."""
        reference = _normal(400, FEATURES, seed=1)
        current = _normal(400, FEATURES, seed=2)
        current[["a", "b"]] += 3.0
        summary = mon.drift_summary(mon.evidently_report(reference, current).dict())

        assert summary.share == pytest.approx(0.5)
        assert summary.n_drifted == 2
        drifted = set(summary.columns.loc[summary.columns["drifted"], "column"])
        assert drifted == {"a", "b"}

    def test_identical_frames_do_not_drift(self):
        """Negative: the same sample twice → no drifted column."""
        reference = _normal(400, FEATURES, seed=1)
        summary = mon.drift_summary(
            mon.evidently_report(reference, reference.copy()).dict()
        )
        assert summary.share == 0.0
        assert not summary.columns["drifted"].any()

    def test_bool_columns_are_monitored(self):
        """Edge: a bool feature is compared as 0/1 (no Evidently error)."""
        rng = np.random.default_rng(3)
        reference = pd.DataFrame(
            {"flag": rng.random(300) < 0.2, "x": rng.normal(size=300)}
        )
        current = pd.DataFrame(
            {"flag": rng.random(300) < 0.8, "x": rng.normal(size=300)}
        )
        summary = mon.drift_summary(mon.evidently_report(reference, current).dict())
        assert "flag" in set(summary.columns["column"])
        assert bool(summary.columns.set_index("column").loc["flag", "drifted"])

    def test_z_score_invariant_to_level_shift(self):
        """Positive: a price level shift drifts the level, not its z-score.

        Over 1000 rows per sample, so Evidently uses a distance method.
        """
        rng = np.random.default_rng(5)
        n = 3000
        index = pd.date_range("2024-01-01", periods=2 * n, freq="h", tz="UTC")
        level = np.r_[np.full(n, 50.0), np.full(n, 150.0)]
        hours = index.hour.to_numpy()
        values = level + 10.0 * np.sin(2 * np.pi * hours / 24) + rng.normal(0, 3, 2 * n)
        series = pd.Series(values, index=index)
        z_col = relative_features("price", series, index, [24])["price_z_24h"][0]
        frame = pd.DataFrame({"price": values, "price_z_24h": z_col})

        reference = frame.iloc[24:n].reset_index(drop=True)
        current = frame.iloc[n + 24 :].reset_index(drop=True)
        summary = mon.drift_summary(mon.evidently_report(reference, current).dict())
        verdict = summary.columns.set_index("column")

        assert "p_value" not in verdict.loc["price", "method"]
        assert bool(verdict.loc["price", "drifted"])
        assert not bool(verdict.loc["price_z_24h", "drifted"])


class TestDriftSummary:
    @staticmethod
    def _metric(kind: str, value, **config) -> dict:
        return {
            "config": {"type": f"evidently:metric_v2:{kind}", **config},
            "value": value,
        }

    def test_p_value_and_distance_rules(self):
        """Positive: p-value below / distance at-or-above the threshold drifts."""
        snapshot = {
            "metrics": [
                self._metric("DriftedColumnsCount", {"count": 2.0, "share": 0.5}),
                self._metric(
                    "ValueDrift", 0.01, column="a", method="K-S p_value", threshold=0.05
                ),
                self._metric(
                    "ValueDrift", 0.20, column="b", method="K-S p_value", threshold=0.05
                ),
                self._metric(
                    "ValueDrift",
                    0.10,
                    column="c",
                    method="Wasserstein distance (normed)",
                    threshold=0.1,
                ),
                self._metric(
                    "ValueDrift",
                    0.09,
                    column="d",
                    method="Wasserstein distance (normed)",
                    threshold=0.1,
                ),
                self._metric("MeanValue", 1.0, column="a"),
            ]
        }
        summary = mon.drift_summary(snapshot)
        assert summary.share == 0.5 and summary.n_drifted == 2
        assert summary.columns.set_index("column")["drifted"].to_dict() == {
            "a": True,
            "b": False,
            "c": True,
            "d": False,
        }

    def test_missing_count_metric_raises(self):
        """Negative: a snapshot without DriftedColumnsCount is rejected."""
        with pytest.raises(ValueError, match="DriftedColumnsCount"):
            mon.drift_summary({"metrics": []})


class TestFamilyOutOfRange:
    def test_shifted_family_ranks_first(self):
        """Positive: the shifted family is fully out of range and ranked first."""
        reference = _normal(500, FEATURES, seed=1)
        current = _normal(500, FEATURES, seed=2)
        current[["a", "b"]] += 10.0
        table = mon.family_out_of_range(reference, current, _schema(FAMILIES))

        assert list(table.index) == ["external.load", "weather.level"]
        assert table.loc["external.load", "share_outside"] == pytest.approx(1.0)
        assert table.loc["weather.level", "share_outside"] < 0.1
        assert table.loc["external.load", "shift"] > 5.0

    def test_no_schema_features_gives_empty_table(self):
        """Edge: columns unknown to the schema → empty table."""
        reference = _normal(50, ["zz"], seed=1)
        table = mon.family_out_of_range(reference, reference, _schema(FAMILIES))
        assert table.empty
        assert list(table.columns) == ["share_outside", "shift"]


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


@pytest.fixture
def patched(cfg):
    """Patch the superset, run provenance and MLflow of ``monitor``."""
    frame = _superset(days=52, start="2023-11-20")  # train until Dec 30
    newest = frame["timestamp"] >= frame["timestamp"].max() - pd.Timedelta(days=3)
    frame.loc[newest, ["a", "b"]] += 5.0
    schema = _schema(FAMILIES)
    with (
        mock.patch.object(mon, "open_superset", return_value=(frame, schema)),
        mock.patch.object(
            mon,
            "resolve_run_columns",
            return_value=(FEATURES + ["horizon_step"], schema.subset(FEATURES)),
        ),
        mock.patch.object(mon, "get_run_split", return_value=cfg.data),
        mock.patch.object(mon, "get_model_run_id", return_value="champ-1") as champ,
        mock.patch.object(mon, "mlflow") as mlflow,
    ):
        mlflow.start_run.return_value.__enter__.return_value.info.run_id = "log-run"
        yield mock.Mock(
            mlflow=mlflow, champion=champ, frame=frame, schema=schema, newest=newest
        )


class TestMonitor:
    def test_scheduled_run_logs_monitoring_run(self, cfg, patched):
        """Positive: champion monitored; a kind=monitoring run gets the
        metrics and the HTML/CSV artifacts; the shifted family fails."""
        result = mon.monitor(cfg)

        assert result.run_id == "champ-1"
        assert result.n_columns == 4
        assert result.drift_share == pytest.approx(0.5)
        assert result.oor_family == "external.load"
        assert result.oor_share_max > 0.9
        assert result.failed
        assert result.mlflow_run_id == "log-run"
        assert result.report_path.exists()
        assert result.report_path.name.startswith("champ-1_")
        assert list(result.family_table.index)[0] == "external.load"

        mlflow = patched.mlflow
        mlflow.set_experiment.assert_called_once_with(cfg.mlflow.experiment_name)
        mlflow.start_run.assert_called_once_with(
            run_name=f"monitor-{cfg.serving.default_model_type}"
        )
        tags = mlflow.set_tags.call_args.args[0]
        assert tags["kind"] == "monitoring"
        assert tags["monitored_run_id"] == "champ-1"
        metrics = mlflow.log_metrics.call_args.args[0]
        assert metrics["drift_share"] == pytest.approx(0.5)
        assert metrics["drift_detected"] == 1.0
        assert metrics["oor_share_max"] == pytest.approx(result.oor_share_max)
        assert metrics["n_monitored_columns"] == 4.0
        assert "oor_share_external.load" in metrics
        logged = [
            (Path(c.args[0]).name, c.kwargs["artifact_path"])
            for c in mlflow.log_artifact.call_args_list
        ]
        assert logged == [
            (result.report_path.name, "monitoring"),
            ("family_drift.csv", "monitoring"),
            ("column_drift.csv", "monitoring"),
        ]

    def test_log_to_run_reuses_the_run(self, cfg, patched):
        """Positive: the train hook logs onto the trained run, untagged."""
        result = mon.monitor(cfg, run_id="trained-7", log_to_run=True)

        patched.champion.assert_not_called()
        patched.mlflow.start_run.assert_called_once_with(run_id="trained-7")
        patched.mlflow.set_tags.assert_not_called()
        patched.mlflow.set_experiment.assert_not_called()
        assert result.run_id == "trained-7"

    def test_in_range_passes(self, cfg, patched):
        """Negative: without the shift every family stays in range."""
        patched.frame.loc[patched.newest, ["a", "b"]] -= 5.0
        result = mon.monitor(cfg)
        assert result.oor_share_max < cfg.monitoring.oor_share_fail
        assert not result.failed
        assert patched.mlflow.log_metrics.call_args.args[0]["drift_detected"] == 0.0

    def test_fallback_reads_reference_file(self, cfg, patched):
        """Edge: no champion → the reference parquet is the reference."""
        patched.champion.return_value = None
        _normal(300, FEATURES, seed=9).to_parquet(cfg.data.reference_path)
        with mock.patch.object(mon, "resolve_selection", return_value=FEATURES):
            result = mon.monitor(cfg)

        assert result.run_id is None
        assert result.report_path.name.startswith("reference_")
        assert patched.mlflow.set_tags.call_args.args[0]["monitored_run_id"] == "none"

    def test_fallback_without_file_raises(self, cfg, patched):
        """Negative: no champion and no reference file → FileNotFoundError."""
        patched.champion.return_value = None
        with pytest.raises(FileNotFoundError, match="featurise"):
            mon.monitor(cfg)


class TestMain:
    def test_sets_tracking_and_monitors(self, cfg):
        """Positive: main loads the config and monitors the champion."""
        with (
            mock.patch.object(mon, "load_config", return_value=cfg),
            mock.patch.object(mon, "setup_logging"),
            mock.patch.object(mon, "connect") as connect,
            mock.patch.object(mon, "monitor") as monitor,
        ):
            result = mon.main(model_type="lightgbm")

        connect.assert_called_once_with(cfg.mlflow)
        monitor.assert_called_once_with(cfg, run_id=None, model_type="lightgbm")
        assert result is monitor.return_value


# ---------------------------------------------------------------------------
# Train hook
# ---------------------------------------------------------------------------


class TestMonitorAfterTrain:
    def _cfg(self, cfg, on: bool):
        return cfg.model_copy(
            update={
                "monitoring": cfg.monitoring.model_copy(update={"run_after_train": on})
            }
        )

    def test_off_by_default(self, cfg):
        """Negative: run_after_train false → no monitoring."""
        with mock.patch.object(train_workflow, "monitor") as monitor:
            train_workflow.monitor_after_train(self._cfg(cfg, False), "r1")
        monitor.assert_not_called()

    def test_on_logs_to_the_trained_run(self, cfg, caplog):
        """Positive: on → monitor the trained run; a failure only warns."""
        with mock.patch.object(train_workflow, "monitor") as monitor:
            monitor.return_value = mock.Mock(
                failed=True, oor_family="target.seasonal", oor_share_max=0.3
            )
            train_workflow.monitor_after_train(self._cfg(cfg, True), "r1")
        monitor.assert_called_once_with(mock.ANY, run_id="r1", log_to_run=True)
        assert "target.seasonal is 30% out of range" in caplog.text

    def test_error_never_fails_training(self, cfg, caplog):
        """Edge: a monitoring exception is logged, not raised."""
        with mock.patch.object(
            train_workflow, "monitor", side_effect=RuntimeError("boom")
        ):
            train_workflow.monitor_after_train(self._cfg(cfg, True), "r1")
        assert "boom" in caplog.text
