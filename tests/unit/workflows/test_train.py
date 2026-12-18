"""Tests for ``src.workflows.train`` — train, then the post-train hooks."""

from unittest import mock

import pytest

from src.config.models import SplitConfig
from src.training import main as training
from src.workflows import train as workflow
from tests.fakes.tracker import FakeTracker


def _rolling(cfg):
    data = cfg.data.model_copy(
        update={
            "split": SplitConfig(mode="rolling"),
            "train_end": None,
            "val_end": None,
        }
    )
    return cfg.model_copy(update={"data": data})


class TestRun:
    def test_split_resolved_once_then_hooks_in_order(self, sample_config):
        """Positive: training and every hook get the same resolved config."""
        resolved = sample_config.model_copy()
        outcome = mock.MagicMock(run_id="run-7")
        calls = []
        tracker = FakeTracker()
        with (
            mock.patch.object(
                workflow, "resolve_superset_split", return_value=resolved
            ) as resolve,
            mock.patch.object(
                workflow.training,
                "run",
                side_effect=lambda cfg, t: calls.append(("train", cfg, t)) or outcome,
            ),
            mock.patch.object(
                workflow,
                "attach_val_analysis",
                side_effect=lambda cfg, o: calls.append(("analysis", cfg, o)),
            ),
            mock.patch.object(
                workflow,
                "attach_val_diagnostics",
                side_effect=lambda cfg, o: calls.append(("diagnostics", cfg, o)),
            ),
            mock.patch.object(
                workflow,
                "monitor_after_train",
                side_effect=lambda cfg, r: calls.append(("monitor", cfg, r)),
            ),
        ):
            assert workflow.run(sample_config, tracker) == "run-7"

        resolve.assert_called_once_with(sample_config)
        assert [c[0] for c in calls] == ["train", "analysis", "diagnostics", "monitor"]
        assert all(c[1] is resolved for c in calls)
        assert calls[0][2] is tracker
        assert calls[-1][2] == "run-7"

    def test_default_tracker_is_the_configured_server(self, sample_config):
        """Positive: ``main`` logs to the MLflow server of the config."""
        with (
            mock.patch.object(workflow, "load_config", return_value=sample_config),
            mock.patch.object(workflow, "setup_logging"),
            mock.patch.object(workflow, "MlflowTracker") as tracker_cls,
            mock.patch.object(workflow, "run", return_value="run-1") as run,
        ):
            assert workflow.main() == "run-1"
        tracker_cls.assert_called_once_with(sample_config.mlflow)
        run.assert_called_once_with(sample_config, tracker_cls.return_value)


class TestTrainingNeedsAResolvedSplit:
    def test_unresolved_rolling_split_refused_before_fitting(self, sample_config):
        """Negative: training alone never resolves (or ignores) a rolling split."""
        with (
            mock.patch.object(training, "load_superset_features") as load,
            pytest.raises(ValueError, match="resolve_split"),
        ):
            training.run(_rolling(sample_config), FakeTracker())
        load.assert_not_called()
