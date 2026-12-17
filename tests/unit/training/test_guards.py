"""Training guards: finite predictions, importance names, hook logging."""

import logging
from unittest import mock

import numpy as np
import pytest

from src.config.models import MlflowConfig
from src.tracking.training_runs import log_feature_importances
from src.training import main as train_main
from src.workflows import train as train_workflow
from tests.fakes.tracker import FakeTracker


class TestRequireFinite:
    """Every strategy refuses NaN or infinite val predictions."""

    def test_finite_predictions_pass(self):
        """Positive: finite values are accepted."""
        train_main._require_finite(np.array([1.0, 2.0]), "xgboost", "val rows")

    @pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
    def test_non_finite_predictions_raise(self, bad):
        """Negative: one bad value fails the run with a count."""
        with pytest.raises(ValueError, match="non-finite predictions for 1 val rows"):
            train_main._require_finite(np.array([1.0, bad]), "xgboost", "val rows")


class TestFeatureImportances:
    """Importances are logged only when they match the names."""

    def test_matching_lengths_are_logged(self):
        """Positive: one value per name, sorted descending."""
        model = mock.MagicMock(feature_importances_=np.array([0.2, 0.8]))
        tracker = FakeTracker()
        with tracker.start_run():
            log_feature_importances(tracker, model, ["a", "b"])
        logged = tracker.run.artifacts["feature_importances/feature_importances.json"]
        assert list(logged) == ["b", "a"]

    def test_length_mismatch_is_not_logged(self, caplog):
        """Negative: never pair importances with the wrong names."""
        model = mock.MagicMock(feature_importances_=np.array([0.2, 0.8, 0.0]))
        tracker = FakeTracker()
        with (
            caplog.at_level(logging.WARNING, logger="src.tracking.training_runs"),
            tracker.start_run(),
        ):
            log_feature_importances(tracker, model, ["a", "b"])
        assert tracker.run.artifacts == {}
        assert "3 values for 2 feature names" in caplog.text


class TestValAnalysisHook:
    """The val-split analysis hook reports what happened."""

    def test_failed_attach_is_not_reported_as_attached(self, sample_config, caplog):
        """Negative: a failed attach logs a warning only."""
        result = mock.MagicMock(artifact_paths=("a.csv",))
        sample_config.evaluation.run_analysis_after_train = True
        outcome = mock.MagicMock(run_id="run-1")
        outcome.val_analysis.options = {}
        with (
            mock.patch.object(train_workflow, "run_analysis", return_value=result),
            mock.patch.object(
                train_workflow,
                "log_evaluation_results",
                side_effect=RuntimeError("down"),
            ),
            caplog.at_level(logging.INFO, logger="src.workflows.train"),
        ):
            train_workflow.attach_val_analysis(sample_config, outcome)
        assert "Could not attach" in caplog.text
        assert "attached to run" not in caplog.text


class TestPromotionDefault:
    """The champion moves at train time only when a config says so."""

    def test_default_is_the_gate(self):
        """Positive: without the key only ``promote`` moves the champion."""
        assert MlflowConfig().promote_to_production is False
