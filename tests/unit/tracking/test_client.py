"""Tests for ``src.tracking.client`` — connect, the MLflow tracker, the fake."""

import inspect
from types import SimpleNamespace
from unittest import mock

import pytest
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import INVALID_PARAMETER_VALUE

from src.common.errors import TrackingUnavailableError
from src.config.models import MlflowConfig
from src.tracking import client as client_mod
from src.tracking.client import MlflowTracker, Tracker, connect
from tests.fakes.tracker import FakeTracker


def _cfg() -> MlflowConfig:
    return MlflowConfig(tracking_uri="http://mlflow:5000", experiment_name="exp")


@pytest.fixture
def mlflow_mock(monkeypatch):
    """The ``mlflow`` module as ``tracking.client`` sees it."""
    fake = mock.MagicMock()
    monkeypatch.setattr(client_mod, "mlflow", fake)
    return fake


class TestConnect:
    def test_sets_the_uri_and_returns_a_client(self, mlflow_mock):
        """Positive: the configured server, for the fluent API and the client."""
        result = connect(_cfg())

        mlflow_mock.set_tracking_uri.assert_called_once_with("http://mlflow:5000")
        assert result is mlflow_mock.MlflowClient.return_value


class TestMlflowTracker:
    def test_connects_once(self, mlflow_mock):
        """Positive: the URI is set when the tracker is made, not per call."""
        tracker = MlflowTracker(_cfg())
        tracker.set_alias("xgboost", "champion", "3")
        tracker.set_version_tag("xgboost", "3", "promoted", "true")

        mlflow_mock.set_tracking_uri.assert_called_once()
        tracker.client.set_registered_model_alias.assert_called_once_with(
            name="xgboost", alias="champion", version="3"
        )
        tracker.client.set_model_version_tag.assert_called_once_with(
            "xgboost", "3", "promoted", "true"
        )

    def test_start_run_uses_the_experiment(self, mlflow_mock):
        """Positive: runs open in the configured experiment; the id is yielded."""
        run = mlflow_mock.start_run.return_value.__enter__.return_value
        run.info.run_id = "abc"

        with MlflowTracker(_cfg()).start_run(run_name="r") as run_id:
            assert run_id == "abc"

        mlflow_mock.set_experiment.assert_called_once_with("exp")
        mlflow_mock.start_run.assert_called_once_with(run_name="r")

    @pytest.mark.parametrize(("registered", "expected"), [(7, "7"), (None, None)])
    def test_log_model_returns_the_version(
        self, mlflow_mock, monkeypatch, registered, expected
    ):
        """Positive: the new version as a string; ``None`` when unregistered."""
        log_model = mock.MagicMock(
            return_value=SimpleNamespace(registered_model_version=registered)
        )
        monkeypatch.setattr(client_mod, "log_model", log_model)

        assert MlflowTracker(_cfg()).log_model("m", "xgboost") == expected
        assert log_model.call_args.kwargs["serialization_format"] == "cloudpickle"
        assert log_model.call_args.kwargs["registered_model_name"] == "xgboost"

    def test_missing_alias_is_none(self, mlflow_mock):
        """Positive: an absent alias is a normal state."""
        tracker = MlflowTracker(_cfg())
        tracker.client.get_model_version_by_alias.side_effect = MlflowException(
            "Registered model alias champion not found.",
            error_code=INVALID_PARAMETER_VALUE,
        )
        assert tracker.version_by_alias("xgboost", "champion") is None

    def test_outage_is_not_a_missing_alias(self, mlflow_mock):
        """Negative: a failed request raises instead of reading as "absent"."""
        tracker = MlflowTracker(_cfg())
        tracker.client.get_model_version_by_alias.side_effect = MlflowException(
            "API request to http://mlflow:5000 failed"
        )
        with pytest.raises(TrackingUnavailableError):
            tracker.version_by_alias("xgboost", "champion")


def _public_methods(cls) -> dict[str, inspect.Signature]:
    return {
        name: inspect.signature(member)
        for name, member in inspect.getmembers(cls, inspect.isfunction)
        if not name.startswith("_")
    }


class TestFakeMatchesProtocol:
    """The fake and the MLflow adapter implement the same interface."""

    @pytest.mark.parametrize("implementation", [MlflowTracker, FakeTracker])
    def test_every_protocol_method_with_its_parameters(self, implementation):
        """Positive: same names and parameters as ``Tracker``."""
        protocol = _public_methods(Tracker)
        implemented = _public_methods(implementation)
        for name, signature in protocol.items():
            assert name in implemented, name
            assert list(implemented[name].parameters) == list(signature.parameters)


class TestFakeTracker:
    """The fake refuses what MLflow refuses."""

    def test_logging_needs_a_run(self):
        """Negative: no active run."""
        with pytest.raises(RuntimeError, match="no active run"):
            FakeTracker().log_metrics({"mae": 1.0})

    def test_one_run_at_a_time(self):
        """Negative: nested runs are refused."""
        tracker = FakeTracker()
        with tracker.start_run(), pytest.raises(RuntimeError, match="active"):
            with tracker.start_run():
                pass

    def test_changed_param_refused(self):
        """Negative: a param cannot change its value."""
        tracker = FakeTracker()
        with tracker.start_run():
            tracker.log_params({"a": 1})
            tracker.log_params({"a": 1})
            with pytest.raises(ValueError, match="'a' changed"):
                tracker.log_params({"a": 2})

    def test_alias_needs_a_version(self):
        """Negative: aliasing a version that does not exist."""
        with pytest.raises(KeyError):
            FakeTracker().set_alias("xgboost", "champion", "1")
