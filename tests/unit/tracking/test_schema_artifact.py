"""Unit tests for ``tracking/schema_artifact.py`` (typed reads + retry).

Pins that transient MLflow errors (``MlflowException`` with a non-404 code,
``requests`` connection errors) are retried, while a missing artifact is not.
"""

from unittest import mock

import pytest
import requests
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import INTERNAL_ERROR, RESOURCE_DOES_NOT_EXIST

import src.tracking.schema_artifact as schema_artifact
from src.common.schema import ColumnRole, ColumnSpec, FeatureSchema
from src.tracking.schema_artifact import (
    SchemaConnectionError,
    SchemaCorruptionError,
    read_feature_schema,
)


@pytest.fixture
def schema() -> FeatureSchema:
    return FeatureSchema(
        columns={
            "hour": ColumnSpec(
                name="hour", role=ColumnRole.FEATURE, family="calendar.basic"
            )
        }
    )


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(schema_artifact, "_sleep", sleeps.append)
    return sleeps


@pytest.fixture
def client():
    with mock.patch("src.tracking.schema_artifact.mlflow.MlflowClient") as patched:
        yield patched.return_value


class TestDownloadRetry:
    """Transient failures are retried; others are not."""

    def test_transient_then_success(self, client, schema, tmp_path, _no_sleep):
        """Positive: two connection errors, then the artifact arrives."""
        path = tmp_path / "features_schema.json"
        schema.save(path)
        client.download_artifacts.side_effect = [
            requests.exceptions.ConnectionError("blip"),
            ConnectionError("blip"),
            str(path),
        ]
        assert read_feature_schema("run-1") == schema
        assert client.download_artifacts.call_count == 3
        assert _no_sleep == [1.0, 2.0]

    def test_retries_exhausted_raises_connection_error(self, client):
        """Negative: still failing after MAX attempts -> SchemaConnectionError."""
        client.download_artifacts.side_effect = requests.exceptions.Timeout("slow")
        with pytest.raises(SchemaConnectionError):
            read_feature_schema("run-1")
        assert client.download_artifacts.call_count == (
            schema_artifact.MAX_DOWNLOAD_ATTEMPTS
        )

    def test_server_error_is_retried(self, client):
        """Positive: an MLflow 5xx-style error counts as transient."""
        client.download_artifacts.side_effect = MlflowException(
            "boom", error_code=INTERNAL_ERROR
        )
        with pytest.raises(SchemaConnectionError):
            read_feature_schema("run-1")
        assert client.download_artifacts.call_count == 3

    def test_not_found_returns_none_without_retry(self, client):
        """Positive: a missing artifact is None, not an error, and not retried."""
        client.download_artifacts.side_effect = MlflowException(
            "missing", error_code=RESOURCE_DOES_NOT_EXIST
        )
        assert read_feature_schema("run-1") is None
        assert client.download_artifacts.call_count == 1

    def test_local_file_store_missing_returns_none(self, client):
        """Positive: a file-store FileNotFoundError also means 'absent'."""
        client.download_artifacts.side_effect = FileNotFoundError("nope")
        assert read_feature_schema("run-1") is None

    def test_unclassified_error_propagates_unchanged(self, client):
        """Negative: programming errors are not swallowed or retried."""
        client.download_artifacts.side_effect = TypeError("bug")
        with pytest.raises(TypeError):
            read_feature_schema("run-1")
        assert client.download_artifacts.call_count == 1


class TestCorruption:
    """Parse failures surface as ``SchemaCorruptionError``."""

    def test_corrupt_download_raises(self, client, tmp_path):
        path = tmp_path / "features_schema.json"
        path.write_text("{not json", encoding="utf-8")
        client.download_artifacts.return_value = str(path)
        with pytest.raises(SchemaCorruptionError):
            read_feature_schema("run-1")

    def test_corrupt_local_artifact_raises(self, tmp_path):
        (tmp_path / "config").mkdir()
        (tmp_path / "config" / "features_schema.json").write_text("[]")
        with pytest.raises(SchemaCorruptionError):
            read_feature_schema(None, artifact_root=tmp_path)

    def test_no_run_id_returns_none(self):
        """Negative: nothing to look up -> None."""
        assert read_feature_schema(None) is None
