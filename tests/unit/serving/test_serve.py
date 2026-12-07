"""Unit tests for the serving package — FastAPI /health and /predict endpoints.

The app keeps per-model-type caches (``_models``, ``_model_versions``,
``_feature_schemas``, ``_unsupported``). Tests populate them directly and
patch ``_load_model_type`` so no MLflow call (or retry sleep) happens.
"""

from unittest import mock

import numpy as np
import pytest
from fastapi.testclient import TestClient

import src.serving.app as serve
from src.common.schema import ColumnRole, ColumnSpec, FeatureSchema

DEFAULT = "xgboost"


@pytest.fixture(autouse=True)
def serving_cfg(monkeypatch, sample_config):
    """Fresh test config installed as the app's ``cfg``.

    The app loads ``params.yaml`` at import; replacing it keeps the tests
    independent of the values in that file. Tests may mutate it freely.
    """
    sample_config.serving.default_model_type = DEFAULT
    sample_config.mlflow.supported_model_types = [DEFAULT]
    sample_config.serving.validation.ranges = {}
    sample_config.serving.validation.max_rows = 1000
    monkeypatch.setattr(serve, "cfg", sample_config)
    return sample_config


@pytest.fixture
def client(monkeypatch):
    """TestClient with fresh (monkeypatched) caches and no real model loading.

    Every dict a test mutates is a fresh object installed by monkeypatch, so
    module state is restored after each test.
    """
    for name in ("_models", "_model_versions", "_feature_schemas", "_unsupported"):
        monkeypatch.setattr(serve, name, {})
    monkeypatch.setattr(serve, "_load_model_type", mock.MagicMock())
    return TestClient(serve.app)


@pytest.fixture
def prediction_schema():
    return FeatureSchema(
        columns={
            "hour": ColumnSpec(
                name="hour", role=ColumnRole.FEATURE, family="calendar.basic"
            ),
            "is_holiday": ColumnSpec(
                name="is_holiday", role=ColumnRole.FEATURE, family="calendar.basic"
            ),
        }
    )


def _install(model, version="1", schema=None, model_type=DEFAULT):
    serve._models[model_type] = model
    serve._model_versions[model_type] = version
    serve._feature_schemas[model_type] = schema


class TestHealth:
    def test_health_degraded_when_no_model(self, client):
        """Negative: no model loaded -> degraded, per-model status."""
        body = client.get("/health").json()
        assert body["status"] == "degraded"
        assert body["models"][DEFAULT] == {"loaded": False, "version": None}

    def test_health_ok_when_model_loaded(self, client):
        """Positive: a loaded default model -> ok with its version."""
        _install(mock.MagicMock(), version="7")
        body = client.get("/health").json()
        assert body["status"] == "ok"
        assert body["models"][DEFAULT] == {"loaded": True, "version": "7"}

    def test_health_reports_unsupported(self, client):
        """Positive: an unservable champion is reported, not crashed on."""
        serve._unsupported[DEFAULT] = "multi-output model (24 steps per row)"
        body = client.get("/health").json()
        assert "multi-output" in body["models"][DEFAULT]["unsupported"]


class TestPredict:
    def test_predict_returns_predictions(self, client, prediction_schema):
        """Positive: /predict returns predictions in schema column order."""
        model = mock.MagicMock()
        model.predict.return_value = np.array([10.0, 20.0, 30.0])
        _install(model, schema=prediction_schema)
        serve.cfg.serving.validation.ranges["hour"] = (0, 23)

        resp = client.post(
            "/predict",
            json={
                "features": [
                    {"is_holiday": 0, "hour": 1},
                    {"is_holiday": 0, "hour": 2},
                    {"is_holiday": 1, "hour": 3},
                ]
            },
        )
        assert resp.status_code == 200
        assert resp.json() == {
            "predictions": [10.0, 20.0, 30.0],
            "model_type": DEFAULT,
            "model_version": "1",
        }
        received = model.predict.call_args.args[0]
        assert list(received.columns) == ["hour", "is_holiday"]

    def test_predict_missing_column_returns_422(self, client, prediction_schema):
        """Negative: schema-backed requests need every feature."""
        _install(mock.MagicMock(), schema=prediction_schema)
        resp = client.post("/predict", json={"features": [{"hour": 1}]})
        assert resp.status_code == 422
        assert "missing" in resp.json()["detail"]
        serve._models[DEFAULT].predict.assert_not_called()

    def test_predict_nan_returns_422(self, client, prediction_schema):
        """Negative: non-finite values are rejected."""
        _install(mock.MagicMock(), schema=prediction_schema)
        response = client.post(
            "/predict",
            content='{"features": [{"hour": NaN, "is_holiday": 0}]}',
            headers={"content-type": "application/json"},
        )
        assert response.status_code == 422

    def test_predict_oversized_batch_returns_422(self, client, prediction_schema):
        """Negative: more rows than serving.validation.max_rows."""
        _install(mock.MagicMock(), schema=prediction_schema)
        serve.cfg.serving.validation.max_rows = 1
        resp = client.post(
            "/predict",
            json={
                "features": [
                    {"hour": 1, "is_holiday": 0},
                    {"hour": 2, "is_holiday": 0},
                ]
            },
        )
        assert resp.status_code == 422
        assert "maximum" in resp.json()["detail"]

    def test_predict_range_violation_returns_422(self, client, prediction_schema):
        """Negative: a value outside the configured range."""
        _install(mock.MagicMock(), schema=prediction_schema)
        serve.cfg.serving.validation.ranges["hour"] = (0, 23)
        resp = client.post(
            "/predict", json={"features": [{"hour": 24, "is_holiday": 0}]}
        )
        assert resp.status_code == 422
        assert "outside" in resp.json()["detail"]

    def test_missing_schema_is_permissive(self, client):
        """Positive: without a schema only generic checks apply."""
        model = mock.MagicMock()
        model.predict.return_value = np.array([10.0])
        _install(model, schema=None)
        resp = client.post("/predict", json={"features": [{"hour": 1}]})
        assert resp.status_code == 200
        assert resp.json()["predictions"] == [10.0]

    def test_predict_503_when_no_model(self, client):
        """Negative: model could not be loaded -> 503."""
        resp = client.post("/predict", json={"features": [{"hour": 1}]})
        assert resp.status_code == 503
        assert "not available" in resp.json()["detail"]

    def test_unknown_model_type_returns_400(self, client):
        """Negative: a type outside mlflow.supported_model_types."""
        resp = client.post(
            "/predict", json={"features": [{"hour": 1}], "model_type": "nope"}
        )
        assert resp.status_code == 400


class TestSequenceModelRefused:
    """Sequence model types are refused before any loading."""

    @pytest.mark.parametrize("model_type", ["tft", "lstm"])
    def test_sequence_type_400(self, client, model_type):
        resp = client.post(
            "/predict",
            json={"features": [{"hour": 1}], "model_type": model_type},
        )
        assert resp.status_code == 400
        assert "Stage 5" in resp.json()["detail"]
        serve._load_model_type.assert_not_called()


class TestMultiOutputRefused:
    """Champions tagged as unservable answer 400 with the reason."""

    def test_unsupported_champion_400(self, client):
        serve._unsupported[DEFAULT] = "multi-output model (24 steps per row)"
        resp = client.post("/predict", json={"features": [{"hour": 1}]})
        assert resp.status_code == 400
        assert "multi-output" in resp.json()["detail"]


class TestUnsupportedReason:
    """``unsupported_reason`` reads the model-version tags."""

    def test_requires_context(self):
        assert "sequence model" in serve.unsupported_reason(
            {"requires_context": "true"}
        )

    def test_output_horizon(self):
        assert "24 steps" in serve.unsupported_reason({"output_horizon": "24"})

    @pytest.mark.parametrize(
        "tags", [{}, {"output_horizon": "1"}, {"requires_context": "false"}]
    )
    def test_servable(self, tags):
        assert serve.unsupported_reason(tags) is None


class TestLoadModelType:
    """``_load_model_type`` checks tags before loading (real function)."""

    @mock.patch("src.serving.app.load_feature_schema", return_value=None)
    @mock.patch("src.serving.app.mlflow")
    def test_tagged_model_not_loaded(self, mock_mlflow, _schema, monkeypatch):
        """Positive: a requires_context version is marked, never loaded."""
        monkeypatch.setattr(serve, "_unsupported", {})
        monkeypatch.setattr(serve, "_models", {})
        monkeypatch.setattr(serve, "_model_versions", {})
        version = mock.MagicMock(version="3", tags={"requires_context": "true"})
        client = mock_mlflow.MlflowClient.return_value
        client.get_model_version_by_alias.return_value = version

        serve._load_model_type("xgboost")

        assert "sequence model" in serve._unsupported["xgboost"]
        mock_mlflow.pyfunc.load_model.assert_not_called()

    @mock.patch("src.serving.app.load_feature_schema", return_value=None)
    @mock.patch("src.serving.app.mlflow")
    def test_plain_model_loaded(self, mock_mlflow, _schema, monkeypatch):
        """Negative: an untagged tabular model loads normally."""
        monkeypatch.setattr(serve, "_unsupported", {})
        monkeypatch.setattr(serve, "_models", {})
        monkeypatch.setattr(serve, "_model_versions", {})
        monkeypatch.setattr(serve, "_feature_schemas", {})
        version = mock.MagicMock(version="2", tags={}, run_id="r1")
        client = mock_mlflow.MlflowClient.return_value
        client.get_model_version_by_alias.return_value = version

        serve._load_model_type("xgboost")

        assert serve._model_versions["xgboost"] == "2"
        mock_mlflow.pyfunc.load_model.assert_called_once_with(
            "models:/xgboost@champion"
        )


class TestAdminReload:
    """``POST /admin/reload`` drops the caches and reloads the default type."""

    def test_reload_clears_and_reloads(self, client):
        """Positive: every cache is cleared, the default type is reloaded."""
        serve._models["lightgbm"] = mock.MagicMock()
        serve._model_versions["lightgbm"] = "2"
        serve._unsupported["tft"] = "sequence"
        serve._feature_schemas["lightgbm"] = None

        def load(model_type):
            serve._models[model_type] = mock.MagicMock()
            serve._model_versions[model_type] = "9"

        serve._load_model_type.side_effect = load
        response = client.post("/admin/reload")

        assert response.status_code == 200
        serve._load_model_type.assert_called_with(DEFAULT)
        assert serve._model_versions == {DEFAULT: "9"}
        assert serve._unsupported == {} and serve._feature_schemas == {}
        assert response.json()["models"][DEFAULT] == {"loaded": True, "version": "9"}

    def test_reload_failure_reports_degraded(self, client):
        """Negative: a failed reload leaves the API degraded, not crashed."""
        serve._models[DEFAULT] = mock.MagicMock()
        response = client.post("/admin/reload")
        assert response.status_code == 200
        assert response.json()["status"] == "degraded"
