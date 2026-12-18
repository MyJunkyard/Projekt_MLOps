"""Unit tests for serving/app.py — /health, /predict, /forecast, /admin/reload.

Each test builds the app with ``create_app(cfg, loader=registry)``: the
``registry`` stand-in answers model loads (a ``ServedModel`` or an error per
model type), so no MLflow call or retry sleep happens. The ``/forecast`` tests
run the real forecast path on the synthetic store of ``_synthetic.py`` with a
linear stand-in model.
"""

import importlib
import threading
import time
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import src.serving.app as serve
from src.common import retry
from src.common.schema import ColumnRole, ColumnSpec, FeatureSchema
from src.serving.app import ModelCache, create_app
from src.serving.forecast import forecast_snapshot, read_forecast_log
from src.serving.inputs import build_archive_snapshot
from src.serving.registry import ModelDependencyError, ServedModel
from src.serving.snapshots import load_snapshot, save_snapshot
from src.tracking.runs import RunConfigError
from tests.unit.serving._synthetic import D, served_model, serving_config

DEFAULT = "xgboost"


class _Registry:
    """Stand-in for ``load_served_model``: per type a model or an error."""

    def __init__(self) -> None:
        self.models: dict[str, object] = {}
        self.calls: list[str] = []

    def __call__(self, cfg, model_type):
        self.calls.append(model_type)
        answer = self.models.get(model_type, ConnectionError("registry down"))
        if isinstance(answer, Exception):
            raise answer
        return answer


#: The current test's app config and registry (set by the fixtures below).
_state: dict[str, object] = {}


def _cfg():
    """The config the current test's app was built with."""
    return _state["cfg"]


def _install(answer, model_type: str = DEFAULT) -> None:
    """What the registry answers for ``model_type`` (a model or an error)."""
    _state["registry"].models[model_type] = answer


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    """Retries never sleep in tests."""
    monkeypatch.setattr(retry.time, "sleep", lambda _s: None)


@pytest.fixture
def serving_cfg(sample_config):
    """The test config the app is built with; tests may mutate it freely."""
    sample_config.serving.default_model_type = DEFAULT
    sample_config.mlflow.supported_model_types = [DEFAULT]
    sample_config.serving.validation.ranges = {}
    sample_config.serving.validation.max_rows = 1000
    return sample_config


@pytest.fixture
def app_cfg(serving_cfg):
    return serving_cfg


@pytest.fixture
def registry(app_cfg):
    registry = _Registry()
    _state.update(cfg=app_cfg, registry=registry)
    yield registry
    _state.clear()


@pytest.fixture
def client(app_cfg, registry):
    """TestClient of a fresh app (lifespan not run: nothing loads eagerly)."""
    return TestClient(create_app(app_cfg, loader=registry))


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


def _served(
    cfg,
    schema,
    *,
    model=None,
    version="1",
    strategy="single_step",
    tags=None,
) -> ServedModel:
    run_cfg = cfg.model_copy(
        update={"temporal": cfg.temporal.model_copy(update={"strategy": strategy})}
    )
    return ServedModel(
        model_type=DEFAULT,
        version=version,
        run_id="run-1",
        model=model if model is not None else mock.MagicMock(),
        run_cfg=run_cfg,
        schema=schema,
        feature_cols=schema.feature_names(),
        tags=tags or {},
    )


class TestHealth:
    def test_health_degraded_when_no_model(self, client):
        """Negative: no model loaded -> degraded, per-model status."""
        body = client.get("/health").json()
        assert body["status"] == "degraded"
        assert body["models"][DEFAULT] == {"loaded": False, "version": None}

    def test_health_ok_with_endpoint_status(self, client, prediction_schema):
        """Positive: a loaded model lists its version and both endpoints."""
        _install(_served(_cfg(), prediction_schema, version="7"))
        body = client.get("/health").json()
        assert body["status"] == "ok"
        assert body["models"][DEFAULT] == {
            "loaded": True,
            "version": "7",
            "run_id": "run-1",
            "strategy": "single_step",
            "predict": "servable",
            "forecast": "servable",
        }

    def test_direct_champion_is_forecast_only(self, client, prediction_schema):
        """Positive: a multi-output champion is servable by /forecast only."""
        _install(_served(_cfg(), prediction_schema, strategy="direct"))
        status = client.get("/health").json()["models"][DEFAULT]
        assert "use POST /forecast" in status["predict"]
        assert status["forecast"] == "servable"

    def test_load_error_is_reported(self, client):
        """Negative: an unloadable champion shows why, not a crash."""
        _install(ValueError("logged config does not validate — retrain"))
        status = client.get("/health").json()["models"][DEFAULT]
        assert status["loaded"] is False
        assert "retrain" in status["error"]


class TestPredict:
    def test_predict_returns_predictions(self, client, prediction_schema):
        """Positive: /predict returns predictions in schema column order."""
        model = mock.MagicMock()
        model.predict.return_value = np.array([10.0, 20.0, 30.0])
        _install(_served(_cfg(), prediction_schema, model=model))
        _cfg().serving.validation.ranges["hour"] = (0, 23)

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
        """Negative: requests need every feature of the run's schema."""
        served = _served(_cfg(), prediction_schema)
        _install(served)
        resp = client.post("/predict", json={"features": [{"hour": 1}]})
        assert resp.status_code == 422
        assert "missing" in resp.json()["detail"]
        served.model.predict.assert_not_called()

    def test_predict_nan_returns_422(self, client, prediction_schema):
        """Negative: non-finite values are rejected."""
        _install(_served(_cfg(), prediction_schema))
        response = client.post(
            "/predict",
            content='{"features": [{"hour": NaN, "is_holiday": 0}]}',
            headers={"content-type": "application/json"},
        )
        assert response.status_code == 422

    def test_predict_oversized_batch_returns_422(self, client, prediction_schema):
        """Negative: more rows than serving.validation.max_rows."""
        _install(_served(_cfg(), prediction_schema))
        _cfg().serving.validation.max_rows = 1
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
        _install(_served(_cfg(), prediction_schema))
        _cfg().serving.validation.ranges["hour"] = (0, 23)
        resp = client.post(
            "/predict", json={"features": [{"hour": 24, "is_holiday": 0}]}
        )
        assert resp.status_code == 422
        assert "outside" in resp.json()["detail"]

    def test_predict_503_when_no_model(self, client):
        """Negative: model could not be loaded -> 503."""
        resp = client.post("/predict", json={"features": [{"hour": 1}]})
        assert resp.status_code == 503
        assert "not available" in resp.json()["detail"]

    def test_predict_503_names_the_load_error(self, client):
        """Negative: a permanent load error is passed on."""
        _install(ValueError("run r1 has no feature schema artifact"))
        resp = client.post("/predict", json={"features": [{"hour": 1}]})
        assert resp.status_code == 503
        assert "no feature schema" in resp.json()["detail"]

    def test_unknown_model_type_returns_400(self, client):
        """Negative: a type outside mlflow.supported_model_types."""
        resp = client.post(
            "/predict", json={"features": [{"hour": 1}], "model_type": "nope"}
        )
        assert resp.status_code == 400


class TestPredictRefusals:
    """/predict refuses multi-output and sequence champions with the reason."""

    @pytest.mark.parametrize(
        ("strategy", "tags"),
        [("direct", {}), ("single_step", {"output_horizon": "24"})],
    )
    def test_multi_output_points_to_forecast(
        self, client, prediction_schema, strategy, tags
    ):
        _install(_served(_cfg(), prediction_schema, strategy=strategy, tags=tags))
        resp = client.post("/predict", json={"features": [{"hour": 1}]})
        assert resp.status_code == 400
        assert "use POST /forecast" in resp.json()["detail"]

    @pytest.mark.parametrize(
        ("strategy", "tags"),
        [("native", {}), ("single_step", {"requires_context": "true"})],
    )
    def test_sequence_model(self, client, prediction_schema, strategy, tags):
        _install(_served(_cfg(), prediction_schema, strategy=strategy, tags=tags))
        resp = client.post("/predict", json={"features": [{"hour": 1}]})
        assert resp.status_code == 400
        detail = resp.json()["detail"]
        assert "sequence model" in detail
        assert "use POST /forecast" in detail

    def test_missing_extra_is_503_naming_it(self, client, serving_cfg):
        """Negative: a sequence champion without the deep extra."""
        serving_cfg.mlflow.supported_model_types = [DEFAULT, "lstm"]
        _install(
            ModelDependencyError("lstm needs packages ... EXTRAS=models,deep"), "lstm"
        )
        resp = client.post(
            "/predict", json={"features": [{"hour": 1}], "model_type": "lstm"}
        )
        assert resp.status_code == 503
        assert "EXTRAS=models,deep" in resp.json()["detail"]


class TestModelCache:
    """``ModelCache``: caching, permanent errors, retries, thread safety."""

    @pytest.fixture
    def cache(self, serving_cfg, registry):
        return ModelCache(serving_cfg, registry)

    def test_loaded_model_is_cached(
        self, cache, registry, serving_cfg, prediction_schema
    ):
        """Positive: one load, then the cache answers."""
        served = _served(serving_cfg, prediction_schema)
        _install(served)
        assert cache.get(DEFAULT) is served
        assert cache.get(DEFAULT) is served
        assert registry.calls == [DEFAULT]

    @pytest.mark.parametrize(
        "error",
        [
            RunConfigError("retrain"),
            ValueError("no feature schema"),
            ModelDependencyError("install the deep extra"),
        ],
    )
    def test_permanent_error_is_not_retried(self, cache, registry, error):
        """Negative: an unusable run is recorded once, not retried."""
        _install(error)
        assert cache.get(DEFAULT) is None
        assert cache.get(DEFAULT) is None
        assert registry.calls == [DEFAULT]
        assert cache.error(DEFAULT) == str(error)

    def test_startup_load_retries_a_starting_registry(
        self, cache, registry, serving_cfg, prediction_schema
    ):
        """Positive: the startup load retries until the registry answers."""
        served = _served(serving_cfg, prediction_schema)
        answers = iter([ConnectionError("starting"), served])

        def flaky(cfg, model_type):
            registry.calls.append(model_type)
            answer = next(answers)
            if isinstance(answer, Exception):
                raise answer
            return answer

        ModelCache(serving_cfg, flaky).load(DEFAULT, serve.STARTUP_LOAD_ATTEMPTS)
        assert registry.calls == [DEFAULT, DEFAULT]

    def test_request_load_makes_one_attempt(self, cache, registry):
        """Negative: a request never waits through retries for a down registry."""
        assert cache.get(DEFAULT) is None
        assert registry.calls == [DEFAULT]
        assert cache.error(DEFAULT) is None  # not permanent: the next request retries
        assert cache.get(DEFAULT) is None
        assert registry.calls == [DEFAULT, DEFAULT]

    def test_reload_keeps_serving_during_the_swap(
        self, serving_cfg, prediction_schema
    ):
        """Edge: requests during a reload always get a model, never a gap."""
        old = _served(serving_cfg, prediction_schema, version="1")
        new = _served(serving_cfg, prediction_schema, version="2")
        reloading = threading.Event()

        def slow(cfg, model_type):
            if reloading.is_set():
                time.sleep(0.2)
                return new
            return old

        cache = ModelCache(serving_cfg, slow)
        assert cache.get(DEFAULT) is old
        seen: list[object] = []
        stop = threading.Event()

        def read():
            while not stop.is_set():
                seen.append(cache.get(DEFAULT))

        reader = threading.Thread(target=read)
        reader.start()
        reloading.set()
        cache.reload(DEFAULT)
        stop.set()
        reader.join()
        assert None not in seen
        assert cache.get(DEFAULT) is new


class TestHealthDuringOutage:
    """``/health`` stays fast when the registry is down."""

    def test_one_attempt_per_call(self, client, registry):
        """Negative: no retry loop (and no sleep) inside a request."""
        assert client.get("/health").json()["status"] == "degraded"
        assert registry.calls == [DEFAULT]


class TestAppFactory:
    """The app is built by ``create_app``; importing the module reads no config."""

    def test_import_reads_no_config(self):
        """Negative: re-importing the module never calls load_config."""
        with mock.patch("src.config.load_config", side_effect=AssertionError):
            importlib.reload(serve)
        assert not hasattr(serve, "app")

    def test_factory_loads_the_config_when_none_given(self, serving_cfg):
        """Positive: ``create_app()`` reads the active config."""
        with mock.patch.object(serve, "load_config", return_value=serving_cfg) as load:
            app = create_app()
        load.assert_called_once_with()
        assert app.state.cfg is serving_cfg

    def test_lifespan_loads_the_default_type_with_retries(
        self, serving_cfg, prediction_schema
    ):
        """Positive: startup retries; the first request finds the model cached."""
        served = _served(serving_cfg, prediction_schema, version="5")
        answers = iter([ConnectionError("starting"), served])
        calls = []

        def flaky(cfg, model_type):
            calls.append(model_type)
            answer = next(answers)
            if isinstance(answer, Exception):
                raise answer
            return answer

        with (
            mock.patch("src.serving.app.connect") as connect,
            TestClient(create_app(serving_cfg, loader=flaky)) as client,
        ):
            body = client.get("/health").json()
        connect.assert_called_once_with(serving_cfg.mlflow)
        assert calls == [DEFAULT, DEFAULT]
        assert body["models"][DEFAULT]["version"] == "5"


class TestAdminReload:
    """``POST /admin/reload`` reloads the default type into a fresh cache."""

    def test_reload_replaces_the_models(
        self, client, registry, serving_cfg, prediction_schema
    ):
        """Positive: the new champion is served, other types' errors cleared."""
        serving_cfg.mlflow.supported_model_types = [DEFAULT, "catboost"]
        _install(_served(serving_cfg, prediction_schema, version="2"))
        _install(ValueError("retrain"), "catboost")
        client.get("/health")
        client.post(
            "/predict", json={"features": [{"hour": 1}], "model_type": "catboost"}
        )
        _install(_served(serving_cfg, prediction_schema, version="9"))

        response = client.post("/admin/reload")

        assert response.status_code == 200
        models = response.json()["models"]
        assert models[DEFAULT]["version"] == "9"
        assert models["catboost"] == {"loaded": False, "version": None}

    def test_reload_failure_reports_degraded(
        self, client, registry, serving_cfg, prediction_schema
    ):
        """Negative: a failed reload leaves the API degraded, not crashed."""
        _install(_served(serving_cfg, prediction_schema))
        client.get("/health")
        registry.models.clear()
        response = client.post("/admin/reload")
        assert response.status_code == 200
        assert response.json()["status"] == "degraded"


class TestForecast:
    """``POST /forecast`` on a saved snapshot, through the real forecast path."""

    @pytest.fixture
    def forecast_cfg(self, tmp_path, raw_store):
        cfg = serving_config(tmp_path)
        cfg.serving.default_model_type = DEFAULT
        cfg.mlflow.supported_model_types = [DEFAULT]
        return cfg

    @pytest.fixture
    def app_cfg(self, forecast_cfg):
        return forecast_cfg

    @pytest.fixture
    def archived(self, forecast_cfg, tmp_path):
        """A shared model and the archive snapshot of ``D``."""
        served = served_model(tmp_path)
        snapshot = build_archive_snapshot(forecast_cfg, served.run_cfg, D)
        save_snapshot(snapshot, forecast_cfg.serving.forecast.inputs_dir, DEFAULT)
        return served, snapshot

    def test_forecast_from_the_snapshot(self, client, forecast_cfg, archived):
        """Positive: the response is the forecast path's result, and it is logged."""
        served, _ = archived
        _install(served)
        resp = client.post("/forecast", json={"delivery_date": str(D.date())})

        assert resp.status_code == 200
        body = resp.json()
        expected = forecast_snapshot(
            forecast_cfg,
            served,
            load_snapshot(
                forecast_cfg.serving.forecast.inputs_dir, "archive", DEFAULT, D
            ),
        )
        assert body["delivery_date"] == str(D.date())
        assert (body["model_type"], body["model_version"]) == (DEFAULT, "7")
        assert body["strategy"] == "shared"
        assert body["inputs"]["builder"] == "archive"
        assert body["inputs"]["stale_hours"] == {}
        assert [p["slot"] for p in body["points"]] == list(range(24))
        np.testing.assert_allclose(
            [p["price_eur_mwh"] for p in body["points"]],
            expected.points["price_eur_mwh"],
        )
        assert pd.Timestamp(body["points"][0]["timestamp_utc"]) == pd.Timestamp(
            "2024-02-14 23:00Z"
        )
        log = read_forecast_log(
            forecast_cfg.serving.forecast.log_dir, pd.Timestamp("2024-02-15")
        )
        assert len(log) == 24

    def test_direct_model_is_served(self, client, forecast_cfg, tmp_path, archived):
        """Positive: the multi-output strategy /predict refuses."""
        _install(served_model(tmp_path, strategy="direct"))
        resp = client.post("/forecast", json={"delivery_date": str(D.date())})
        assert resp.status_code == 200
        assert resp.json()["strategy"] == "direct"
        assert len(resp.json()["points"]) == 24

    def test_sequence_model_is_served(self, client, forecast_cfg, tmp_path, raw_store):
        """Positive: an LSTM from its own snapshot, equal to the forecast path."""
        forecast_cfg.mlflow.supported_model_types = [DEFAULT, "lstm"]
        served = served_model(tmp_path, strategy="native")
        snapshot = build_archive_snapshot(
            forecast_cfg, served.run_cfg, D, served.context_hours
        )
        inputs_dir = forecast_cfg.serving.forecast.inputs_dir
        save_snapshot(snapshot, inputs_dir, "lstm")
        _install(served, "lstm")
        resp = client.post(
            "/forecast", json={"delivery_date": str(D.date()), "model_type": "lstm"}
        )
        assert resp.status_code == 200
        body = resp.json()
        assert (body["model_type"], body["strategy"]) == ("lstm", "native")
        expected = forecast_snapshot(
            forecast_cfg, served, load_snapshot(inputs_dir, "archive", "lstm", D)
        )
        np.testing.assert_allclose(
            [p["price_eur_mwh"] for p in body["points"]],
            expected.points["price_eur_mwh"],
        )

    def test_sequence_model_needs_its_window(self, client, forecast_cfg, tmp_path):
        """Negative: a snapshot without the encoder days is 503, not a price."""
        forecast_cfg.mlflow.supported_model_types = [DEFAULT, "lstm"]
        served = served_model(tmp_path, strategy="native")
        snapshot = build_archive_snapshot(forecast_cfg, served.run_cfg, D)
        save_snapshot(snapshot, forecast_cfg.serving.forecast.inputs_dir, "lstm")
        _install(served, "lstm")
        resp = client.post(
            "/forecast", json={"delivery_date": str(D.date()), "model_type": "lstm"}
        )
        assert resp.status_code == 503
        assert "--model-type lstm" in resp.json()["detail"]

    def test_default_date_is_tomorrow(self, client, forecast_cfg, archived):
        """Positive: no date -> the next delivery day."""
        _install(archived[0])
        with mock.patch.object(serve, "tomorrow", return_value=D):
            resp = client.post("/forecast", json={})
        assert resp.status_code == 200
        assert resp.json()["delivery_date"] == str(D.date())

    def test_after_tomorrow_is_422(self, client, forecast_cfg, archived):
        """Negative: the information set of a later day does not exist yet."""
        _install(archived[0])
        with mock.patch.object(serve, "tomorrow", return_value=D):
            resp = client.post("/forecast", json={"delivery_date": "2024-02-16"})
        assert resp.status_code == 422
        assert "after tomorrow" in resp.json()["detail"]

    def test_no_snapshot_is_503_with_the_command(self, client, forecast_cfg, archived):
        """Negative: a day without a snapshot names the command that builds it."""
        _install(archived[0])
        resp = client.post("/forecast", json={"delivery_date": "2024-02-14"})
        assert resp.status_code == 503
        assert (
            f"python -m src forecast --date 2024-02-14 --model-type {DEFAULT}"
            in resp.json()["detail"]
        )

    def test_another_types_snapshot_is_not_used(self, client, forecast_cfg, archived):
        """Negative: a snapshot built for another model type does not count."""
        served, snapshot = archived
        _install(served)
        inputs_dir = Path(forecast_cfg.serving.forecast.inputs_dir)
        (inputs_dir / "archive" / DEFAULT).rename(inputs_dir / "archive" / "other")
        resp = client.post("/forecast", json={"delivery_date": str(D.date())})
        assert resp.status_code == 503
        assert f"snapshot of {DEFAULT}" in resp.json()["detail"]

    def test_requested_builder_only(self, client, forecast_cfg, archived):
        """Negative: inputs=live does not fall back to the archive snapshot."""
        _install(archived[0])
        resp = client.post(
            "/forecast", json={"delivery_date": str(D.date()), "inputs": "live"}
        )
        assert resp.status_code == 503
        assert "No live input snapshot" in resp.json()["detail"]

    def test_missing_inputs_is_503_naming_the_series(
        self, client, forecast_cfg, archived
    ):
        """Negative: a series late beyond max_stale_hours is named."""
        served, snapshot = archived
        _install(served)
        late = snapshot.raw["timestamp"] >= pd.Timestamp("2024-02-13 23:00Z")
        snapshot.raw.loc[late, "load_mw"] = np.nan  # ~10 h before its cutoff
        save_snapshot(snapshot, forecast_cfg.serving.forecast.inputs_dir, DEFAULT)
        resp = client.post("/forecast", json={"delivery_date": str(D.date())})
        assert resp.status_code == 503
        assert "load_mw" in resp.json()["detail"]

    def test_daily_model_is_400(self, client, forecast_cfg, archived):
        """Negative: /forecast serves hourly models only."""
        served = archived[0]
        run_cfg = served.run_cfg.model_copy(
            update={
                "temporal": served.run_cfg.temporal.model_copy(
                    update={"resolution": "daily"}
                )
            }
        )
        _install(
            ServedModel(**{**served.__dict__, "run_cfg": run_cfg})  # type: ignore[arg-type]
        )
        resp = client.post("/forecast", json={"delivery_date": str(D.date())})
        assert resp.status_code == 400
        assert "hourly" in resp.json()["detail"]

    def test_unknown_field_is_422(self, client, forecast_cfg):
        """Negative: a misspelt field is rejected, not ignored."""
        resp = client.post("/forecast", json={"date": str(D.date())})
        assert resp.status_code == 422
