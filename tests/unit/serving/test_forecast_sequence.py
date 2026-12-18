"""Serving real (tiny) LSTM and TFT models: parity and concurrent requests.

Needs the ``deep`` extra. The models are trained for one epoch on the
synthetic history, so the numbers mean nothing; what matters is that the
served forecast equals evaluate's and that parallel requests (the API's
thread pool) give the sequential results.
"""

from concurrent.futures import ThreadPoolExecutor

import cloudpickle
import numpy as np
import pandas as pd
import pytest

from src.modeling.bundle import build_horizon_bundle
from src.modeling.sequence import build_sequence_samples
from src.serving.coverage import Coverage
from src.serving.forecast import forecast_day
from src.serving.inputs import build_archive_snapshot
from src.serving.registry import ServedModel
from tests.unit.serving._synthetic import D, full_features, served_model

pytestmark = pytest.mark.deep

NO_STALE = Coverage(stale_hours={}, behind_hours={})
ENCODER = 48


def _tiny(kind: str):
    if kind == "lstm":
        from src.training.wrappers.lstm import LSTMRegressor

        return LSTMRegressor(
            hidden_size=8, num_layers=1, sequence_length=ENCODER, max_epochs=1
        )
    from src.training.wrappers.tft import TFTRegressor

    return TFTRegressor(
        max_encoder_length=ENCODER,
        hidden_size=4,
        attention_head_size=1,
        hidden_continuous_size=4,
        max_epochs=1,
        limit_train_batches=2,
    )


@pytest.fixture(params=["lstm", "tft"])
def served(request, tmp_path, raw_store) -> tuple[ServedModel, pd.DataFrame]:
    """A trained, pickled and prepared sequence model + the full features."""
    pytest.importorskip("torch")
    pytest.importorskip("lightning")
    if request.param == "tft":
        pytest.importorskip("pytorch_forecasting")
    stand_in = served_model(tmp_path, "native", encoder_length=ENCODER)
    frame, _ = full_features(stand_in.run_cfg)
    bundle = build_horizon_bundle(
        frame, stand_in.base_cols, stand_in.schema, stand_in.run_cfg
    )
    target = stand_in.run_cfg.data.target_col
    model = _tiny(request.param).fit(
        build_sequence_samples(bundle, 0, ENCODER, target),
        build_sequence_samples(bundle, 1, ENCODER, target),
    )
    model = cloudpickle.loads(cloudpickle.dumps(model))  # as loaded from MLflow
    model.prepare()
    served = ServedModel(
        **{**stand_in.__dict__, "model": model, "model_type": request.param}
    )
    return served, frame


def _evaluate(served: ServedModel, frame: pd.DataFrame) -> np.ndarray:
    bundle = build_horizon_bundle(
        frame, served.base_cols, served.schema, served.run_cfg
    )
    samples = build_sequence_samples(bundle, 2, ENCODER, served.run_cfg.data.target_col)
    position = pd.DatetimeIndex(bundle.parts[2].origin_dates).get_loc(D)
    return served.model.predict(samples)[position]


def _forecast(served: ServedModel, snapshot) -> np.ndarray:
    points = forecast_day(served, snapshot, NO_STALE).points
    return points.sort_values("timestamp_utc")["price_eur_mwh"].to_numpy()


def test_archive_forecast_equals_evaluation(served):
    """Positive: within float32 batching noise of evaluate's forecast."""
    model, frame = served
    snapshot = build_archive_snapshot(model.run_cfg, model.run_cfg, D, 48)
    np.testing.assert_allclose(
        _forecast(model, snapshot), _evaluate(model, frame), atol=1e-3
    )


def test_parallel_requests_give_the_sequential_result(served):
    """Positive: eight threads at once, eight identical forecasts."""
    model, _ = served
    snapshot = build_archive_snapshot(model.run_cfg, model.run_cfg, D, 48)
    expected = _forecast(model, snapshot)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: _forecast(model, snapshot), range(8)))
    for result in results:
        np.testing.assert_allclose(result, expected, atol=1e-9)
