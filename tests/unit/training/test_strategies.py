"""Strategy runners in ``training.main``.

Uses the realistic ``sample_superset_frame`` (hourly, one gap, real schema
families) and patches MLflow logging. Covers the ``native`` runner with a fake
natively multi-horizon sequence model, the strategy/model mismatch guards,
and the multi-step baselines.
"""

from unittest import mock

import numpy as np
import pytest

from src.common.selection import drop_selected_nan_rows
from src.config.models import PipelineConfig
from src.training import main as train_mod
from src.training.loader import FitOptions, build_horizon_bundle

FEATURES = ["hour", "day_of_week", "warsaw__temperature_2m", "lag_1h", "lag_24h"]


class FakeNative:
    """Minimal natively multi-horizon sequence model (SequenceForecaster)."""

    requires_context = True
    native_horizon = True

    def __init__(self) -> None:
        self.max_prediction_length = None
        self.fit_kwargs: dict = {}

    def fit(self, X, y, **kwargs):
        self.fit_kwargs = kwargs
        self.training_history_ = [{"iteration": 1, "loss": 1.0, "val_loss": 1.1}]
        return self

    def predict(self, X, *, timestamps=None, history=None, y=None, mode="step1"):
        if history is None:
            raise ValueError("needs history")
        base = np.asarray(X["lag_1h"], dtype=float)
        if mode == "step1":
            return base
        return np.repeat(base[:, None], self.max_prediction_length, axis=1)


def _cfg(strategy="native", horizon=6, model_type="tft"):
    return PipelineConfig.model_validate(
        {
            "data": {
                "target_col": "price_eur_mwh",
                "train_end": "2024-01-12",
                "val_end": "2024-01-20",
            },
            "temporal": {"strategy": strategy, "horizon": horizon},
            "model": {
                "type": "src.training.wrappers.tft.TFTRegressor",
                "model_type": model_type,
            },
            "evaluation": {
                "metrics": ["mae", "rmse"],
                "run_analysis_after_train": False,
            },
        }
    )


def _bundle(cfg, sample_superset_frame):
    frame, schema = sample_superset_frame
    clean = drop_selected_nan_rows(frame, FEATURES, cfg.data.target_col)
    return build_horizon_bundle(frame, clean, FEATURES, schema.subset(FEATURES), cfg)


class TestMainNative:
    """``native``: the model decodes all H steps; pipeline scores each."""

    @mock.patch("src.training.main.log_to_mlflow", return_value="run-native")
    @mock.patch("src.training.main.load_model")
    def test_native_runs_and_scores_every_step(
        self, mock_load_model, mock_log, sample_superset_frame
    ):
        """Positive: per-step metrics, long predictions, context tags."""
        cfg = _cfg()
        model = FakeNative()
        mock_load_model.return_value = (model, FitOptions())
        bundle = _bundle(cfg, sample_superset_frame)

        outcome = train_mod._run_native(cfg, bundle, naive_period=24)

        assert outcome.run_id == "run-native"
        assert model.max_prediction_length == 6  # set from temporal.horizon
        assert {"mae_h1", "mae_h6", "mae_h_mean"} <= set(outcome.metrics)
        kwargs = mock_log.call_args.kwargs
        assert kwargs["model_tags"] == {
            "requires_context": "true",
            "output_horizon": "6",
        }
        preds = kwargs["predictions"]
        assert set(preds["horizon_step"]) == set(range(1, 7))
        assert len(preds) == 6 * len(bundle.X[1])
        assert kwargs["training_history"][0]["val_loss"] == 1.1
        # known-future vs observed availability reaches the model
        availability = model.fit_kwargs["feature_availability"]
        assert availability["hour"] == "known_future"
        assert availability["lag_1h"] == "observed"

    @mock.patch("src.training.main.load_model")
    def test_native_refuses_tabular_model(
        self, mock_load_model, sample_superset_frame
    ):
        """Negative: native needs a natively multi-horizon model."""
        from sklearn.dummy import DummyRegressor

        cfg = _cfg()
        mock_load_model.return_value = (DummyRegressor(), FitOptions())
        with pytest.raises(ValueError, match="natively multi-horizon"):
            train_mod._run_native(cfg, _bundle(cfg, sample_superset_frame), 24)


class TestStrategyModelMismatch:
    """Sequence models cannot run under direct/shared."""

    @pytest.mark.parametrize("strategy", ["direct", "shared"])
    @mock.patch("src.training.main.load_model")
    def test_sequence_model_rejected(
        self, mock_load_model, sample_superset_frame, strategy
    ):
        """Negative: a sequence model with direct/shared points to native."""
        cfg = _cfg(strategy=strategy, horizon=3)
        mock_load_model.return_value = (FakeNative(), FitOptions())
        runner = train_mod._STRATEGY_RUNNERS[strategy]
        with pytest.raises(ValueError, match="'native'"):
            runner(cfg, _bundle(cfg, sample_superset_frame), 24)

    def test_single_step_rejects_bundle(self, sample_superset_frame):
        """Negative: runner/loader shape mismatch is a clear TypeError."""
        cfg = _cfg(strategy="direct", horizon=3)
        with pytest.raises(TypeError, match="5-tuple"):
            train_mod._run_single_step(cfg, _bundle(cfg, sample_superset_frame), 24)


class TestDirectAndShared:
    """Tabular multi-step runners on the realistic frame."""

    @pytest.mark.parametrize("strategy", ["direct", "shared"])
    @mock.patch("src.training.main.log_to_mlflow", return_value="run-x")
    def test_runs_and_logs_one_primary_model(
        self, mock_log, sample_superset_frame, strategy
    ):
        """Positive: H-step metrics and the strategy's model/schema are logged.

        ``direct`` logs a DirectEnsemble; ``shared`` a schema with horizon_step.
        """
        from src.training.ensemble import DirectEnsemble

        cfg = _cfg(strategy=strategy, horizon=3, model_type="ridge")
        cfg.model.type = "sklearn.linear_model.Ridge"
        outcome = train_mod._STRATEGY_RUNNERS[strategy](
            cfg, _bundle(cfg, sample_superset_frame), 24
        )
        assert {"mae_h1", "mae_h3", "mae_h_mean"} <= set(outcome.metrics)
        model, _, _ = mock_log.call_args.args
        schema = mock_log.call_args.kwargs["feature_schema"]
        tags = mock_log.call_args.kwargs["model_tags"]
        if strategy == "direct":
            assert isinstance(model, DirectEnsemble) and model.horizon == 3
            assert "horizon_step" not in schema.feature_names()
            assert tags == {"output_horizon": "3"}  # multi-output: not servable
        else:
            assert "horizon_step" in schema.feature_names()
            assert tags is None  # one value per row: servable
        assert outcome.summary_metric == "mae_h_mean"


class TestBaselinesMultiStep:
    """Multi-step baselines forecast every step from the origin's past."""

    @mock.patch("src.training.main.log_to_mlflow", return_value="run-b")
    def test_baselines_log_long_predictions(self, mock_log, sample_superset_frame):
        """Positive: per-step keys, long predictions, persistence = y(t-1)."""
        cfg = _cfg(strategy="direct", horizon=6, model_type="xgboost")
        bundle = _bundle(cfg, sample_superset_frame)
        inputs = train_mod.BaselineInputs(
            origin_ts=bundle.origin_ts[1],
            target_by_ts=bundle.target_by_ts,
            Y_val=bundle.Y[1].to_numpy(dtype=float),
            y_train=bundle.Y[0]["y_h1"].to_numpy(dtype=float),
            step=bundle.step,
            multi_step=True,
            row_counts=bundle.row_counts,
        )

        results = train_mod._train_baselines(cfg, inputs, naive_period=24)

        assert {"mae_h1", "mae_h6", "mae_h_mean"} <= set(results["persistence"])
        persistence_call, seasonal_call = mock_log.call_args_list
        assert seasonal_call.args[0].season_length == 24
        preds = persistence_call.kwargs["predictions"]
        assert len(preds) == 6 * len(bundle.X[1])
        # Persistence: every step of an origin forecasts y(origin - 1h).
        lookup = bundle.target_by_ts
        for origin, group in preds.groupby("origin_timestamp"):
            expected = lookup.asof(origin - bundle.step)
            np.testing.assert_allclose(group["y_pred"], expected)


class TestRunName:
    """Run names derive from model_type + strategy."""

    @pytest.mark.parametrize(
        ("strategy", "expected"),
        [("single_step", "tft-single_step"), ("native", "tft-native-h6")],
    )
    def test_names(self, strategy, expected):
        assert train_mod._run_name(_cfg(strategy=strategy)) == expected



@pytest.mark.deep
class TestNativeWithRealTFT:
    """``native`` runner end-to-end with the real TFT (needs ``[deep]``)."""

    @mock.patch("src.training.main.log_to_mlflow", return_value="run-tft")
    @mock.patch("src.training.main.load_model")
    def test_real_tft_scores_every_step(
        self, mock_load_model, mock_log, sample_superset_frame
    ):
        """Positive: finite per-step metrics + context/horizon model tags."""
        pytest.importorskip("pytorch_forecasting")
        from src.training.wrappers.tft import TFTRegressor

        cfg = _cfg(horizon=4)
        model = TFTRegressor(
            max_encoder_length=48, hidden_size=4, attention_head_size=1,
            hidden_continuous_size=4, max_epochs=1, limit_train_batches=2,
        )
        mock_load_model.return_value = (model, FitOptions())

        outcome = train_mod._run_native(
            cfg, _bundle(cfg, sample_superset_frame), naive_period=24
        )

        assert model.horizon == 4
        assert np.isfinite([outcome.metrics[f"mae_h{h}"] for h in (1, 4)]).all()
        assert mock_log.call_args.kwargs["model_tags"]["output_horizon"] == "4"
