"""Strategy runners in ``training.main``.

Uses the day-ahead ``sample_superset_frame`` (25 delivery days, one gap, real
schema) and patches MLflow logging. Covers the tabular multi-step runners,
the strategy/model mismatch guards and the multi-step baselines.
"""

from unittest import mock

import numpy as np
import pandas as pd
import pytest

from src.config.models import PipelineConfig
from src.modeling.bundle import build_horizon_bundle
from src.training import main as train_mod
from src.training.loader import FitOptions
from src.workflows import train as train_workflow
from tests.fakes.tracker import FakeTracker

FEATURES = [
    "hour",
    "day_of_week",
    "warsaw__temperature_2m_recent_0h",
    "price_eur_mwh_seasonal_fresh",
    "price_eur_mwh_seasonal_week",
]


class FakeSequence:
    """Minimal sequence model (needs history at predict time)."""

    requires_context = True
    native_horizon = True

    def fit(self, X, y, **kwargs):
        return self


def _cfg(strategy="direct", horizon=48, model_type="ridge"):
    return PipelineConfig.model_validate(
        {
            "data": {
                "target_col": "price_eur_mwh",
                "train_end": "2024-01-14",
                "val_end": "2024-01-20",
            },
            "temporal": {"strategy": strategy, "horizon": horizon},
            "model": {
                "type": "sklearn.linear_model.Ridge",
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
    return build_horizon_bundle(frame, FEATURES, schema.subset(FEATURES), cfg)


class FakeNative:
    """Natively multi-horizon sequence model: forecasts the last encoder price."""

    requires_context = True
    native_horizon = True
    encoder_length = 24

    def fit(self, train, val=None):
        self.train, self.val = train, val
        self.training_history_ = [{"iteration": 1, "loss": 1.0, "val_loss": 1.1}]
        return self

    def predict(self, samples):
        last = samples.encoder_y[:, -1]
        return np.repeat(last[:, None], samples.horizon, axis=1)


class TestMainNative:
    """``native``: the model decodes all H steps; pipeline scores each."""

    @mock.patch("src.training.main.log_training_run", return_value="run-native")
    @mock.patch("src.training.main.load_model")
    def test_native_runs_and_scores_every_step(
        self, mock_load_model, mock_log, sample_superset_frame
    ):
        """Positive: per-origin samples, per-step metrics, context tags."""
        cfg = _cfg(strategy="native", horizon=48, model_type="tft")
        model = FakeNative()
        mock_load_model.return_value = (model, FitOptions())
        bundle = _bundle(cfg, sample_superset_frame)

        outcome = train_mod._run_native(
            cfg, bundle, naive_period=7, tracker=FakeTracker()
        )

        assert outcome.run_id == "run-native"
        assert len(model.train) == len(bundle.parts[0])
        assert model.train.encoder.shape[1:] == (24, len(FEATURES))
        assert model.val.decoder.shape[1] == 48
        assert {"mae_h1", "mae_h48", "mae_h_mean"} <= set(outcome.metrics)
        record = mock_log.call_args.args[2]
        assert record.candidate is True
        assert record.model_tags == {
            "requires_context": "true",
            "output_horizon": "48",
        }
        assert len(record.predictions) == 48 * len(bundle.parts[1])
        assert record.training_history[0]["val_loss"] == 1.1

    @mock.patch("src.training.main.load_model")
    def test_native_refuses_tabular_model(
        self, mock_load_model, sample_superset_frame
    ):
        """Negative: native needs a natively multi-horizon model."""
        from sklearn.dummy import DummyRegressor

        cfg = _cfg(strategy="native", horizon=24)
        mock_load_model.return_value = (DummyRegressor(), FitOptions())
        with pytest.raises(ValueError, match="natively multi-horizon"):
            train_mod._run_native(
                cfg, _bundle(cfg, sample_superset_frame), 7, tracker=FakeTracker()
            )


class TestStrategyModelMismatch:
    """Sequence models cannot run under the tabular strategies."""

    @pytest.mark.parametrize("strategy", ["direct", "shared"])
    @mock.patch("src.training.main.load_model")
    def test_sequence_model_rejected(
        self, mock_load_model, sample_superset_frame, strategy
    ):
        """Negative: a sequence model with direct/shared points to native."""
        cfg = _cfg(strategy=strategy, horizon=24)
        mock_load_model.return_value = (FakeSequence(), FitOptions())
        runner = train_mod._STRATEGY_RUNNERS[strategy]
        with pytest.raises(ValueError, match="'native'"):
            runner(cfg, _bundle(cfg, sample_superset_frame), 7, FakeTracker())

    def test_single_step_rejects_bundle(self, sample_superset_frame):
        """Negative: runner/loader shape mismatch is a clear TypeError."""
        cfg = _cfg(strategy="direct", horizon=24)
        with pytest.raises(TypeError, match="5-tuple"):
            train_mod._run_single_step(
                cfg, _bundle(cfg, sample_superset_frame), 7, tracker=FakeTracker()
            )


class TestDirectAndShared:
    """Tabular multi-step runners on the realistic frame."""

    @pytest.mark.parametrize("strategy", ["direct", "shared"])
    @mock.patch("src.training.main.log_training_run", return_value="run-x")
    def test_runs_and_logs_one_primary_model(
        self, mock_log, sample_superset_frame, strategy
    ):
        """Positive: H-step metrics and the strategy's model/schema are logged.

        ``direct`` logs a DirectEnsemble; ``shared`` a schema with horizon_step.
        """
        from src.training.ensemble import DirectEnsemble

        cfg = _cfg(strategy=strategy, horizon=48)
        bundle = _bundle(cfg, sample_superset_frame)
        outcome = train_mod._STRATEGY_RUNNERS[strategy](
            cfg, bundle, 7, tracker=FakeTracker()
        )
        assert {"mae_h1", "mae_h48", "mae_h_mean"} <= set(outcome.metrics)
        record = mock_log.call_args.args[2]
        model, schema, tags = record.model, record.feature_schema, record.model_tags
        if strategy == "direct":
            assert isinstance(model, DirectEnsemble) and model.horizon == 48
            assert "horizon_step" not in schema.feature_names()
            assert tags == {"output_horizon": "48"}  # multi-output: not servable
        else:
            assert "horizon_step" in schema.feature_names()
            assert tags == {}  # one value per row: servable
        assert outcome.summary_metric == "mae_h_mean"
        preds = mock_log.call_args.args[2].predictions
        assert len(preds) == 48 * len(bundle.parts[1])
        assert set(preds["lead"]) == {0, 1}
        assert set(preds["slot"]) == set(range(24))


class TestBaselinesMultiStep:
    """Multi-step baselines forecast every step from the origin's past."""

    @mock.patch("src.training.main.log_training_run", return_value="run-b")
    def test_baselines_log_long_predictions(self, mock_log, sample_superset_frame):
        """Positive: per-step keys; persistence = y(D-1, slot) for every lead."""
        cfg = _cfg(strategy="direct", horizon=48)
        bundle = _bundle(cfg, sample_superset_frame)
        val = bundle.parts[1]
        layout = bundle.layout
        inputs = train_mod.BaselineInputs(
            target_dates=val.target_dates,
            slots=layout.slot,
            lead=layout.lead,
            history=bundle.history,
            target_lag=None,
            Y_val=val.Y.to_numpy(dtype=float),
            y_train=bundle.parts[0].Y["y_h1"].to_numpy(dtype=float),
            metric_naive_period=7,
            row_counts=bundle.row_counts,
            predictions=lambda Y: train_mod.long_predictions(val, layout, Y),
        )

        results = train_mod._train_baselines(cfg, FakeTracker(), inputs, naive_period=7)

        assert {"mae_h1", "mae_h48", "mae_h_mean"} <= set(results["persistence"])
        persistence, seasonal = (c.args[2] for c in mock_log.call_args_list)
        assert seasonal.model.season_length == 7
        assert persistence.is_baseline and not persistence.candidate
        preds = persistence.predictions
        assert len(preds) == 48 * len(val)
        history = bundle.history
        groups = [preds.iloc[i * 48 : (i + 1) * 48] for i in range(len(val))]
        for origin_date, group in zip(val.origin_dates, groups, strict=True):
            previous = pd.Timestamp(origin_date) - pd.Timedelta(days=1)
            expected = [history.loc[(previous, s)] for s in group["slot"]]
            np.testing.assert_allclose(group["y_pred"], expected)


class TestRunName:
    """Run names derive from model_type + strategy."""

    @pytest.mark.parametrize(
        ("strategy", "expected"),
        [("single_step", "tft-single_step"), ("native", "tft-native-h24")],
    )
    def test_names(self, strategy, expected):
        cfg = _cfg(strategy=strategy, horizon=24, model_type="tft")
        assert train_mod._run_name(cfg) == expected


class TestHourlyHorizonValidation:
    def test_partial_day_horizon_rejected(self):
        """Negative: an hourly multi-step horizon covers whole delivery days."""
        with pytest.raises(ValueError, match="whole delivery"):
            _cfg(strategy="shared", horizon=6)

    def test_single_step_ignores_horizon(self):
        assert _cfg(strategy="single_step", horizon=6).temporal.horizon == 6


@pytest.mark.deep
class TestNativeWithRealTFT:
    """``native`` runner end-to-end with the real TFT (needs ``[deep]``)."""

    @mock.patch("src.training.main.log_training_run", return_value="run-tft")
    @mock.patch("src.training.main.load_model")
    def test_real_tft_scores_every_step(
        self, mock_load_model, mock_log, sample_superset_frame
    ):
        """Positive: finite per-step metrics + context/horizon model tags."""
        pytest.importorskip("pytorch_forecasting")
        from src.training.wrappers.tft import TFTRegressor

        cfg = _cfg(strategy="native", horizon=24, model_type="tft")
        model = TFTRegressor(
            max_encoder_length=48, hidden_size=4, attention_head_size=1,
            hidden_continuous_size=4, max_epochs=1, limit_train_batches=2,
        )
        mock_load_model.return_value = (model, FitOptions())

        outcome = train_mod._run_native(
            cfg,
            _bundle(cfg, sample_superset_frame),
            naive_period=7,
            tracker=FakeTracker(),
        )

        assert model.horizon == 24
        assert np.isfinite([outcome.metrics[f"mae_h{h}"] for h in (1, 24)]).all()
        assert mock_log.call_args.args[2].model_tags["output_horizon"] == "24"

class TestValDiagnostics:
    """Train-time ``diag_val_*`` on the primary run."""

    @mock.patch("src.workflows.train.log_evaluation_results")
    @mock.patch("src.training.main.log_training_run", return_value="run-v")
    def test_attached_to_primary_run(
        self, _log, mock_eval_log, sample_superset_frame, tmp_path, monkeypatch
    ):
        """Positive: shared run -> diag_val_* metrics logged onto its run id."""
        monkeypatch.chdir(tmp_path)
        cfg = _cfg(strategy="shared", horizon=24).model_copy(
            update={
                "evaluation": _cfg().evaluation.model_copy(
                    update={"run_analysis_after_train": True}
                )
            }
        )
        bundle = _bundle(cfg, sample_superset_frame)
        outcome = train_mod._run_shared(cfg, bundle, 7, tracker=FakeTracker())
        assert outcome.val_predictions is not None
        train_workflow.attach_val_diagnostics(cfg, outcome)
        metrics = mock_eval_log.call_args.args[1]
        assert "diag_val_skill_persistence" in metrics
        assert mock_eval_log.call_args.kwargs["run_id"] == "run-v"

    @mock.patch("src.workflows.train.log_evaluation_results")
    def test_gated_by_run_analysis_after_train(self, mock_eval_log):
        """Negative: analysis after train off -> no val diagnostics."""
        outcome = mock.MagicMock(val_predictions=pd.DataFrame())
        train_workflow.attach_val_diagnostics(_cfg(), outcome)
        mock_eval_log.assert_not_called()
