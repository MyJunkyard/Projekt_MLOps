"""Integration tests — feature superset → train → evaluate flow.

Exercises the interaction between the training and evaluation packages
using temporary files and mocked MLflow (no live MLflow server).
"""

from unittest import mock

import numpy as np
import pytest

from src.common.selection import drop_selected_nan_rows, open_superset
from src.common.splits import get_split_masks
from src.config.models import FeatureSelection
from src.evaluation.reporting import load_test_features
from src.modeling.baselines import (
    PersistenceModel,
    SeasonalNaiveModel,
    score_baseline,
    target_lookup,
)
from src.tracking.runs import resolve_run_columns
from src.tracking.training_runs import RunRecord, log_training_run
from src.training.loader import (
    load_model,
    load_superset_features,
)
from tests.fakes.tracker import FakeTracker

#: The fixture superset (``superset_dir``) keeps the warm-up NaNs of
#: ``sample_df_with_features``: ``lag_24h`` is NaN for the first 24 rows of
#: the 72-hour fixture — which is exactly its train window. With the default
#: all-column selection ``load_superset_features`` drops those rows *before*
#: splitting (per-selection dropna — behaviour asserted by
#: ``tests/unit/training/test_selection.py::TestPerSubsetNaN``) and the train
#: split comes out empty. Narrowing the selection to the NaN-free calendar
#: columns keeps the train window populated and exercises the
#: ``features.select`` mechanism end to end.
CALENDAR_COLUMNS = [
    "hour",
    "day_of_week",
    "month",
    "week_of_year",
    "is_holiday",
    "is_workday",
]


def _splits(cfg):
    """Load the superset and return the six train/val/test arrays.

    Thin adapter over ``load_superset_features`` (which returns the three
    splits as lists) so the tests read as a flat 6-tuple
    ``(X_train, y_train, X_val, y_val, X_test, y_test)``.
    """
    X_splits, y_splits, _, _, _ = load_superset_features(cfg)
    X_train, X_val, X_test = X_splits
    y_train, y_val, y_test = y_splits
    return X_train, y_train, X_val, y_val, X_test, y_test


def _score_baselines(cfg):
    """Score both baselines on the val origins of the single-step split.

    The 72-hour fixture has less than a week of history, so the seasonal
    baseline uses a one-day season here.
    """
    X_splits, y_splits, _, _, clean = load_superset_features(cfg)
    _, val_mask, _ = get_split_masks(clean, cfg.data)
    val = clean.loc[val_mask]
    history = target_lookup(clean, cfg.data.target_col)
    results = []
    for model in (PersistenceModel(), SeasonalNaiveModel(season_length=1)):
        _, metrics = score_baseline(
            model,
            val["delivery_date"].to_numpy()[:, None],
            val["slot"].to_numpy()[:, None],
            np.zeros((len(val), 1), dtype=int),
            history,
            np.asarray(y_splits[1], dtype=float),
        )
        results.append(metrics)
    return tuple(results)


class TestTrainEvaluateFlow:
    @mock.patch("src.tracking.runs.get_model_run_id", return_value=None)
    def test_train_then_evaluate(self, mock_run_id, superset_dir, sample_config):
        """Positive: load superset, train model, evaluate on test split."""
        sample_config.features.select = FeatureSelection(columns=CALENDAR_COLUMNS)
        X_train, y_train, X_val, y_val, _, _ = _splits(sample_config)
        model, _ = load_model(sample_config.model)
        model.fit(X_train, y_train)

        # Model is fitted and can predict
        y_pred_val = model.predict(X_val)
        assert y_pred_val.shape == y_val.shape

        # --- Evaluate stage ---
        frame, schema = open_superset(sample_config)
        feature_cols, _ = resolve_run_columns(sample_config, schema)
        df_clean = drop_selected_nan_rows(
            frame, feature_cols, sample_config.data.target_col
        )
        # Same test split the trainer saw: the mask is taken on the clean
        # frame and applied to it — mirrors evaluation.main().
        _, _, test_mask = get_split_masks(df_clean, sample_config.data)
        df_test = df_clean[test_mask]
        X_test_eval, y_test_eval = load_test_features(
            df_test, feature_cols, sample_config.data.target_col
        )
        y_pred_test = model.predict(X_test_eval)
        assert y_pred_test.shape == y_test_eval.shape
        assert np.isfinite(y_pred_test).all()

    @mock.patch("src.tracking.runs.get_model_run_id", return_value=None)
    def test_train_evaluate_consistent_splits(
        self, mock_run_id, superset_dir, sample_config
    ):
        """Positive: train and evaluate use the same test split."""
        sample_config.features.select = FeatureSelection(columns=CALENDAR_COLUMNS)
        *_, X_test_train, y_test_train = _splits(sample_config)

        frame, schema = open_superset(sample_config)
        feature_cols, _ = resolve_run_columns(sample_config, schema)
        df_clean = drop_selected_nan_rows(
            frame, feature_cols, sample_config.data.target_col
        )
        _, _, test_mask = get_split_masks(df_clean, sample_config.data)
        df_test = df_clean[test_mask]
        X_test_eval, y_test_eval = load_test_features(
            df_test, feature_cols, sample_config.data.target_col
        )
        np.testing.assert_array_equal(X_test_train, X_test_eval)
        np.testing.assert_array_equal(y_test_train, y_test_eval)

    def test_log_training_run_integration(self, superset_dir, sample_config):
        """Positive: full train + log_training_run to an in-memory tracker."""
        sample_config.features.select = FeatureSelection(columns=CALENDAR_COLUMNS)
        X_train, y_train, X_val, y_val, _, _ = _splits(sample_config)
        model, _ = load_model(sample_config.model)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)

        from src.common.metrics import compute_metrics

        metrics = compute_metrics(y_val, y_pred, sample_config.evaluation.metrics)
        tracker = FakeTracker()
        run_id = log_training_run(
            tracker,
            sample_config,
            RunRecord(model=model, metrics=metrics, registered_model_name="xgboost"),
        )
        assert run_id == tracker.run.run_id
        assert tracker.run.metrics["rmse"] == metrics["rmse"]
        assert tracker.versions["xgboost"][0].model is model


class TestXGBoostVsBaselines:
    def test_xgboost_produces_finite_predictions(
        self, superset_dir, sample_config_stage2
    ):
        """Positive: XGBoost fit + predict succeeds with finite metrics."""
        sample_config_stage2.data.superset_dir = superset_dir
        sample_config_stage2.features.select = FeatureSelection(
            columns=CALENDAR_COLUMNS
        )
        X_train, y_train, X_val, y_val, _, _ = _splits(sample_config_stage2)

        model, _ = load_model(sample_config_stage2.model)
        model.fit(X_train, y_train)

        # Model is fitted and can predict
        y_pred_val = model.predict(X_val)
        assert y_pred_val.shape == y_val.shape

        # Baselines also forecast the val origins without error
        persistence_metrics, seasonal_metrics = _score_baselines(sample_config_stage2)
        assert np.isfinite(persistence_metrics["rmse"])
        assert np.isfinite(seasonal_metrics["rmse"])

    def test_baselines_produce_reasonable_metrics(
        self, superset_dir, sample_config_stage2
    ):
        """Positive: persistence MAE equals mean |y(D, h) - y(D-1, h)| over val."""
        sample_config_stage2.data.superset_dir = superset_dir
        sample_config_stage2.features.select = FeatureSelection(
            columns=CALENDAR_COLUMNS
        )
        persistence_metrics, seasonal_metrics = _score_baselines(sample_config_stage2)

        _, _, _, _, clean = load_superset_features(sample_config_stage2)
        _, val_mask, _ = get_split_masks(clean, sample_config_stage2.data)
        y = clean[sample_config_stage2.data.target_col].to_numpy(dtype=float)
        val_pos = np.flatnonzero(val_mask)
        # One delivery day = 24 rows: the same hour of the day before.
        expected = np.mean(np.abs(y[val_pos] - y[val_pos - 24]))
        assert persistence_metrics["mae"] == pytest.approx(expected)
        assert np.isfinite(seasonal_metrics["rmse"])

    def test_feature_importances_logged(self, superset_dir, sample_config_stage2):
        """Positive: feature importances JSON artifact is logged."""
        sample_config_stage2.data.superset_dir = superset_dir
        sample_config_stage2.features.select = FeatureSelection(
            columns=CALENDAR_COLUMNS
        )
        X_train, y_train, X_val, y_val, _, _ = _splits(sample_config_stage2)
        model, _ = load_model(sample_config_stage2.model)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)

        from src.common.metrics import compute_metrics

        metrics = compute_metrics(
            y_val, y_pred, sample_config_stage2.evaluation.metrics
        )
        tracker = FakeTracker()
        log_training_run(
            tracker,
            sample_config_stage2,
            RunRecord(
                model=model,
                metrics=metrics,
                registered_model_name="xgboost",
                feature_names=CALENDAR_COLUMNS,
            ),
        )

        # Verify feature importances were logged (exact artifact name)
        importances = tracker.run.artifacts[
            "feature_importances/feature_importances.json"
        ]
        assert set(importances) == set(CALENDAR_COLUMNS)


class TestOnlyPrimaryModelPromoted:
    @pytest.mark.parametrize(
        ("strategy", "horizon"),
        [("single_step", 24), ("direct", 24), ("shared", 24)],
    )
    @mock.patch("src.workflows.train.MlflowTracker")
    @mock.patch("src.workflows.train.load_config")
    def test_only_primary_model_promoted(
        self,
        mock_load_config,
        mock_tracker_cls,
        superset_dir,
        sample_config_stage2,
        strategy,
        horizon,
    ):
        """Positive: every strategy completes a run and promotes once.

        The real main() runs each strategy to completion and sets the
        challenger and champion aliases once each, on the primary model.
        """
        from src.workflows.train import main as train_main

        tracker = FakeTracker()
        mock_tracker_cls.return_value = tracker

        sample_config_stage2.data.superset_dir = superset_dir
        sample_config_stage2.features.select = FeatureSelection(
            columns=CALENDAR_COLUMNS
        )
        # Pin the val-split analysis OFF — this test pins promotion
        # behaviour only; the flag defaults to true in EvaluationConfig.
        sample_config_stage2.evaluation.run_analysis_after_train = False
        # Research setup: the champion moves at train time (opt-in).
        sample_config_stage2.mlflow.promote_to_production = True
        sample_config_stage2.temporal.strategy = strategy
        sample_config_stage2.temporal.horizon = horizon
        # 72-hour fixture: a weekly season has no history for the baseline.
        sample_config_stage2.evaluation.naive_period = 1
        mock_load_config.return_value = sample_config_stage2
        run_id = train_main()
        mock_tracker_cls.assert_called_once_with(sample_config_stage2.mlflow)

        # The primary run logged the strategy's metric keys.
        logged_metrics = set(tracker.runs[run_id].metrics)
        if strategy == "single_step":
            assert "mae" in logged_metrics
        else:
            assert {"mae_h1", f"mae_h{horizon}", "mae_h_mean"} <= logged_metrics

        # Three models are registered (xgboost + 2 baselines) but only the
        # primary model gets the challenger and champion aliases.
        assert sorted(tracker.versions) == [
            "baseline_persistence",
            "baseline_seasonal_naive",
            "xgboost",
        ]
        assert tracker.aliases == {
            ("xgboost", "challenger"): "1",
            ("xgboost", "champion"): "1",
        }
        assert tracker.versions["xgboost"][0].run_id == run_id

