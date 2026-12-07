"""``training.target_transform`` — normalised price target and inputs."""

from unittest import mock

import numpy as np
import pandas as pd
import pytest

from src.common.schema import ColumnRole, ColumnSpec, FeatureSchema
from src.config.models import PipelineConfig
from src.training import main as train_mod
from src.training.loader import build_horizon_bundle
from src.training.target_transform import (
    PriceScaler,
    TargetTransformedModel,
    build_price_scaler,
    classify_price_columns,
    scale_column_names,
)

MEDIAN, MAD = scale_column_names("price_eur_mwh", 24)


def _spec(name, family):
    return ColumnSpec(
        name=name, role=ColumnRole.FEATURE, family=family, alignment="origin"
    )


SCHEMA = FeatureSchema(
    columns={
        "hour": _spec("hour", "calendar.basic"),
        "price_eur_mwh_recent_0h": _spec("price_eur_mwh_recent_0h", "target.recent"),
        "price_eur_mwh_seasonal_fresh": _spec(
            "price_eur_mwh_seasonal_fresh", "target.seasonal"
        ),
        "price_eur_mwh_rolling_mean_24h": _spec(
            "price_eur_mwh_rolling_mean_24h", "target.rolling"
        ),
        "price_eur_mwh_rolling_std_24h": _spec(
            "price_eur_mwh_rolling_std_24h", "target.rolling"
        ),
        "price_eur_mwh_diff_1_w3": _spec(
            "price_eur_mwh_diff_1_w3", "target.derivative"
        ),
        MEDIAN: _spec(MEDIAN, "target.scale"),
        MAD: _spec(MAD, "target.scale"),
    }
)
NAMES = list(SCHEMA.columns)


def _scaler(floor=1.0):
    level, spread = classify_price_columns(NAMES, SCHEMA)
    return PriceScaler(MEDIAN, MAD, tuple(level), tuple(spread), floor)


def _frame(n=6, level=100.0, scale=10.0):
    rng = np.random.default_rng(0)
    price = level + scale * rng.normal(size=n)
    return pd.DataFrame(
        {
            "hour": np.arange(n),
            "price_eur_mwh_recent_0h": price,
            "price_eur_mwh_seasonal_fresh": price + 1.0,
            "price_eur_mwh_rolling_mean_24h": np.full(n, level),
            "price_eur_mwh_rolling_std_24h": np.full(n, scale),
            "price_eur_mwh_diff_1_w3": np.full(n, 2.0),
            MEDIAN: np.full(n, level),
            MAD: np.full(n, scale),
        }
    )


class TestClassify:
    def test_level_and_spread_columns(self):
        """Positive: levels vs spreads; calendar and scale columns untouched."""
        level, spread = classify_price_columns([*NAMES, "horizon_step"], SCHEMA)
        assert level == [
            "price_eur_mwh_recent_0h",
            "price_eur_mwh_seasonal_fresh",
            "price_eur_mwh_rolling_mean_24h",
        ]
        assert spread == ["price_eur_mwh_rolling_std_24h", "price_eur_mwh_diff_1_w3"]


class TestPriceScaler:
    def test_round_trip(self):
        """Positive: inverse_target(transform_target(y)) == y."""
        X = _frame()
        y = X["price_eur_mwh_recent_0h"].to_numpy() * 1.3 - 40.0
        scaler = _scaler()
        back = scaler.inverse_target(scaler.transform_target(y, X), X)
        np.testing.assert_allclose(back, y)

    def test_level_shift_invariance(self):
        """Positive: shifting every price level leaves transformed inputs unchanged."""
        scaler = _scaler()
        base = scaler.transform_features(_frame(level=100.0))
        shifted = scaler.transform_features(_frame(level=600.0))
        pd.testing.assert_frame_equal(
            base.drop(columns=[MEDIAN, MAD]), shifted.drop(columns=[MEDIAN, MAD])
        )

    def test_spread_divided_by_scale(self):
        """Positive: spreads x / s; level columns asinh((x - m) / s)."""
        out = _scaler().transform_features(_frame(level=50.0, scale=10.0))
        assert (out["price_eur_mwh_rolling_std_24h"] == 1.0).all()
        assert (out["price_eur_mwh_diff_1_w3"] == 0.2).all()
        assert (out["price_eur_mwh_rolling_mean_24h"] == 0.0).all()

    def test_floor_bounds_the_scale(self):
        """Edge: a zero MAD is replaced by the floor."""
        X = _frame()
        X[MAD] = 0.0
        z = _scaler(floor=5.0).transform_target(np.array([110.0] * len(X)), X)
        np.testing.assert_allclose(z, np.arcsinh(2.0))

    def test_input_is_not_mutated(self):
        """Negative: transform_features returns a copy."""
        X = _frame()
        before = X.copy()
        _scaler().transform_features(X)
        pd.testing.assert_frame_equal(X, before)

    def test_needs_named_columns(self):
        """Negative: a bare array cannot be normalised by name."""
        with pytest.raises(TypeError, match="DataFrame"):
            _scaler().transform_features(_frame().to_numpy())

    def test_missing_scale_column(self):
        """Negative: statistics columns must be present."""
        with pytest.raises(KeyError, match="normalisation columns"):
            _scaler().transform_features(_frame().drop(columns=[MAD]))


class _Echo:
    """Predicts the transformed recent price (identity on one input)."""

    feature_importances_ = np.array([1.0])

    def predict(self, X):
        return X["price_eur_mwh_recent_0h"].to_numpy()


class TestTargetTransformedModel:
    def test_predicts_raw_prices(self):
        """Positive: the wrapper inverts the model's normalised output."""
        X = _frame()
        model = TargetTransformedModel(_Echo(), _scaler())
        np.testing.assert_allclose(
            model.predict(X), X["price_eur_mwh_recent_0h"].to_numpy()
        )
        np.testing.assert_array_equal(model.feature_importances_, [1.0])


def _cfg(transform=True, window=24):
    model = {"type": "sklearn.linear_model.Ridge", "model_type": "ridge"}
    if transform:
        model["target_transform"] = {"window_hours": window}
    return PipelineConfig.model_validate(
        {
            "data": {
                "target_col": "price_eur_mwh",
                "train_end": "2024-01-14",
                "val_end": "2024-01-20",
            },
            "temporal": {"strategy": "shared", "horizon": 24},
            "features": {
                "target": {"scale": {"enabled": True, "window_hours": window}}
            },
            "model": model,
            "evaluation": {"metrics": ["mae"], "run_analysis_after_train": False},
        }
    )


class TestBuildPriceScaler:
    def test_off_without_transform(self):
        """Positive: no transform configured -> no scaler."""
        assert build_price_scaler(_cfg(transform=False), NAMES, SCHEMA) is None

    def test_needs_selected_scale_columns(self):
        """Negative: the scale family must be among the model inputs."""
        with pytest.raises(ValueError, match="target.scale"):
            build_price_scaler(_cfg(), ["hour"], SCHEMA)


class TestSharedRunWithTransform:
    @mock.patch("src.training.main.log_to_mlflow", return_value="run-t")
    def test_trains_and_logs_wrapped_model(self, mock_log, sample_superset_frame):
        """Positive: fits on normalised data, logs the wrapper, scores in EUR."""
        frame, schema = sample_superset_frame
        frame = frame.copy()
        frame[MEDIAN] = 80.0
        frame[MAD] = 15.0
        schema = FeatureSchema(
            columns={
                **schema.columns,
                MEDIAN: _spec(MEDIAN, "target.scale"),
                MAD: _spec(MAD, "target.scale"),
            }
        )
        features = [
            "hour",
            "price_eur_mwh_seasonal_fresh",
            "price_eur_mwh_seasonal_week",
            MEDIAN,
            MAD,
        ]
        cfg = _cfg()
        bundle = build_horizon_bundle(frame, features, schema.subset(features), cfg)
        outcome = train_mod._run_shared(cfg, bundle, 7)
        model = mock_log.call_args.args[0]
        assert isinstance(model, TargetTransformedModel)
        preds = mock_log.call_args.kwargs["predictions"]
        assert np.isfinite(preds["y_pred"]).all()
        # Raw EUR scale, not asinh units.
        assert 40.0 < preds["y_pred"].mean() < 120.0
        assert outcome.metrics["mae_h_mean"] < 30.0
