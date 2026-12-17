"""``training.target_transform`` — normalised price target and inputs."""

from unittest import mock

import numpy as np
import pandas as pd
import pytest

from src.common.schema import ColumnRole, ColumnSpec, FeatureSchema
from src.config.models import PipelineConfig
from src.modeling.bundle import build_horizon_bundle
from src.modeling.sequence import SequenceSamples
from src.training import main as train_mod
from src.training.target_transform import (
    PriceScaler,
    SequenceTargetTransformedModel,
    TargetTransformedModel,
    build_price_scaler,
    classify_price_columns,
    scale_column_names,
)
from tests.fakes.tracker import FakeTracker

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


def _cfg(transform=True, window=24, strategy="shared"):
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
            "temporal": {"strategy": strategy, "horizon": 24},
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


def _bundle_with_scale(sample_superset_frame, cfg):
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
    return build_horizon_bundle(frame, features, schema.subset(features), cfg)


class TestRunsWithTransform:
    @mock.patch("src.training.main.log_training_run", return_value="run-t")
    def test_shared_trains_and_logs_wrapped_model(
        self, mock_log, sample_superset_frame
    ):
        """Positive: fits on normalised data, logs the wrapper, scores in EUR."""
        cfg = _cfg()
        outcome = train_mod._run_shared(
            cfg,
            _bundle_with_scale(sample_superset_frame, cfg),
            7,
            tracker=FakeTracker(),
        )
        model = mock_log.call_args.args[2].model
        assert isinstance(model, TargetTransformedModel)
        preds = mock_log.call_args.args[2].predictions
        assert np.isfinite(preds["y_pred"]).all()
        # Raw EUR scale, not asinh units.
        assert 40.0 < preds["y_pred"].mean() < 120.0
        assert outcome.metrics["mae_h_mean"] < 30.0

    @mock.patch("src.training.main.log_training_run", return_value="run-d")
    def test_direct_wraps_every_step_model(self, mock_log, sample_superset_frame):
        """Positive: each DirectEnsemble member predicts raw prices."""
        from src.training.ensemble import DirectEnsemble

        cfg = _cfg(strategy="direct")
        outcome = train_mod._run_direct(
            cfg,
            _bundle_with_scale(sample_superset_frame, cfg),
            7,
            tracker=FakeTracker(),
        )
        model = mock_log.call_args.args[2].model
        assert isinstance(model, DirectEnsemble) and model.horizon == 24
        assert all(isinstance(m, TargetTransformedModel) for m in model.models)
        preds = mock_log.call_args.args[2].predictions
        assert 40.0 < preds["y_pred"].mean() < 120.0
        assert outcome.metrics["mae_h_mean"] < 30.0


# -- sequence models (native) --------------------------------------------------

SEQ_NAMES = [
    "hour",
    "price_eur_mwh_recent_0h",
    "price_eur_mwh_rolling_std_24h",
    MEDIAN,
    MAD,
]


def _samples(enc_level, enc_scale, dec_level=100.0, dec_scale=10.0):
    """One sample: L = len(enc_level) encoder rows, H = 2 decoder rows."""
    L = len(enc_level)
    encoder = np.zeros((1, L, len(SEQ_NAMES)))
    encoder[0, :, 1] = 120.0
    encoder[0, :, 2] = 20.0
    encoder[0, :, 3] = enc_level
    encoder[0, :, 4] = enc_scale
    decoder = np.zeros((1, 2, len(SEQ_NAMES)))
    decoder[0, :, 1] = 130.0
    decoder[0, :, 2] = 20.0
    decoder[0, :, 3] = dec_level
    decoder[0, :, 4] = dec_scale
    return SequenceSamples.from_windows(
        encoder=encoder,
        encoder_y=np.full((1, L), 120.0),
        decoder=decoder,
        y=np.array([[110.0, 90.0]]),
        feature_names=list(SEQ_NAMES),
    )


def _seq_scaler(floor=1.0):
    return PriceScaler(
        MEDIAN,
        MAD,
        ("price_eur_mwh_recent_0h",),
        ("price_eur_mwh_rolling_std_24h",),
        floor,
    )


def _reference_transform(scaler, samples):
    """The previous eager ``transform_sequence_samples`` (full copies)."""
    names = list(samples.feature_names)
    dec_level, dec_scale = scaler.sequence_stats(samples.decoder, names)
    encoder = samples.encoder.astype(float, copy=True)
    for col, origin in ((scaler.level_col, dec_level), (scaler.scale_col, dec_scale)):
        i = names.index(col)
        encoder[..., i] = np.where(
            np.isnan(encoder[..., i]), origin[:, :1], encoder[..., i]
        )
    enc_level, enc_scale = scaler.sequence_stats(encoder, names)
    return (
        scaler._normalise_array(encoder, names, enc_level, enc_scale),
        np.arcsinh((samples.encoder_y - enc_level) / enc_scale),
        scaler._normalise_array(samples.decoder, names, dec_level, dec_scale),
        np.arcsinh((samples.y - dec_level) / dec_scale),
        dec_level,
        dec_scale,
    )


def _grid_samples(seed=3, n=9, length=12, horizon=4):
    """Row-grid samples: overlapping windows, gaps, statistics starting late."""
    rng = np.random.default_rng(seed)
    total = length + (n - 1) * 3
    rows = rng.normal(100.0, 20.0, size=(total, len(SEQ_NAMES)))
    rows[:, 4] = rng.uniform(5.0, 15.0, size=total)
    rows[:5, 3:] = np.nan  # no statistics at the start of the data
    rows[rng.random(rows.shape) < 0.1] = np.nan
    rows_y = rng.normal(100.0, 20.0, size=total)
    rows_y[rng.random(total) < 0.1] = np.nan
    decoder = rng.normal(100.0, 20.0, size=(n, horizon, len(SEQ_NAMES)))
    decoder[..., 4] = rng.uniform(5.0, 15.0, size=(n, horizon))
    return SequenceSamples(
        rows=rows,
        rows_y=rows_y,
        starts=np.arange(n) * 3,
        known_mask=np.ones(length, dtype=bool),
        decoder=decoder,
        y=rng.normal(100.0, 20.0, size=(n, horizon)),
        feature_names=list(SEQ_NAMES),
    )


class TestLazySequenceTransform:
    """The per-batch transform equals the previous eager transform exactly."""

    @pytest.mark.parametrize(
        "make",
        [_grid_samples, lambda: _samples([np.nan, 80.0, 120.0], [np.nan, 20.0, 0.0])],
    )
    def test_equals_reference(self, make):
        """Positive: encoder, targets, decoder and the decoder statistics."""
        raw = make()
        scaler = _seq_scaler()
        z, level, scale = scaler.transform_sequence_samples(raw)
        enc, enc_y, dec, y, ref_level, ref_scale = _reference_transform(scaler, raw)
        np.testing.assert_array_equal(z.encoder, enc)
        np.testing.assert_array_equal(z.encoder_y, enc_y)
        np.testing.assert_array_equal(z.decoder, dec)
        np.testing.assert_array_equal(z.y, y)
        np.testing.assert_array_equal(level, ref_level)
        np.testing.assert_array_equal(scale, ref_scale)

    def test_batch_equals_rows_of_the_full_set(self):
        """Positive: a batch uses the origin statistics of its own samples."""
        z, _, _ = _seq_scaler().transform_sequence_samples(_grid_samples())
        index = np.array([7, 1, 4])
        enc, enc_y, dec, y = z.batch(index)
        np.testing.assert_array_equal(enc, z.encoder[index])
        np.testing.assert_array_equal(enc_y, z.encoder_y[index])
        np.testing.assert_array_equal(dec, z.decoder[index])
        np.testing.assert_array_equal(y, z.y[index])

    def test_rows_are_shared_not_copied(self):
        """Positive: the transformed samples keep the raw rows."""
        raw = _grid_samples()
        z, _, _ = _seq_scaler().transform_sequence_samples(raw)
        assert z.rows is raw.rows and z.rows_y is raw.rows_y
        assert np.isnan(raw.rows[:5, 3:]).all()  # raw rows untouched

    def test_transform_twice_refused(self):
        """Negative: transformed samples cannot be transformed again."""
        scaler = _seq_scaler()
        z, _, _ = scaler.transform_sequence_samples(_grid_samples())
        with pytest.raises(ValueError, match="already transformed"):
            scaler.transform_sequence_samples(z)

    def test_picklable(self):
        """Positive: transformed samples pickle (DataLoader workers)."""
        import pickle

        z, _, _ = _seq_scaler().transform_sequence_samples(_grid_samples())
        restored = pickle.loads(pickle.dumps(z))
        np.testing.assert_array_equal(restored.encoder, z.encoder)


class TestSequenceSamples:
    def test_encoder_rows_use_their_own_day(self):
        """Positive: each history row is normalised by its own day's m/s."""
        raw = _samples([80.0, 120.0], [20.0, 10.0])
        z, _, _ = _seq_scaler().transform_sequence_samples(raw)
        np.testing.assert_allclose(
            z.encoder_y[0], np.arcsinh([(120 - 80) / 20, (120 - 120) / 10])
        )
        np.testing.assert_allclose(
            z.encoder[0, :, 1], np.arcsinh([(120 - 80) / 20, 0.0])
        )
        np.testing.assert_allclose(z.encoder[0, :, 2], [20 / 20, 20 / 10])

    def test_decoder_and_target_use_the_origin(self):
        """Positive: decoder inputs, targets and inverse use m_D / s_D."""
        raw = _samples([80.0, 120.0], [20.0, 10.0])
        z, level, scale = _seq_scaler().transform_sequence_samples(raw)
        np.testing.assert_allclose(z.y[0], np.arcsinh([1.0, -1.0]))
        np.testing.assert_allclose(z.decoder[0, :, 1], np.arcsinh(3.0))
        np.testing.assert_allclose(level + scale * np.sinh(z.y), raw.y)

    def test_scale_columns_stay_raw(self):
        """Positive: m and s remain absolute covariates."""
        raw = _samples([80.0, 120.0], [20.0, 10.0])
        z, _, _ = _seq_scaler().transform_sequence_samples(raw)
        np.testing.assert_array_equal(z.encoder[..., 3:], raw.encoder[..., 3:])
        np.testing.assert_array_equal(z.decoder[..., 3:], raw.decoder[..., 3:])

    def test_input_is_not_mutated(self):
        """Edge: the raw samples are left alone."""
        raw = _samples([80.0, 120.0], [20.0, 10.0])
        before = raw.encoder.copy()
        _seq_scaler().transform_sequence_samples(raw)
        np.testing.assert_array_equal(raw.encoder, before)

    def test_missing_encoder_stats_fall_back_to_origin(self):
        """Edge: rows before the statistics exist use the origin's m/s."""
        raw = _samples([np.nan, 120.0], [np.nan, 10.0])
        z, _, _ = _seq_scaler().transform_sequence_samples(raw)
        np.testing.assert_allclose(z.encoder_y[0, 0], np.arcsinh((120 - 100) / 10))
        assert np.isfinite(z.encoder).all()

    def test_floor_bounds_the_scale(self):
        """Edge: a flat window (MAD 0) is floored."""
        raw = _samples([120.0, 120.0], [0.0, 0.0], dec_scale=0.0)
        z, _, scale = _seq_scaler(floor=5.0).transform_sequence_samples(raw)
        np.testing.assert_allclose(scale, 5.0)
        np.testing.assert_allclose(z.y[0], np.arcsinh([10 / 5, -10 / 5]))

    def test_missing_scale_column(self):
        """Negative: the statistics must be sequence features."""
        raw = _samples([80.0, 120.0], [20.0, 10.0])
        bad = SequenceSamples.from_windows(
            encoder=raw.encoder[..., :3],
            encoder_y=raw.encoder_y,
            decoder=raw.decoder[..., :3],
            y=raw.y,
            feature_names=SEQ_NAMES[:3],
        )
        with pytest.raises(KeyError, match="normalisation columns"):
            _seq_scaler().transform_sequence_samples(bad)


class _MemorySequence:
    """Sequence model that forecasts the normalised targets it was fitted on."""

    requires_context = True
    native_horizon = True
    encoder_length = 2
    feature_importances_ = np.array([0.5])

    def fit(self, train, val=None):
        self.train, self.val = train, val
        self.training_history_ = [{"iteration": 1, "loss": 0.1}]
        return self

    def predict(self, samples):
        return self.train.y


class TestSequenceTargetTransformedModel:
    def test_round_trip_to_raw_prices(self):
        """Positive: the inner model sees z; the wrapper returns EUR/MWh."""
        raw = _samples([80.0, 120.0], [20.0, 10.0])
        inner = _MemorySequence()
        model = SequenceTargetTransformedModel(inner, _seq_scaler()).fit(raw, raw)
        assert np.abs(inner.train.y).max() < 1.0  # asinh units
        assert inner.val is not None
        np.testing.assert_allclose(model.predict(raw), raw.y)

    def test_capabilities_and_delegation(self):
        """Positive: probes, encoder length, history and importances pass through."""
        from src.modeling.sequence import is_native_horizon, requires_context

        model = SequenceTargetTransformedModel(_MemorySequence(), _seq_scaler())
        assert requires_context(model) and is_native_horizon(model)
        assert model.encoder_length == 2
        assert model.training_history_ is None
        model.fit(_samples([80.0, 120.0], [20.0, 10.0]))
        assert model.training_history_[0]["loss"] == 0.1
        np.testing.assert_array_equal(model.feature_importances_, [0.5])

    def test_pickles(self):
        """Edge: the wrapper survives a pickle round trip (MLflow logging)."""
        import pickle

        raw = _samples([80.0, 120.0], [20.0, 10.0])
        model = SequenceTargetTransformedModel(_MemorySequence(), _seq_scaler())
        restored = pickle.loads(pickle.dumps(model.fit(raw)))
        np.testing.assert_allclose(restored.predict(raw), raw.y)


class _LastPriceSequence:
    """Native model forecasting the last (normalised) encoder price."""

    requires_context = True
    native_horizon = True
    encoder_length = 24

    def fit(self, train, val=None):
        self.train = train
        return self

    def predict(self, samples):
        last = samples.encoder_y[:, -1]
        return np.repeat(last[:, None], samples.horizon, axis=1)


class TestNativeWithTransform:
    @mock.patch("src.training.main.log_training_run", return_value="run-n")
    @mock.patch("src.training.main.load_model")
    def test_native_wraps_and_scores_in_eur(
        self, mock_load_model, mock_log, sample_superset_frame
    ):
        """Positive: native fits on normalised samples, logs the wrapper."""
        from src.training.loader import FitOptions

        cfg = _cfg(strategy="native")
        inner = _LastPriceSequence()
        mock_load_model.return_value = (inner, FitOptions())
        outcome = train_mod._run_native(
            cfg,
            _bundle_with_scale(sample_superset_frame, cfg),
            7,
            tracker=FakeTracker(),
        )
        model = mock_log.call_args.args[2].model
        assert isinstance(model, SequenceTargetTransformedModel)
        assert model.model is inner
        # The inner model saw asinh units, not EUR/MWh.
        assert np.nanmax(np.abs(inner.train.y)) < 10.0
        preds = mock_log.call_args.args[2].predictions
        assert 40.0 < preds["y_pred"].mean() < 120.0
        assert mock_log.call_args.args[2].model_tags["requires_context"] == "true"
        assert outcome.metrics["mae_h_mean"] < 60.0

    @mock.patch("src.training.main.log_training_run", return_value="run-n")
    @mock.patch("src.training.main.load_model")
    def test_native_without_transform_is_unwrapped(
        self, mock_load_model, mock_log, sample_superset_frame
    ):
        """Negative: no target_transform -> the raw sequence model is logged."""
        from src.training.loader import FitOptions

        cfg = _cfg(transform=False, strategy="native")
        inner = _LastPriceSequence()
        mock_load_model.return_value = (inner, FitOptions())
        train_mod._run_native(
            cfg,
            _bundle_with_scale(sample_superset_frame, cfg),
            7,
            tracker=FakeTracker(),
        )
        assert mock_log.call_args.args[2].model is inner


def _real_sequence_model(kind):
    pytest.importorskip("torch")
    if kind == "lstm":
        from src.training.wrappers.lstm import LSTMRegressor

        return LSTMRegressor(
            hidden_size=4, num_layers=1, sequence_length=48, max_epochs=1
        )
    pytest.importorskip("pytorch_forecasting")
    from src.training.wrappers.tft import TFTRegressor

    return TFTRegressor(
        max_encoder_length=48,
        hidden_size=4,
        attention_head_size=1,
        hidden_continuous_size=4,
        max_epochs=1,
        limit_train_batches=2,
    )


class TestNativeWithRealWrappers:
    """The real LSTM/TFT wrappers on normalised samples (needs ``[deep]``)."""

    @pytest.mark.parametrize("kind", ["lstm", "tft"])
    @mock.patch("src.training.main.log_training_run", return_value="run-r")
    @mock.patch("src.training.main.load_model")
    def test_fits_and_predicts_raw_prices(
        self, mock_load_model, mock_log, kind, sample_superset_frame
    ):
        """Positive: finite EUR/MWh forecasts and a picklable wrapper."""
        import pickle

        from src.training.loader import FitOptions

        cfg = _cfg(strategy="native")
        mock_load_model.return_value = (_real_sequence_model(kind), FitOptions())
        outcome = train_mod._run_native(
            cfg,
            _bundle_with_scale(sample_superset_frame, cfg),
            7,
            tracker=FakeTracker(),
        )
        model = mock_log.call_args.args[2].model
        assert isinstance(model, SequenceTargetTransformedModel)
        preds = mock_log.call_args.args[2].predictions["y_pred"]
        assert np.isfinite(preds).all() and 0.0 < preds.mean() < 200.0
        assert np.isfinite(outcome.metrics["mae_h_mean"])
        assert isinstance(
            pickle.loads(pickle.dumps(model)), SequenceTargetTransformedModel
        )
