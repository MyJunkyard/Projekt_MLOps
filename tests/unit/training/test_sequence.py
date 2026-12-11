"""``training.sequence`` — the sequence-model contract helpers."""

from dataclasses import replace
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from src.common.families import is_known_future
from src.config.models import PipelineConfig
from src.training.loader import build_horizon_bundle
from src.training.sequence import (
    build_sequence_samples,
    feature_availability,
    is_native_horizon,
    origin_samples,
    requires_context,
)


class TestCapabilityProbes:
    def test_flags_read_from_class(self):
        """Positive: class flags set to True qualify."""

        class Seq:
            requires_context = True
            native_horizon = True

        assert requires_context(Seq()) and is_native_horizon(Seq())

    def test_mocks_and_plain_models_do_not_qualify(self):
        """Negative: a Mock (invents attributes) is not a sequence model."""
        assert not requires_context(mock.Mock())
        assert not is_native_horizon(mock.MagicMock())
        assert not requires_context(object())


FEATURES = ["hour", "price_eur_mwh_seasonal_fresh", "load_mw_recent_0h"]


def _bundle(sample_superset_frame, horizon=24):
    frame, schema = sample_superset_frame
    cfg = PipelineConfig.model_validate(
        {
            "data": {
                "target_col": "price_eur_mwh",
                "train_end": "2024-01-14",
                "val_end": "2024-01-20",
            },
            "temporal": {"strategy": "native", "horizon": horizon},
            "model": {"type": "sklearn.dummy.DummyRegressor"},
        }
    )
    return frame, build_horizon_bundle(frame, FEATURES, schema.subset(FEATURES), cfg)


class TestBuildSequenceSamples:
    def test_shapes_follow_the_origins(self, sample_superset_frame):
        _, bundle = _bundle(sample_superset_frame, horizon=48)
        samples = build_sequence_samples(bundle, 1, 36, "price_eur_mwh")
        n = len(bundle.parts[1])
        assert samples.encoder.shape == (n, 36, len(FEATURES))
        assert samples.encoder_y.shape == (n, 36)
        assert samples.decoder.shape == (n, 48, len(FEATURES))
        np.testing.assert_array_equal(samples.y, bundle.parts[1].Y.to_numpy())

    def test_encoder_ends_at_23_of_the_day_before(self, sample_superset_frame):
        """Positive: the last encoder row is (D-1, 23), with its known price."""
        frame, bundle = _bundle(sample_superset_frame)
        samples = build_sequence_samples(bundle, 1, 24, "price_eur_mwh")
        origin = pd.Timestamp(bundle.parts[1].origin_dates.iloc[0])
        before = frame[frame["delivery_date"] == origin - pd.Timedelta(days=1)]
        np.testing.assert_allclose(samples.encoder_y[0], before["price_eur_mwh"])
        np.testing.assert_allclose(
            samples.encoder[0, :, 1], before["price_eur_mwh_seasonal_fresh"]
        )

    def test_decoder_is_the_per_step_features(self, sample_superset_frame):
        _, bundle = _bundle(sample_superset_frame, horizon=48)
        samples = build_sequence_samples(bundle, 1, 24, "price_eur_mwh")
        np.testing.assert_allclose(
            samples.decoder[:, 30, :], bundle.parts[1].X_steps[30].to_numpy()
        )

    def test_no_value_after_the_origin(self, sample_superset_frame):
        """No-leakage: corrupting the origin's day changes no encoder value."""
        frame, bundle = _bundle(sample_superset_frame)
        base = build_sequence_samples(bundle, 1, 48, "price_eur_mwh")
        origin = pd.Timestamp(bundle.parts[1].origin_dates.iloc[0])
        corrupted = frame.copy()
        later = corrupted["delivery_date"] >= origin
        corrupted.loc[later, ["price_eur_mwh", *FEATURES]] = 1e9
        changed = build_sequence_samples(
            replace(bundle, frame=corrupted), 1, 48, "price_eur_mwh"
        )
        np.testing.assert_array_equal(base.encoder[0], changed.encoder[0])
        np.testing.assert_array_equal(base.encoder_y[0], changed.encoder_y[0])

    def test_load_weighted_target_masks_the_unpublished_period(
        self, sample_superset_frame
    ):
        """No-leakage: at daily resolution a weighted D-1 value is unknown."""
        from src.training.horizon import step_layout

        _, bundle = _bundle(sample_superset_frame)
        daily = replace(
            bundle,
            layout=step_layout("daily", 1),
            target_lag=1,
        )
        samples = build_sequence_samples(daily, 1, 3, "price_eur_mwh")
        # The last encoder target (D-1) is filled from D-2, never D-1 itself.
        assert samples.encoder_y[0, -1] == samples.encoder_y[0, -2]

    def test_invalid_encoder_length(self, sample_superset_frame):
        _, bundle = _bundle(sample_superset_frame)
        with pytest.raises(ValueError, match="encoder_length"):
            build_sequence_samples(bundle, 1, 0, "price_eur_mwh")


class TestOriginSamples:
    """The shared core: training's samples and serving's one origin."""

    def _origin(self, bundle, split=1, index=0):
        part = bundle.parts[split]
        return (
            pd.DatetimeIndex(part.origin_dates)[[index]],
            [X.iloc[[index]].reset_index(drop=True) for X in part.X_steps],
            part.Y.to_numpy(dtype=float)[[index]],
        )

    def test_equals_build_sequence_samples(self, sample_superset_frame):
        """Positive: one origin through the core == its row of the split."""
        frame, bundle = _bundle(sample_superset_frame)
        full = build_sequence_samples(bundle, 1, 48, "price_eur_mwh")
        dates, X_steps, Y = self._origin(bundle, index=2)
        one = origin_samples(
            frame,
            bundle.layout,
            FEATURES,
            "price_eur_mwh",
            None,
            dates,
            X_steps,
            Y,
            48,
        )
        np.testing.assert_array_equal(one.encoder[0], full.encoder[2])
        np.testing.assert_array_equal(one.encoder_y[0], full.encoder_y[2])
        np.testing.assert_array_equal(one.decoder[0], full.decoder[2])

    def test_unknown_targets_change_no_input(self, sample_superset_frame):
        """Positive: serving's NaN targets leave encoder and decoder alone."""
        frame, bundle = _bundle(sample_superset_frame)
        dates, X_steps, Y = self._origin(bundle)
        args = (frame, bundle.layout, FEATURES, "price_eur_mwh", None, dates, X_steps)
        known = origin_samples(*args, Y, 24)
        unknown = origin_samples(*args, np.full_like(Y, np.nan), 24)
        np.testing.assert_array_equal(known.encoder, unknown.encoder)
        np.testing.assert_array_equal(known.decoder, unknown.decoder)
        assert np.isnan(unknown.y).all()

    def test_rows_after_the_origin_change_nothing(self, sample_superset_frame):
        """No-leakage: values (incl. forecasts) of the origin's day and later."""
        frame, bundle = _bundle(sample_superset_frame)
        dates, X_steps, Y = self._origin(bundle)
        corrupted = frame.copy()
        later = corrupted["delivery_date"] >= dates[0]
        corrupted.loc[later, ["price_eur_mwh", *FEATURES]] = 1e9
        base = origin_samples(
            frame, bundle.layout, FEATURES, "price_eur_mwh", None, dates, X_steps, Y, 48
        )
        changed = origin_samples(
            corrupted,
            bundle.layout,
            FEATURES,
            "price_eur_mwh",
            None,
            dates,
            X_steps,
            Y,
            48,
        )
        np.testing.assert_array_equal(base.encoder, changed.encoder)
        np.testing.assert_array_equal(base.encoder_y, changed.encoder_y)


class TestFeatureAvailability:
    def test_availability_and_known_future(self, sample_superset_frame):
        """Positive: availability comes from the schema; only calendar is known."""
        _, schema = sample_superset_frame
        availability = feature_availability(
            schema,
            [
                "hour",
                "price_eur_mwh_seasonal_fresh",
                "warsaw__temperature_2m_recent_0h",
            ],
        )
        assert availability == {
            "hour": "known_future",
            "price_eur_mwh_seasonal_fresh": "observed",
            "warsaw__temperature_2m_recent_0h": "observed",
        }
        assert is_known_future(availability["hour"])
        assert not is_known_future(availability["warsaw__temperature_2m_recent_0h"])
        assert not is_known_future(availability["price_eur_mwh_seasonal_fresh"])
