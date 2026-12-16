"""``modeling.sequence`` — the sequence-model contract helpers."""

from dataclasses import replace
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from src.common.families import is_known_future
from src.config.models import PipelineConfig
from src.modeling.bundle import build_horizon_bundle
from src.modeling.sequence import (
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
        from src.modeling.horizon import step_layout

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


# ---------------------------------------------------------------------------
# Row grid + windows per batch: equal to the per-origin gather it replaced
# ---------------------------------------------------------------------------


def _reference_windows(frame, layout, target_lag, origin_dates, length):
    """The previous ``origin_samples`` encoder: gather, mask, pandas fill."""
    from src.common.clock import (
        DAYS_PER_PERIOD,
        DELIVERY_DATE_COL,
        SLOT_COL,
        SLOTS_PER_DAY,
        fresh_lag,
    )

    spp = SLOTS_PER_DAY if layout.resolution == "hourly" else 1
    period = pd.Timedelta(days=DAYS_PER_PERIOD[layout.resolution])
    keyed = frame.set_index([DELIVERY_DATE_COL, SLOT_COL]).sort_index()
    dates = pd.DatetimeIndex(keyed.index.get_level_values(0).unique())
    all_dates = pd.date_range(dates.min(), dates.max(), freq=period)
    grid = keyed.reindex(
        pd.MultiIndex.from_product(
            [all_dates, range(spp)], names=[DELIVERY_DATE_COL, SLOT_COL]
        )
    )
    grid_X = grid[FEATURES].to_numpy(dtype=float)
    grid_y = grid["price_eur_mwh"].to_numpy(dtype=float)
    grid_slots = np.tile(np.arange(spp), len(all_dates))
    first = all_dates.get_indexer(pd.DatetimeIndex(origin_dates)) * spp
    offsets = np.arange(-length, 0)
    positions = first[:, None] + offsets[None, :]
    inside = positions >= 0
    safe = np.where(inside, positions, 0)
    encoder = np.where(inside[..., None], grid_X[safe], np.nan)
    encoder_y = np.where(inside, grid_y[safe], np.nan)
    known = fresh_lag(layout.resolution, grid_slots[safe], target_lag)
    encoder_y = np.where(-(offsets // spp)[None, :] >= known, encoder_y, np.nan)

    def fill(values):
        shape = values.shape
        flat = values.reshape(shape[0], shape[1], -1)
        out = np.empty_like(flat)
        for i in range(shape[0]):
            out[i] = pd.DataFrame(flat[i]).ffill().bfill().to_numpy()
        return out.reshape(shape)

    return fill(encoder), fill(encoder_y)


def _with_gaps(frame):
    """A copy with missing values: single hours, a whole day, a column run."""
    gappy = frame.copy()
    rng = np.random.default_rng(7)
    rows = rng.choice(len(gappy), size=len(gappy) // 10, replace=False)
    gappy.loc[gappy.index[rows], FEATURES[1]] = np.nan
    gappy.loc[gappy.index[rows[::3]], "price_eur_mwh"] = np.nan
    day = gappy["delivery_date"] == gappy["delivery_date"].unique()[5]
    gappy.loc[day, FEATURES + ["price_eur_mwh"]] = np.nan
    gappy.loc[gappy.index[100:160], FEATURES[2]] = np.nan
    return gappy


class TestRowGridEquivalence:
    """``batch`` / ``encoder`` equal the previous per-origin windows exactly."""

    @pytest.mark.parametrize("gaps", [False, True])
    @pytest.mark.parametrize("length", [24, 48, 200])
    def test_hourly_splits(self, sample_superset_frame, gaps, length):
        """Positive: every split, gaps, windows reaching before the data."""
        frame, bundle = _bundle(sample_superset_frame)
        if gaps:
            frame = _with_gaps(frame)
            bundle = replace(bundle, frame=frame)
        for split in (0, 1, 2):
            samples = build_sequence_samples(bundle, split, length, "price_eur_mwh")
            dates = pd.DatetimeIndex(bundle.parts[split].origin_dates)
            enc, enc_y = _reference_windows(
                frame, bundle.layout, None, dates, length
            )
            np.testing.assert_array_equal(samples.encoder, enc)
            np.testing.assert_array_equal(samples.encoder_y, enc_y)

    def test_daily_masked_target(self, sample_superset_frame):
        """Positive: a load-weighted daily target hides the unpublished period."""
        from src.modeling.horizon import step_layout

        frame, bundle = _bundle(sample_superset_frame)
        daily = replace(bundle, layout=step_layout("daily", 1), target_lag=1)
        samples = build_sequence_samples(daily, 1, 5, "price_eur_mwh")
        dates = pd.DatetimeIndex(daily.parts[1].origin_dates)
        enc, enc_y = _reference_windows(frame, daily.layout, 1, dates, 5)
        np.testing.assert_array_equal(samples.encoder, enc)
        np.testing.assert_array_equal(samples.encoder_y, enc_y)
        assert not samples.known_mask[-1]

    def test_origin_missing_from_the_frame(self, sample_superset_frame):
        """Edge: an origin outside the grid gets an all-NaN encoder."""
        frame, bundle = _bundle(sample_superset_frame)
        part = bundle.parts[1]
        last = pd.Timestamp(frame["delivery_date"].max())
        late = pd.DatetimeIndex([last + pd.Timedelta(days=30)])
        samples = origin_samples(
            frame, bundle.layout, FEATURES, "price_eur_mwh", None, late,
            [X.iloc[[0]].reset_index(drop=True) for X in part.X_steps],
            part.Y.to_numpy(dtype=float)[[0]], 24,
        )
        enc, enc_y = _reference_windows(frame, bundle.layout, None, late, 24)
        np.testing.assert_array_equal(samples.encoder, enc)
        assert np.isnan(samples.encoder).all()

    def test_batch_equals_rows_of_the_full_set(self, sample_superset_frame):
        """Positive: any index selects the same windows as materialising all."""
        frame, bundle = _bundle(sample_superset_frame)
        samples = build_sequence_samples(bundle, 0, 48, "price_eur_mwh")
        index = np.array([4, 0, 2])
        enc, enc_y, dec, y = samples.batch(index)
        np.testing.assert_array_equal(enc, samples.encoder[index])
        np.testing.assert_array_equal(enc_y, samples.encoder_y[index])
        np.testing.assert_array_equal(dec, samples.decoder[index])
        np.testing.assert_array_equal(y, samples.y[index])

    def test_rows_are_stored_once(self, sample_superset_frame):
        """Positive: overlapping encoders share rows instead of copying them."""
        _, bundle = _bundle(sample_superset_frame)
        samples = build_sequence_samples(bundle, 0, 72, "price_eur_mwh")
        assert len(samples) > 3
        assert samples.rows.shape[0] < len(samples) * samples.encoder_length
        assert samples.encoder.shape == (len(samples), 72, len(FEATURES))


class TestFillAlongTime:
    """The vectorised fill equals ``ffill().bfill()`` per sample."""

    def test_matches_pandas(self):
        """Positive: leading, inner, trailing and all-NaN runs."""
        from src.modeling.sequence import _fill_along_time

        rng = np.random.default_rng(0)
        values = rng.normal(size=(6, 9, 4))
        values[rng.random(values.shape) < 0.4] = np.nan
        values[0, :, 0] = np.nan
        values[1, :3, :] = np.nan
        values[2, -3:, :] = np.nan
        expected = np.stack(
            [pd.DataFrame(v).ffill().bfill().to_numpy() for v in values]
        )
        np.testing.assert_array_equal(_fill_along_time(values.copy()), expected)
        flat = values[..., 1]
        np.testing.assert_array_equal(
            _fill_along_time(flat.copy()),
            np.stack([pd.Series(v).ffill().bfill().to_numpy() for v in flat]),
        )

    def test_without_gaps_unchanged(self):
        """Positive: nothing to fill returns the input."""
        from src.modeling.sequence import _fill_along_time

        values = np.arange(12.0).reshape(2, 3, 2)
        assert _fill_along_time(values) is values


class TestFromWindows:
    def test_windows_are_returned_as_given(self):
        """Positive: finished windows keep their NaN (no mask, no fill)."""
        from src.modeling.sequence import SequenceSamples

        encoder = np.arange(24.0).reshape(2, 3, 4)
        encoder[0, 0, 1] = np.nan
        encoder_y = np.array([[1.0, np.nan, 3.0], [4.0, 5.0, 6.0]])
        samples = SequenceSamples.from_windows(
            encoder, encoder_y, np.zeros((2, 2, 4)), np.ones((2, 2)), list("abcd")
        )
        np.testing.assert_array_equal(samples.encoder, encoder)
        np.testing.assert_array_equal(samples.encoder_y, encoder_y)
        assert len(samples) == 2 and samples.encoder_length == 3
        assert samples.horizon == 2
