"""``training.sequence`` — the sequence-model contract helpers."""

from unittest import mock

import numpy as np
import pandas as pd

from src.common.families import is_known_future
from src.training.sequence import (
    feature_availability,
    history_before,
    is_native_horizon,
    predict_sequence,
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


class TestHistory:
    def _clean(self):
        ts = pd.date_range("2024-01-01", periods=10, freq="h", tz="UTC")
        return pd.DataFrame(
            {"timestamp": ts, "f": np.arange(10.0), "y": np.arange(10.0)}
        )

    def test_rows_strictly_before_window(self):
        """Positive: history ends right before the first eval row."""
        clean = self._clean()
        mask = np.array([False] * 6 + [True] * 4)
        hist = history_before(clean, mask, ["f"], "y")
        assert list(hist["f"]) == [0, 1, 2, 3, 4, 5]
        assert list(hist.columns) == ["timestamp", "f", "y"]
        assert len(history_before(clean, mask, ["f"], "y", n_rows=2)) == 2

    def test_empty_window(self):
        """Negative: no eval rows -> empty history."""
        clean = self._clean()
        assert history_before(clean, np.zeros(10, bool), ["f"], "y").empty

    def test_predict_sequence_passes_context(self):
        """Positive: eval rows, timestamps, history and actuals are passed."""
        clean = self._clean()
        mask = np.array([False] * 6 + [True] * 4)
        model = mock.Mock()
        model.predict.return_value = np.zeros(4)
        predict_sequence(model, clean, mask, ["f"], "y")
        kwargs = model.predict.call_args.kwargs
        assert len(kwargs["history"]) == 6
        assert list(kwargs["y"]) == [6.0, 7.0, 8.0, 9.0]
        assert kwargs["mode"] == "step1"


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
