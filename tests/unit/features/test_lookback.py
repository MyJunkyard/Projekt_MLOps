"""Unit tests for features/lookback.py — the history the features of D read."""

import pytest

from src.config.models import FeaturesConfig, TemporalConfig
from src.features.lookback import (
    MARGIN_HOURS,
    encoder_context_hours,
    required_history_hours,
    weather_history_hours,
)


def _features(**areas) -> FeaturesConfig:
    """A feature tree with every leaf disabled except the given ones."""
    raw = {
        "calendar": {
            "basic": {"enabled": False},
            "holiday_adjacent": {"enabled": False},
        },
        "target": {
            "recent": {"enabled": False},
            "rolling": {"enabled": False},
            "derivative": {"enabled": False},
            "seasonal": {"enabled": False},
            "scale": {"enabled": False},
        },
    }
    for area, leaves in areas.items():
        raw.setdefault(area, {}).update(leaves)
    return FeaturesConfig.model_validate(raw)


class TestRequiredHistoryHours:
    """The longest reach over the enabled leaves."""

    def test_price_scale_window_dominates(self):
        """Positive: a 672 h median/MAD of the price needs 672 h + anchor + margin."""
        features = _features(target={"scale": {"enabled": True, "window_hours": 672}})
        assert required_history_hours(features) == 1 + 672 + MARGIN_HOURS

    def test_external_window_starts_at_the_cutoff(self):
        """Positive: an external read back from 10:00 of D-1 (lag 1 h)."""
        features = _features(
            external={
                "load": {
                    "enabled": True,
                    "availability_lag_hours": 1,
                    "recent_hours": [0],
                    "rolling_windows": [100],
                    "seasonal": {"fresh": False, "weekly": False},
                }
            }
        )
        # 12 h origin -> D, + 1 h cutoff period, + 1 h lag, + 100 h window.
        assert required_history_hours(features) == 14 + 100 + MARGIN_HOURS

    def test_stale_and_lag_widen_the_external_reach(self):
        """Positive: each hour of lag or staleness is an hour more history."""

        def load(lag):
            return _features(
                external={
                    "load": {
                        "enabled": True,
                        "availability_lag_hours": lag,
                        "rolling_windows": [500],
                        "seasonal": {"fresh": False, "weekly": False},
                    }
                }
            )

        base = required_history_hours(load(1))
        assert required_history_hours(load(3)) == base + 2
        assert required_history_hours(load(1), stale_hours=6) == base + 6

    def test_seasonal_lags_count_whole_periods(self):
        """Positive: a weekly same-slot lag needs seven days at hourly."""
        features = _features(target={"seasonal": {"enabled": True, "weekly": True}})
        assert required_history_hours(features) == 7 * 24 + MARGIN_HOURS
        weekly = required_history_hours(
            _features(target={"seasonal": {"enabled": True, "extra_periods": [2]}}),
            TemporalConfig(resolution="weekly", horizon=4),
        )
        assert weekly == 2 * 7 * 24 + MARGIN_HOURS

    def test_disabled_leaves_do_not_count(self):
        """Negative: a disabled 672 h leaf adds nothing."""
        features = _features(target={"scale": {"enabled": False, "window_hours": 672}})
        assert required_history_hours(features) == 1 + MARGIN_HOURS

    def test_negative_stale_rejected(self):
        """Negative: staleness cannot be negative."""
        with pytest.raises(ValueError, match="stale_hours"):
            required_history_hours(_features(), stale_hours=-1)


class TestContextHours:
    """The extra history of a sequence model's encoder."""

    def test_encoder_length_rounds_up_to_whole_days(self):
        """Positive: 168 rows are 7 days, 169 rows 8; a tabular model needs none."""
        assert encoder_context_hours(0) == 0
        assert encoder_context_hours(168) == 168
        assert encoder_context_hours(169) == 192

    def test_context_adds_to_both_reaches(self):
        """Positive: every encoder day has the lookback of D before it."""
        features = _features(
            target={"scale": {"enabled": True, "window_hours": 672}},
            weather={"level": {"enabled": True, "rolling_windows": [24]}},
        )
        assert required_history_hours(features, context_hours=168) == (
            required_history_hours(features) + 168
        )
        assert weather_history_hours(features, context_hours=168) == (
            weather_history_hours(features) + 168
        )

    def test_no_weather_stays_zero(self):
        """Negative: the encoder reads no weather when the leaf is disabled."""
        assert weather_history_hours(_features(), context_hours=168) == 0

    def test_negative_values_rejected(self):
        """Negative: neither length can be negative."""
        with pytest.raises(ValueError, match="encoder_length"):
            encoder_context_hours(-1)
        with pytest.raises(ValueError, match="context_hours"):
            required_history_hours(_features(), context_hours=-1)
        with pytest.raises(ValueError, match="context_hours"):
            weather_history_hours(_features(), context_hours=-1)


class TestWeatherHistoryHours:
    """The weather group alone (the forecast API's past_days)."""

    def test_weekly_seasonal_weather(self):
        """Positive: the weekly same-slot weather lag needs seven days."""
        features = _features(
            weather={"level": {"enabled": True, "rolling_windows": [24]}}
        )
        assert weather_history_hours(features) == 7 * 24 + MARGIN_HOURS

    def test_no_weather(self):
        """Negative: disabled weather needs no history."""
        assert weather_history_hours(_features()) == 0

    def test_staleness_widens_the_weather_too(self):
        """Positive: a stale weather leaf is read that much further back."""
        features = _features(
            weather={
                "level": {
                    "enabled": True,
                    "rolling_windows": [500],
                    "seasonal": {"fresh": False, "weekly": False},
                }
            }
        )
        assert required_history_hours(features, stale_hours=6) == (
            required_history_hours(features) + 6
        )
