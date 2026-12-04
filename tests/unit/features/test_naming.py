"""Unit tests for ``features/naming.py`` — name construction and round trips."""

import pytest

from src.features.naming import (
    make_recent_name,
    make_rolling_name,
    make_seasonal_fresh_name,
    make_seasonal_lag_name,
    make_seasonal_week_name,
    parse_recent_name,
    parse_rolling_name,
    parse_seasonal_lag_name,
)


class TestRecentName:
    @pytest.mark.parametrize(
        ("source", "hours"), [("price_eur_mwh", 0), ("load_mw", 23), ("a__b", 5)]
    )
    def test_round_trip(self, source, hours):
        name = make_recent_name(source, hours)
        assert parse_recent_name(name) == (source, hours)

    def test_format(self):
        assert make_recent_name("load_mw", 2) == "load_mw_recent_2h"

    def test_negative_offset_rejected(self):
        with pytest.raises(ValueError, match=">= 0"):
            make_recent_name("x", -1)

    def test_parse_rejects_other_names(self):
        with pytest.raises(ValueError):
            parse_recent_name("load_mw_lag1h")


class TestRollingName:
    @pytest.mark.parametrize("stat", ["mean", "std"])
    def test_round_trip(self, stat):
        name = make_rolling_name("price_eur_mwh", stat, 168)
        assert name == f"price_eur_mwh_rolling_{stat}_168h"
        assert parse_rolling_name(name) == ("price_eur_mwh", stat, 168)

    def test_unknown_stat_rejected(self):
        with pytest.raises(ValueError, match="stat"):
            make_rolling_name("x", "max", 24)


class TestSeasonalNames:
    def test_fresh_and_week(self):
        assert make_seasonal_fresh_name("load_mw") == "load_mw_seasonal_fresh"
        assert make_seasonal_week_name("load_mw") == "load_mw_seasonal_week"

    @pytest.mark.parametrize(
        ("resolution", "suffix"), [("hourly", "d"), ("daily", "d"), ("weekly", "w")]
    )
    def test_lag_suffix_follows_the_period(self, resolution, suffix):
        name = make_seasonal_lag_name("x", 3, resolution)
        assert name == f"x_seasonal_lag_3{suffix}"
        assert parse_seasonal_lag_name(name) == ("x", 3)

    def test_lag_must_be_positive(self):
        with pytest.raises(ValueError, match=">= 1"):
            make_seasonal_lag_name("x", 0, "hourly")

    def test_unknown_resolution_rejected(self):
        with pytest.raises(ValueError, match="resolution"):
            make_seasonal_lag_name("x", 2, "monthly")
