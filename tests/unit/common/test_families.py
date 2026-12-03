"""Unit tests for the feature-family registry (``common/families.py``)."""

from typing import get_args

import pytest

from src.common.families import (
    CONFIGLESS_FEATURE_FAMILIES,
    FAMILIES,
    FEATURE_FAMILIES,
    KNOWN_AVAILABILITIES,
    Availability,
    availability_of,
    is_known_future,
)
from src.config.models import FeatureLeaf, FeaturesConfig


class TestRegistryContract:
    """The registry is the single source of family names and availability."""

    def test_every_family_is_described(self):
        """Positive: every entry explains what it contains."""
        assert all(spec.description.strip() for spec in FAMILIES.values())

    def test_feature_families_have_valid_availability(self):
        """Positive: every feature family has a known availability value."""
        valid = set(get_args(Availability))
        for name in FEATURE_FAMILIES:
            assert FAMILIES[name].availability in valid, name

    def test_non_feature_families_have_no_availability(self):
        """Positive: identifier/target/meta are not model inputs."""
        for name in ("base", "target", "meta"):
            assert FAMILIES[name].availability is None
            assert name not in FEATURE_FAMILIES

    def test_known_availabilities_are_valid(self):
        """Positive: the known-future set uses registered values only."""
        assert set(get_args(Availability)) >= KNOWN_AVAILABILITIES

    def test_holiday_adjacent_is_known_future(self):
        """Positive: splitting calendar families keeps both known-future."""
        assert availability_of("calendar.basic") == "known_future"
        assert availability_of("calendar.holiday_adjacent") == "known_future"


class TestAvailabilityOf:
    def test_unknown_family_raises(self):
        """Negative: an unregistered name fails with the registry listed."""
        with pytest.raises(ValueError, match="Registered families"):
            availability_of("calendar")


class TestIsKnownFuture:
    @pytest.mark.parametrize("value", ["known_future", "forecastable"])
    def test_known(self, value):
        """Positive: calendar-like and weather-like inputs are known."""
        assert is_known_future(value)

    @pytest.mark.parametrize("value", ["observed", None])
    def test_not_known(self, value):
        """Negative: observed inputs and non-features are not known."""
        assert not is_known_future(value)


def _config_leaves() -> set[str]:
    """Dotted names ``<area>.<leaf>`` of every feature config leaf."""
    leaves: set[str] = set()
    for area, area_field in FeaturesConfig.model_fields.items():
        area_model = area_field.annotation
        if not isinstance(area_model, type):
            continue  # ``select`` (an optional selection, not an area)
        for leaf, leaf_field in area_model.model_fields.items():
            leaf_model = leaf_field.annotation
            if isinstance(leaf_model, type) and issubclass(leaf_model, FeatureLeaf):
                leaves.add(f"{area}.{leaf}")
    return leaves


class TestConfigMirrorsFamilies:
    """``features.<area>.<leaf>`` and the family registry are one structure."""

    def test_every_config_leaf_is_a_registered_family(self):
        """Positive: each config leaf produces the family of the same name."""
        assert _config_leaves() <= FEATURE_FAMILIES

    def test_every_feature_family_has_a_config_leaf(self):
        """Positive: only the documented exceptions have no config leaf."""
        assert FEATURE_FAMILIES - _config_leaves() == CONFIGLESS_FEATURE_FAMILIES
