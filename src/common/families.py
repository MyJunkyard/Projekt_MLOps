"""common/families.py — Feature-family registry (selection unit + availability).

Every column of a pipeline frame belongs to exactly one **family**. A family
answers two questions that must never be inferred from a column name:

- **What does an experiment select?** ``features.select.families`` names
  leaf families exactly — no prefixes, no aliases. A new kind of feature
  always gets a new family, so an existing selection can never pick it up
  by accident.
- **When is the value known?** Each feature family carries an
  :data:`Availability`, which sequence models (TFT) use to split
  known-future from observed inputs and which a serving request schema can
  use to decide which inputs the caller must supply for future steps.

Adding a feature kind = adding one :data:`FAMILIES` entry plus the config
leaf ``features.<area>.<leaf>`` of the same dotted name, which produces it.
Families of non-feature columns (identifier, target, bookkeeping) have no
availability.

Strict leaf: stdlib only, so ``common/schema.py`` and ``config`` can import it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

#: When a feature value is known relative to the forecast origin.
#:
#: - ``known_future``: known for every future step at the origin (calendar,
#:   forecast step index).
#: - ``forecastable``: an official forecast of the value exists at the origin
#:   (e.g. a day-ahead load forecast); trained on the forecast as issued.
#: - ``observed``: known only up to the origin (price history, actual
#:   load/generation/flows and weather observations before the cutoff).
Availability = Literal["known_future", "forecastable", "observed"]

#: Availabilities a sequence model treats as known for future steps.
KNOWN_AVAILABILITIES: frozenset[str] = frozenset({"known_future", "forecastable"})


@dataclass(frozen=True)
class FamilySpec:
    """Registry entry for one family.

    Attributes:
        availability: When a value is known (``None`` for non-feature
            families: identifier, target, bookkeeping).
        description: What the family contains.
    """

    availability: Availability | None
    description: str


#: The family registry. Names are dotted ``area.kind``; selection matches the
#: full name exactly.
FAMILIES: dict[str, FamilySpec] = {
    # Non-feature columns.
    "base": FamilySpec(None, "row identifier (timestamp)"),
    "target": FamilySpec(None, "prediction target"),
    "meta": FamilySpec(None, "bookkeeping columns excluded from X (is_imputed)"),
    # Calendar.
    "calendar.basic": FamilySpec(
        "known_future",
        "hour, day of week, month, week of year, holiday and workday flags",
    ),
    "calendar.holiday_adjacent": FamilySpec(
        "known_future",
        "distance to the nearest holidays and long-weekend context",
    ),
    # Weather observations up to the publication cutoff of the origin.
    "weather.level": FamilySpec(
        "observed",
        "weather per location ({location}__{variable}): recent values, rolling "
        "means and same-slot lags known at the origin",
    ),
    "weather.derivative": FamilySpec(
        "observed", "smoothed weather derivatives at the publication cutoff"
    ),
    # Price history known at the origin (every price of D-1).
    "target.recent": FamilySpec(
        "observed", "the last known prices before the origin's known end"
    ),
    "target.rolling": FamilySpec(
        "observed", "rolling statistics of the price ending at the known end"
    ),
    "target.derivative": FamilySpec(
        "observed", "smoothed price derivatives at the known end"
    ),
    "target.seasonal": FamilySpec(
        "observed", "same-slot prices of earlier periods (freshest, weekly, extra)"
    ),
    "target.scale": FamilySpec(
        "observed",
        "rolling median and MAD of the price at the known end (normalisation "
        "statistics of model.target_transform)",
    ),
    # External actuals up to their publication cutoff.
    "external.load": FamilySpec(
        "observed",
        "actual load: recent values, rolling means and same-slot lags known at "
        "the origin",
    ),
    "external.generation": FamilySpec(
        "observed", "actual generation per source, known at the origin"
    ),
    "external.cross_border": FamilySpec(
        "observed", "net cross-border physical flows, known at the origin"
    ),
    "external.relative": FamilySpec(
        "observed",
        "external series relative to their own rolling window: deviation from "
        "the rolling mean and rolling z-score at the cutoff",
    ),
    "external.residual": FamilySpec(
        "observed",
        "residual load (load - wind - solar) and the wind + solar share of load, "
        "known at the origin",
    ),
    "external.residual_relative": FamilySpec(
        "observed",
        "external.residual features as (value - rolling median) / rolling MAD "
        "of their series at the cutoff",
    ),
    # Day-ahead forecasts for the target hour (lead 0; target-aligned).
    "forecast.weather": FamilySpec(
        "forecastable",
        "weather forecasts for the target hour per location (Open-Meteo "
        "Previous Runs, pinned model and lead): variables, wind cube, solar proxy",
    ),
    "forecast.load": FamilySpec(
        "forecastable",
        "ENTSO-E day-ahead load forecast for the target hour and its deviation "
        "from the actual load's trailing mean",
    ),
    "forecast.implied": FamilySpec(
        "forecastable",
        "implied wind/solar generation forecast (forecast proxy x trailing "
        "capacity factor) and the implied residual-load deviation",
    ),
    # Produced by temporal.strategy, not by a features.* leaf.
    "horizon": FamilySpec("known_future", "forecast step 1..H of a shared model"),
}

#: Feature families with no ``features.<area>.<leaf>`` config leaf. Every
#: other feature family is produced by exactly the config leaf of the same
#: dotted name (pinned by ``tests/unit/common/test_families.py``).
CONFIGLESS_FEATURE_FAMILIES: frozenset[str] = frozenset({"horizon"})

#: Leaf families that hold model features (have an availability).
FEATURE_FAMILIES: frozenset[str] = frozenset(
    name for name, spec in FAMILIES.items() if spec.availability is not None
)


def availability_of(family: str) -> Availability | None:
    """Return the registered availability of ``family``.

    Args:
        family: A family name.

    Returns:
        The family's availability (``None`` for non-feature families).

    Raises:
        ValueError: If ``family`` is not registered.
    """
    try:
        return FAMILIES[family].availability
    except KeyError:
        raise ValueError(
            f"Unknown feature family {family!r}. Registered families: "
            f"{sorted(FAMILIES)} — add new kinds of features to "
            "src/common/families.py:FAMILIES."
        ) from None


def is_known_future(availability: str | None) -> bool:
    """Whether a column with this availability is a known-future input.

    Args:
        availability: A column's availability (``None`` for non-features).

    Returns:
        ``True`` for ``known_future`` and ``forecastable``.
    """
    return availability in KNOWN_AVAILABILITIES
