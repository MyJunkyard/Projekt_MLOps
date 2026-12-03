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
#: - ``forecastable``: trained on archive actuals, but a forecast of the value
#:   exists at the origin (weather). Results using these features assume the
#:   forecast is as good as the actual — the leakage caveat of the
#:   weather experiments lives here, in the metadata.
#: - ``observed``: known only up to the origin (target lags, lagged actual
#:   load/generation/flows).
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
    # Weather (archive actuals; a forecast exists at serving time).
    "weather.level": FamilySpec(
        "forecastable", "weather variables per location ({location}__{variable})"
    ),
    "weather.derivative": FamilySpec(
        "forecastable", "smoothed derivatives of weather variables"
    ),
    # Target history.
    "target.lag": FamilySpec("observed", "lagged target values"),
    "target.rolling": FamilySpec(
        "observed", "trailing rolling statistics of the target"
    ),
    "target.derivative": FamilySpec("observed", "smoothed derivatives of the target"),
    # External actuals, aligned to their real-time publication lag.
    "external.load": FamilySpec("observed", "actual load, availability-lagged"),
    "external.generation": FamilySpec(
        "observed", "actual generation per source, availability-lagged"
    ),
    "external.cross_border": FamilySpec(
        "observed", "net cross-border physical flows, availability-lagged"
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
