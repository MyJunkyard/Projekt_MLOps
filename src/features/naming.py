"""
features/naming.py — Single home for feature-name construction/parsing.

Every feature-name string in the project is built here and only here.
Blocks call the ``make_*`` constructors; tests (and only tests) may use
the ``parse_*`` round-trip helpers. Consumers must never regex column
names — they query the :class:`~src.common.schema.FeatureSchema`
metadata instead. The parse helpers exist so a property test can pin
``make ↔ parse`` agreement, keeping the two sides from drifting apart.

Conventions (pinned by ``tests/unit/features/test_naming.py``):

- ``lag_{p}h`` — target lag, p hours back.
- ``rolling_{stat}_{w}h`` — trailing rolling statistic of the target.
- ``{col}_lag{L}h`` — availability-lagged external column (e.g.
  ``load_mw_lag1h``): the value of ``col`` as it was known L hours
  before the row's timestamp. Distinct from ``lag_{p}h`` (target lags)
  so the two mechanisms stay distinguishable in contracts.
- ``{location}__{variable}`` — weather (Workstream 3, decision D9;
  kept in ``ingestion/weather/naming.py`` — this module does not
  duplicate it).
"""

from __future__ import annotations

import re

# ---------------------------------------------------------------------------
# Target lag / rolling names (existing WS2 convention, now centralized)
# ---------------------------------------------------------------------------

_RESOLUTION_SUFFIX: dict[str, str] = {"hourly": "h", "daily": "d", "weekly": "w"}

_LAG_RE = re.compile(r"^lag_(\d+)([hdw])$")
_ROLLING_RE = re.compile(r"^rolling_(mean|std)_(\d+)([hdw])$")


def make_lag_name(period: int, resolution: str = "hourly") -> str:
    """``lag_{p}{suffix}`` — target lag name with resolution suffix.

    Default ``resolution="hourly"`` keeps the existing ``lag_{p}h``
    convention and every existing column name/test unchanged.
    """
    if resolution not in _RESOLUTION_SUFFIX:
        raise ValueError(
            f"resolution must be one of {sorted(_RESOLUTION_SUFFIX)}, "
            f"got {resolution!r}"
        )
    suffix = _RESOLUTION_SUFFIX[resolution]
    return f"lag_{period}{suffix}"


#: Suffix → resolution name mapping (reverse of _RESOLUTION_SUFFIX).
_SUFFIX_TO_RESOLUTION: dict[str, str] = {
    v: k for k, v in _RESOLUTION_SUFFIX.items()
}


def parse_lag_name(name: str) -> tuple[int, str]:
    """Parse ``lag_{p}{suffix}`` back to ``(period, resolution)``.

    Raises:
        ValueError: If the name does not match the pattern.
    """
    match = _LAG_RE.match(name)
    if not match:
        raise ValueError(
            f"{name!r} is not a 'lag_<p><suffix>'-style name"
        )
    return int(match.group(1)), _SUFFIX_TO_RESOLUTION[match.group(2)]


def make_rolling_name(
    stat: str, window: int, resolution: str = "hourly"
) -> str:
    """``rolling_{stat}_{w}{suffix}`` — rolling statistic name.

    Default ``resolution="hourly"`` keeps the existing
    ``rolling_{stat}_{w}h`` convention.
    """
    if stat not in ("mean", "std"):
        raise ValueError(f"stat must be 'mean' or 'std', got {stat!r}")
    if resolution not in _RESOLUTION_SUFFIX:
        raise ValueError(
            f"resolution must be one of {sorted(_RESOLUTION_SUFFIX)}, "
            f"got {resolution!r}"
        )
    suffix = _RESOLUTION_SUFFIX[resolution]
    return f"rolling_{stat}_{window}{suffix}"


def parse_rolling_name(name: str) -> tuple[str, int, str]:
    """Parse ``rolling_{stat}_{w}{suffix}`` back to ``(stat, window, resolution)``.

    Raises:
        ValueError: If the name does not match the pattern.
    """
    match = _ROLLING_RE.match(name)
    if not match:
        raise ValueError(
            f"{name!r} is not a 'rolling_<stat>_<w><suffix>'-style name"
        )
    return match.group(1), int(match.group(2)), _SUFFIX_TO_RESOLUTION[match.group(3)]


# ---------------------------------------------------------------------------
# Availability-lagged external columns (WS4)
# ---------------------------------------------------------------------------

_AVAILABILITY_LAG_RE = re.compile(r"^(.+)_lag(\d+)h$")


def make_availability_lag_name(col: str, lag_hours: int) -> str:
    """``{col}_lag{L}h`` — availability-lagged external column name.

    Args:
        col: Raw external column name (e.g. ``load_mw``, ``wind_mw``).
        lag_hours: Publication lag in hours (≥ 1).

    Raises:
        ValueError: If ``lag_hours`` < 1 (a 0-hour "lag" would be the raw
            column itself — the leaky form this mechanism exists to
            prevent).
    """
    if lag_hours < 1:
        raise ValueError(
            f"availability lag must be >= 1 hour, got {lag_hours} "
            f"(for {col!r})"
        )
    return f"{col}_lag{lag_hours}h"


def parse_availability_lag_name(name: str) -> tuple[str, int]:
    """Parse ``{col}_lag{L}h`` back to ``(col, L)``.

    Raises:
        ValueError: If the name does not match the pattern.
    """
    match = _AVAILABILITY_LAG_RE.match(name)
    if not match:
        raise ValueError(
            f"{name!r} is not a '<col>_lag<L>h'-style name"
        )
    return match.group(1), int(match.group(2))
