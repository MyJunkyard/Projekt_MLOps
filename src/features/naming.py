"""features/naming.py — Single home for feature-name construction/parsing.

Every feature-name string in the project is built here and only here.
Blocks call the ``make_*`` constructors; tests (and only tests) may use
the ``parse_*`` round-trip helpers. Consumers must never regex column
names — they query the :class:`~src.common.schema.FeatureSchema`
metadata instead. The parse helpers exist so a property test can pin
``make ↔ parse`` agreement, keeping the two sides from drifting apart.

Every feature of an observed series is named after the series (``source``:
the target column, a raw external such as ``load_mw``, or a weather column
``{location}__{variable}``). Conventions (pinned by
``tests/unit/features/test_naming.py``):

- ``{source}_recent_{k}h`` — the value ``k`` hours before the series' last
  known hour at the origin.
- ``{source}_rolling_{stat}_{w}h`` — rolling ``mean``/``std`` over the ``w``
  hours ending at the last known hour.
- ``{source}_seasonal_fresh`` — the freshest same-slot value known at the
  origin.
- ``{source}_seasonal_week`` — the same slot one week earlier.
- ``{source}_seasonal_lag_{k}{d|w}`` — the same slot ``k`` periods earlier
  (days at hourly/daily resolution, weeks at weekly).
- ``{source}_diff_{n}_w{w}`` — smoothed derivatives (built in
  ``features/derivatives.py``).
"""

from __future__ import annotations

import re

#: Suffix of a period lag per resolution (hourly and daily step in days).
_PERIOD_SUFFIX: dict[str, str] = {"hourly": "d", "daily": "d", "weekly": "w"}

_RECENT_RE = re.compile(r"^(.+)_recent_(\d+)h$")
#: Rolling statistics with a column-name form (``make_rolling_name``).
ROLLING_STATS = ("mean", "std", "median", "mad")

_ROLLING_RE = re.compile(r"^(.+)_rolling_(mean|std|median|mad)_(\d+)h$")
_SEASONAL_LAG_RE = re.compile(r"^(.+)_seasonal_lag_(\d+)([dw])$")

SEASONAL_FRESH_SUFFIX = "_seasonal_fresh"
SEASONAL_WEEK_SUFFIX = "_seasonal_week"


def make_recent_name(source: str, hours_back: int) -> str:
    """``{source}_recent_{k}h`` — a recent value before the last known hour.

    Args:
        source: Series name.
        hours_back: Offset before the last known hour (>= 0).

    Returns:
        The column name.

    Raises:
        ValueError: If ``hours_back`` is negative.
    """
    if hours_back < 0:
        raise ValueError(f"hours_back must be >= 0, got {hours_back}")
    return f"{source}_recent_{hours_back}h"


def parse_recent_name(name: str) -> tuple[str, int]:
    """Parse ``{source}_recent_{k}h`` back to ``(source, k)``.

    Raises:
        ValueError: If the name does not match the pattern.
    """
    match = _RECENT_RE.match(name)
    if not match:
        raise ValueError(f"{name!r} is not a '<source>_recent_<k>h'-style name")
    return match.group(1), int(match.group(2))


def make_rolling_name(source: str, stat: str, window_hours: int) -> str:
    """``{source}_rolling_{stat}_{w}h`` — a rolling statistic ending at the cutoff.

    Args:
        source: Series name.
        stat: One of :data:`ROLLING_STATS`.
        window_hours: Window length in hours.

    Returns:
        The column name.

    Raises:
        ValueError: If ``stat`` is unknown.
    """
    if stat not in ROLLING_STATS:
        raise ValueError(f"stat must be one of {ROLLING_STATS}, got {stat!r}")
    return f"{source}_rolling_{stat}_{window_hours}h"


def make_normalised_name(feature: str, window_hours: int) -> str:
    """``{feature}_rel{w}h`` — a feature in units of its series' rolling median/MAD.

    Args:
        feature: Name of the feature column being normalised.
        window_hours: Window of the median/MAD in hours.

    Returns:
        The column name.
    """
    return f"{feature}_rel{window_hours}h"


#: Relative-feature kinds (``features.external.relative``).
RELATIVE_KINDS = ("dev", "z")


def make_relative_name(source: str, kind: str, window_hours: int) -> str:
    """``{source}_{kind}_{w}h`` — a series relative to its rolling window.

    ``dev`` is the value at the cutoff minus the rolling mean; ``z`` that
    deviation over the rolling std.

    Args:
        source: Series name.
        kind: One of :data:`RELATIVE_KINDS`.
        window_hours: Window length in hours.

    Returns:
        The column name.

    Raises:
        ValueError: If ``kind`` is unknown.
    """
    if kind not in RELATIVE_KINDS:
        raise ValueError(f"kind must be one of {RELATIVE_KINDS}, got {kind!r}")
    return f"{source}_{kind}_{window_hours}h"


def parse_rolling_name(name: str) -> tuple[str, str, int]:
    """Parse ``{source}_rolling_{stat}_{w}h`` back to ``(source, stat, w)``.

    Raises:
        ValueError: If the name does not match the pattern.
    """
    match = _ROLLING_RE.match(name)
    if not match:
        raise ValueError(
            f"{name!r} is not a '<source>_rolling_<stat>_<w>h'-style name"
        )
    return match.group(1), match.group(2), int(match.group(3))


def make_seasonal_fresh_name(source: str) -> str:
    """``{source}_seasonal_fresh`` — the freshest known same-slot value."""
    return f"{source}{SEASONAL_FRESH_SUFFIX}"


def make_seasonal_week_name(source: str) -> str:
    """``{source}_seasonal_week`` — the same slot one week earlier."""
    return f"{source}{SEASONAL_WEEK_SUFFIX}"


def make_seasonal_lag_name(source: str, periods: int, resolution: str) -> str:
    """``{source}_seasonal_lag_{k}{d|w}`` — the same slot ``k`` periods earlier.

    Args:
        source: Series name.
        periods: Lag in periods (>= 1).
        resolution: ``"hourly"``, ``"daily"`` or ``"weekly"``.

    Returns:
        The column name.

    Raises:
        ValueError: If ``periods`` < 1 or the resolution is unknown.
    """
    if periods < 1:
        raise ValueError(f"seasonal lag must be >= 1 period, got {periods}")
    if resolution not in _PERIOD_SUFFIX:
        raise ValueError(
            f"resolution must be one of {sorted(_PERIOD_SUFFIX)}, got {resolution!r}"
        )
    return f"{source}_seasonal_lag_{periods}{_PERIOD_SUFFIX[resolution]}"


def parse_seasonal_lag_name(name: str) -> tuple[str, int]:
    """Parse ``{source}_seasonal_lag_{k}{d|w}`` back to ``(source, k)``.

    Raises:
        ValueError: If the name does not match the pattern.
    """
    match = _SEASONAL_LAG_RE.match(name)
    if not match:
        raise ValueError(
            f"{name!r} is not a '<source>_seasonal_lag_<k><d|w>'-style name"
        )
    return match.group(1), int(match.group(2))
