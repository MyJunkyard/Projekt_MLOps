"""features/derivatives.py — Smoothed derivative (difference) features.

One recipe serves the price (``target.derivative``) and weather variables
(``weather.derivative``). Raw derivatives amplify noise, so the hourly series
is smoothed with a short trailing rolling mean before differencing. Because
the useful smoothing horizon is not one-size-fits-all, the window is a
*list*: every ``(order, window)`` pair yields its own column, and the run
book selects the variant that works via ``features.select``.

The derivative of the hourly series at hour ``t`` uses values up to ``t``
only; ``features.asof`` reads it at the last hour known at the origin, so a
derivative feature is an exact linear combination of known values — a
pre-computed representation of the recent history, not new information.

Naming is ``{column}_diff_{order}_w{window}`` (e.g.
``price_eur_mwh_diff_1_w3``, ``warsaw__wind_speed_100m_diff_1_w3``) — the
window suffix is mandatory, never implied.
"""

import pandas as pd


def make_derivative_name(column: str, order: int, window: int) -> str:
    """Build the derivative column name for one ``(order, window)`` pair.

    Args:
        column: Name of the source series.
        order: Difference order (1 = velocity, 2 = acceleration).
        window: Rolling-mean window applied before differencing.

    Returns:
        The column name, e.g. ``price_eur_mwh_diff_1_w3``.
    """
    return f"{column}_diff_{order}_w{window}"


def smoothed_derivative(series: pd.Series, order: int, window: int) -> pd.Series:
    """Smooth with a trailing rolling mean, then difference ``order`` steps back.

    Args:
        series: Series on a regular grid, sorted by time.
        order: Difference order (steps back).
        window: Trailing rolling-mean window (``min_periods=1``).

    Returns:
        The derivative series, aligned with ``series``; the value at ``t``
        uses values up to ``t`` only.
    """
    smoothed = series.rolling(window=window, min_periods=1).mean()
    return smoothed.diff(order)
