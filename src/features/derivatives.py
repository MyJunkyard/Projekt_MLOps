"""features/derivatives.py — Smoothed derivative (difference) features.

One recipe serves the target (``target.derivative``) and weather variables
(``weather.derivative``). Raw derivatives amplify noise, so each source
column is smoothed with a short trailing rolling mean before differencing.
Because the useful smoothing horizon is not one-size-fits-all, the window
is a *list*: every ``(order, window)`` pair yields its own column, and the
run book selects the variant that works via ``features.select``
(EXP-008/009).

**Time anchor.** Weather derivatives use the source column as-is (weather at
``t`` is a forecastable input, like ``weather.level``). Target derivatives
are shifted by ``TARGET_ORIGIN_OFFSET`` first, so a row never sees its own
target: ``price_eur_mwh_diff_1_w3`` of row ``t`` equals
``(y_{t-1} - y_{t-4}) / 3``. Target derivatives are therefore exact linear
combinations of lags ``1 .. w + n`` — a pre-computed representation of the
recent history, not new information.

Naming is ``{column}_diff_{order}_w{window}`` (e.g.
``price_eur_mwh_diff_1_w3``, ``warsaw__wind_speed_100m_diff_1_w3``) — the
window suffix is mandatory, never implied. A bare ``price_diff_1`` would be
ambiguous the moment a second window exists, so it is never produced.
"""

import pandas as pd

from src.features.lags import TARGET_ORIGIN_OFFSET


def make_derivative_name(column: str, order: int, window: int) -> str:
    """Build the derivative column name for one ``(order, window)`` pair.

    Args:
        column: Name of the source column.
        order: Difference order (1 = velocity, 2 = acceleration).
        window: Rolling-mean window applied before differencing.

    Returns:
        The column name, e.g. ``price_eur_mwh_diff_1_w3``.
    """
    return f"{column}_diff_{order}_w{window}"


def add_derivative_features_for_columns(
    df: pd.DataFrame,
    columns: list[str],
    order: list[int],
    smooth_windows: list[int],
    *,
    shift: int = 0,
) -> pd.DataFrame:
    """Add smoothed derivatives of each column in ``columns``.

    Each column is shifted ``shift`` steps back, smoothed with a trailing
    rolling mean (``min_periods=1``) per window, then differenced ``n``
    steps back per order. Row ``t`` uses values up to ``t - shift`` and never
    future ones.

    Args:
        df: DataFrame sorted by ``timestamp`` (differences are
            order-dependent).
        columns: Source columns to differentiate.
        order: Difference orders (1 = velocity, 2 = acceleration).
        smooth_windows: Rolling-mean windows applied before differencing,
            one column per window.
        shift: Steps to shift each source column back before smoothing
            (``0`` = the row's own value is the newest one used).

    Returns:
        The same DataFrame (mutated in place and returned) with float columns
        ``{column}_diff_{n}_w{w}`` for every column/order/window triple.

    Raises:
        ValueError: If a source column is missing from ``df``.
    """
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(
            f"Cannot build derivatives: columns {missing} are not in the frame"
        )
    for column in columns:
        for window in smooth_windows:
            source = df[column].shift(shift) if shift else df[column]
            smoothed = source.rolling(window=window, min_periods=1).mean()
            for n in order:
                df[make_derivative_name(column, n, window)] = smoothed.diff(n)
    return df


def add_derivative_features(
    df: pd.DataFrame,
    target_col: str,
    order: list[int] | None = None,
    smooth_windows: list[int] | None = None,
) -> pd.DataFrame:
    """Add derivative (difference) features of the target variable.

    Conceptually: first derivative = price velocity (rising/falling),
    second derivative = price acceleration (speeding up/slowing down). Each
    smoothing window is a separate variant, so a config asking for orders
    ``[1, 2]`` and windows ``[3, 6]`` produces four columns. The target is
    shifted by ``TARGET_ORIGIN_OFFSET`` first, so row ``t`` never sees
    ``y_t`` (see the module docstring).

    Args:
        df: DataFrame containing ``target_col``, sorted by ``timestamp``
            (differences are order-dependent).
        target_col: Name of the target column.
        order: Derivative orders to compute (1, 2, or both). Defaults to
            ``[1, 2]``.
        smooth_windows: Rolling-mean windows to apply before differencing,
            one column per window. Defaults to ``[3]``.

    Returns:
        The same DataFrame (mutated in place and returned) with float columns
        ``{target_col}_diff_{n}_w{w}`` for every order/window pair.
    """
    return add_derivative_features_for_columns(
        df,
        [target_col],
        order=[1, 2] if order is None else order,
        smooth_windows=[3] if smooth_windows is None else smooth_windows,
        shift=TARGET_ORIGIN_OFFSET,
    )
