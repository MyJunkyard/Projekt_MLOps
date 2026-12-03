"""features/lags.py — Lag and rolling features of the target variable.

No-leakage contract (pinned by ``tests/unit/features/test_lags.py`` and
``tests/unit/features/test_no_target_leakage.py``):

- A row with timestamp ``t`` is a forecast origin whose target is ``y_t``
  (``training.horizon``); its features know the target only up to
  ``t - TARGET_ORIGIN_OFFSET``. Every target-history feature is anchored
  there — lags, rolling statistics and target derivatives alike.
- Lags are past-only ``shift(p)`` offsets with ``p >= 1``: ``lag_{p}h`` of
  row N always equals the target of row N−p. Rolling statistics aggregate
  rows N−w … N−1 (the window of lags 1..w), never row N itself.
- Both helpers run on the **full frame before** ``train_val_test_split``.
  Computing them per-split would leave NaN/wrong values at split starts
  and silently change the training data — the ordering is a regression
  test, not just a convention (see ``TestNoLeakageAcrossSplits``).

Naming: periods and windows are native time steps, and the column suffix
encodes the resolution (``lag_1h`` hourly, ``lag_1d`` daily, ``lag_1w``
weekly) — built by ``features.naming``.
"""

import pandas as pd

from src.features.naming import make_lag_name, make_rolling_name

#: Steps between a row's timestamp and the latest target value its features
#: may use: the row's own target ``y_t`` is what the model predicts, so the
#: newest known value is ``y_{t-1}`` — the same anchor as ``lag_1``. Rolling
#: statistics and target derivatives shift by this before aggregating.
TARGET_ORIGIN_OFFSET: int = 1

#: Fallback windows for direct library callers. The pipeline path always
#: passes ``features.target.rolling.windows`` explicitly (see
#: ``features.main.build_features``); this constant only guards ad-hoc use.
DEFAULT_ROLLING_WINDOWS: tuple[int, int] = (24, 168)


def add_lag_features(
    df: pd.DataFrame,
    target_col: str,
    periods: list[int],
    resolution: str = "hourly",
) -> pd.DataFrame:
    """Add lag features of the target variable.

    Args:
        df: DataFrame containing ``target_col``, sorted by ``timestamp``
            (lags are order-dependent).
        target_col: Name of the target column to lag.
        periods: Past offsets in native time steps, e.g. [1, 2, 3, 24,
            48, 168]. Duplicates are ignored; order is normalized.
        resolution: Temporal resolution, selecting the name suffix.

    Returns:
        The same DataFrame (mutated in place and returned) with float
        lag columns ``lag_{p}{suffix}`` added (NaN for the first ``p`` rows).
    """
    for period in sorted(set(periods)):
        df[make_lag_name(period, resolution)] = df[target_col].shift(period)
    return df


def add_rolling_features(
    df: pd.DataFrame,
    target_col: str,
    windows: list[int] | None = None,
    resolution: str = "hourly",
) -> pd.DataFrame:
    """Add rolling statistics of the target variable.

    Uses trailing windows over the known history: row N aggregates rows
    N−w … N−1 — the values of lags 1..w — and never its own target (fewer
    rows at the series start via ``min_periods=1``; the first row is NaN).

    Args:
        df: DataFrame containing ``target_col``, sorted by ``timestamp``
            (rolling windows are order-dependent).
        target_col: Name of the target column to compute rolling stats on.
        windows: Trailing window sizes in native time steps. ``None``
            falls back to ``DEFAULT_ROLLING_WINDOWS`` (direct-call
            convenience; the pipeline always passes config explicitly).
            Duplicates are ignored; order is normalized.
        resolution: Temporal resolution, selecting the name suffix.

    Returns:
        The same DataFrame (mutated in place and returned) with float
        columns ``rolling_mean_{w}{suffix}`` and ``rolling_std_{w}{suffix}``
        added for each window ``w``.
    """
    if windows is None:
        windows = list(DEFAULT_ROLLING_WINDOWS)
    known = df[target_col].shift(TARGET_ORIGIN_OFFSET)
    for window in sorted(set(windows)):
        rolling = known.rolling(window=window, min_periods=1)
        df[make_rolling_name("mean", window, resolution)] = rolling.mean()
        df[make_rolling_name("std", window, resolution)] = rolling.std()

    return df
