"""
training/horizon.py — Multi-step horizon targets (Workstream 1).

Builds ``y_h1 … y_hH`` horizon targets, drops split-boundary-crossing
tails, and stacks the ``(t, h)`` dataset for the ``shared`` strategy.
"""

from __future__ import annotations

import pandas as pd


def build_horizon_targets(
    df: pd.DataFrame, target_col: str, horizon: int
) -> pd.DataFrame:
    """Add ``y_h1 … y_hH`` horizon targets to ``df``.

    Targets are derived on the **full frame before splitting** via
    ``target_col.shift(-h)``, mirroring the lag-block ordering rule: all
    horizon targets are pre-split so no target information leaks across
    splits.

    Args:
        df: DataFrame with ``target_col`` column, sorted by timestamp.
        target_col: Name of the target column.
        horizon: Number of ahead steps (H ≥ 1).

    Returns:
        A copy of ``df`` with ``y_h1 … y_hH`` columns appended. Row N of
        ``y_hh`` equals the target of row N+h.
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    df = df.copy()
    for h in range(1, horizon + 1):
        df[f"y_h{h}"] = df[target_col].shift(-h)
    return df


def drop_split_tail(
    X: pd.DataFrame,
    y_h: pd.DataFrame | pd.Series,
    split_end_index: int,
    horizon: int,
) -> tuple[pd.DataFrame, pd.DataFrame | pd.Series]:
    """Drop the trailing ``horizon`` rows of a split.

    Ensures no horizon target in the train split reaches into the val
    split (the no-leakage guarantee). ``split_end_index`` is the exclusive
    end index of the split within the full frame; the last ``horizon``
    rows before it are dropped because their ``y_h`` targets would point
    beyond the split boundary.

    Args:
        X: Feature block for the split.
        y_h: Horizon target block for the split (single column or DataFrame).
        split_end_index: Exclusive end index of the split in the full frame.
        horizon: Number of ahead steps.

    Returns:
        ``(X_trimmed, y_h_trimmed)`` with the trailing ``horizon`` rows removed.
    """
    if horizon < 1:
        return X, y_h
    tail_start = max(0, split_end_index - horizon)
    keep = X.index[:tail_start]
    return X.loc[keep], y_h.loc[keep]


def stack_shared_horizon(
    df: pd.DataFrame, target_col: str, horizon: int
) -> pd.DataFrame:
    """Stack the ``(t, h)`` dataset for the ``shared`` strategy.

    Produces one row per ``(t, h)`` pair with a ``horizon_step`` feature
    in ``1..H`` and a single ``y`` target column that is ``target_col``
    shifted by ``horizon_step``. Row count == ``n * H``.

    Args:
        df: DataFrame with ``target_col`` column, sorted by timestamp.
        target_col: Name of the target column.
        horizon: Number of ahead steps (H ≥ 1).

    Returns:
        Stacked DataFrame with columns from ``df`` (minus NaN rows from
        shift), plus ``horizon_step`` (int) and ``y`` (shifted target).
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")

    stacked = pd.concat(
        [
            df.assign(horizon_step=h, y=df[target_col].shift(-h))
            for h in range(1, horizon + 1)
        ],
        ignore_index=True,
    )
    # Drop rows where the shifted target is NaN (end of series).
    stacked = stacked.dropna(subset=["y"]).reset_index(drop=True)
    return stacked
