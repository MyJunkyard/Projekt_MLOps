"""evaluation/diagnostics.py — forecast diagnostics beyond the metric set.

The metric set (``evaluation.metrics``) ranks runs; these diagnostics show
*how* a run is right or wrong. They are computed on the own-day periods of a
split (``lead == 0``: the 24 slots of the delivery day at hourly), next to the
naive baselines on the same periods:

- **Pooled errors:** bias, median / P90 / P99 absolute error, RMSE / MAE
  (≈ 1.25 for normal errors; higher means heavy tails), MAE relative to the
  mean absolute price, pooled R² and correlation.
- **Against the baselines:** MAE skill (run MAE / baseline MAE) and the share
  of delivery days on which the run's daily MAE beats the baseline's.
- **Regimes:** MAE and bias on the top and bottom ``tail_quantile`` of the
  split's prices (split-relative thresholds, logged), and on negative prices,
  with the precision and recall of forecast negative prices.
- **Shape (hourly only):** median per-day correlation of the 24-slot profile,
  MAE of the daily mean price, and MAE by local hour (artifact).
- **Direction:** share of periods where the forecast moves from the
  persistence value in the same direction as the price.

Keys are logged as ``diag_{split}_{name}`` (:func:`prefixed`), so they never
collide with the val metrics. Pure functions: the callers supply the
predictions and the baseline forecasts (``evaluation.drift.baseline_forecasts``).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend (no display needed)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.common.columns import DELIVERY_DATE_COL, SLOT_COL, Y_PRED_COL, Y_TRUE_COL  # noqa: E402

MODULE_LOGGER_NAME = "src.evaluation.diagnostics"
logger = logging.getLogger(MODULE_LOGGER_NAME)

#: Baseline forecast columns (``evaluation.drift.baseline_forecasts``).
PERSISTENCE = "persistence"
SEASONAL_NAIVE = "seasonal_naive"
BASELINES = (PERSISTENCE, SEASONAL_NAIVE)

#: Short names used in the diagnostic keys.
_BASELINE_KEYS = {PERSISTENCE: "persistence", SEASONAL_NAIVE: "seasonal"}

#: Forecaster column of the run itself in the internal frame.
_MODEL = "model"


@dataclass
class DiagnosticsResult:
    """Diagnostics of one forecaster on one split.

    Attributes:
        metrics: Diagnostic name → value (unprefixed; see :func:`prefixed`).
        reference: The forecaster-only diagnostics of each baseline
            (``persistence``, ``seasonal``), for side-by-side reading.
        regimes: One row per (regime, forecaster): ``n``, ``mae``, ``bias``.
        by_hour: MAE by slot for the run and the baselines plus the price std
            (hourly resolution only, else ``None``).
    """

    metrics: dict[str, float]
    reference: dict[str, dict[str, float]] = field(default_factory=dict)
    regimes: pd.DataFrame = field(default_factory=pd.DataFrame)
    by_hour: pd.DataFrame | None = None


def prefixed(metrics: dict[str, float], split: str) -> dict[str, float]:
    """``diag_{split}_{name}`` keys for MLflow."""
    return {f"diag_{split}_{name}": value for name, value in metrics.items()}


def _point_metrics(p: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Pooled error metrics of forecasts ``p`` for prices ``y``."""
    err = p - y
    ae = np.abs(err)
    mae = float(ae.mean())
    rmse = float(np.sqrt(np.mean(err**2)))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    level = float(np.abs(y).mean())
    out = {
        "bias": float(err.mean()),
        "mae": mae,
        "medae": float(np.median(ae)),
        "p90_ae": float(np.quantile(ae, 0.9)),
        "p99_ae": float(np.quantile(ae, 0.99)),
        "rmse_over_mae": rmse / mae if mae > 0 else float("nan"),
        "mae_rel_level": mae / level if level > 0 else float("nan"),
        "r2_pooled": 1.0 - float(np.sum(err**2)) / ss_tot
        if ss_tot > 0
        else float("nan"),
    }
    if p.std() > 0 and y.std() > 0:
        out["corr"] = float(np.corrcoef(p, y)[0, 1])
    return out


def _regime_rows(
    frame: pd.DataFrame, forecasters: list[str], masks: dict[str, np.ndarray]
) -> pd.DataFrame:
    y = frame[Y_TRUE_COL].to_numpy()
    rows = []
    for regime, mask in masks.items():
        for name in forecasters:
            err = frame[name].to_numpy()[mask] - y[mask]
            rows.append(
                {
                    "regime": regime,
                    "forecaster": name,
                    "n": int(mask.sum()),
                    "mae": float(np.abs(err).mean()) if mask.any() else float("nan"),
                    "bias": float(err.mean()) if mask.any() else float("nan"),
                }
            )
    return pd.DataFrame(rows)


def _negative_metrics(p: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Negative-price regime: errors on y < 0, precision/recall of p < 0."""
    actual = y < 0
    predicted = p < 0
    out: dict[str, float] = {"neg_pred_n": float(predicted.sum())}
    if actual.any():
        err = p[actual] - y[actual]
        out["neg_n"] = float(actual.sum())
        out["neg_mae"] = float(np.abs(err).mean())
        out["neg_bias"] = float(err.mean())
        out["neg_recall"] = float((predicted & actual).sum() / actual.sum())
    if predicted.any():
        out["neg_precision"] = float((predicted & actual).sum() / predicted.sum())
    return out


def _shape_metrics(frame: pd.DataFrame, column: str) -> dict[str, float]:
    """Per-day profile correlation and daily-mean error (hourly frames)."""
    by_day = frame.groupby(DELIVERY_DATE_COL)
    correlations = []
    for _, day in by_day:
        p = day[column].to_numpy()
        y = day[Y_TRUE_COL].to_numpy()
        if len(day) > 2 and p.std() > 0 and y.std() > 0:
            correlations.append(float(np.corrcoef(p, y)[0, 1]))
    daily = by_day[[column, Y_TRUE_COL]].mean()
    out = {"daily_level_mae": float((daily[column] - daily[Y_TRUE_COL]).abs().mean())}
    if correlations:
        out["shape_corr_median"] = float(np.median(correlations))
    return out


def _direction_accuracy(p: np.ndarray, y: np.ndarray, anchor: np.ndarray) -> float:
    """Share of periods where p moves from ``anchor`` the same way as y."""
    return float(np.mean(np.sign(p - anchor) == np.sign(y - anchor)))


def compute_diagnostics(
    frame: pd.DataFrame,
    baselines: pd.DataFrame,
    *,
    resolution: str,
    tail_quantile: float = 0.05,
) -> DiagnosticsResult:
    """Diagnostics of a run's forecasts next to the naive baselines.

    Args:
        frame: ``delivery_date``, ``slot``, ``y_true``, ``y_pred`` of the
            own-day periods of one split.
        baselines: ``persistence`` and ``seasonal_naive`` forecasts aligned
            row by row with ``frame``.
        resolution: Temporal resolution (shape diagnostics only at hourly).
        tail_quantile: Share of the split's highest and lowest prices that
            form the top and bottom regimes (0 < q < 0.5).

    Returns:
        The :class:`DiagnosticsResult`.

    Raises:
        ValueError: If ``tail_quantile`` is out of range, the inputs are not
            aligned, or no period has every baseline value.
    """
    if not 0 < tail_quantile < 0.5:
        raise ValueError(f"tail_quantile must be in (0, 0.5), got {tail_quantile}")
    if len(frame) != len(baselines):
        raise ValueError(
            f"frame has {len(frame)} rows but baselines has {len(baselines)}"
        )
    data = pd.DataFrame(
        {
            DELIVERY_DATE_COL: frame[DELIVERY_DATE_COL].to_numpy(),
            SLOT_COL: frame[SLOT_COL].to_numpy(),
            Y_TRUE_COL: frame[Y_TRUE_COL].to_numpy(dtype=float),
            _MODEL: frame[Y_PRED_COL].to_numpy(dtype=float),
            **{b: baselines[b].to_numpy(dtype=float) for b in BASELINES},
        }
    )
    complete = data.dropna()
    dropped = len(data) - len(complete)
    if complete.empty:
        raise ValueError("no period has the forecast and every baseline value")
    if dropped:
        logger.info(
            "Diagnostics: %d period(s) without a baseline value dropped", dropped
        )
    data = complete.reset_index(drop=True)
    y = data[Y_TRUE_COL].to_numpy()
    forecasters = [_MODEL, *BASELINES]

    per: dict[str, dict[str, float]] = {}
    top_threshold = float(np.quantile(y, 1.0 - tail_quantile))
    bottom_threshold = float(np.quantile(y, tail_quantile))
    masks = {"top": y >= top_threshold, "bottom": y <= bottom_threshold}
    if (y < 0).any():
        masks["negative"] = y < 0
    regimes = _regime_rows(data, forecasters, masks)
    daily_mae = {
        name: (data[name] - data[Y_TRUE_COL])
        .abs()
        .groupby(data[DELIVERY_DATE_COL])
        .mean()
        for name in forecasters
    }
    for name in forecasters:
        p = data[name].to_numpy()
        metrics = _point_metrics(p, y)
        for regime in ("top", "bottom"):
            row = regimes[(regimes.regime == regime) & (regimes.forecaster == name)]
            metrics[f"{regime}_mae"] = float(row["mae"].iloc[0])
            metrics[f"{regime}_bias"] = float(row["bias"].iloc[0])
        metrics.update(_negative_metrics(p, y))
        if resolution == "hourly":
            metrics.update(_shape_metrics(data, name))
        if name != PERSISTENCE:
            metrics["direction_acc"] = _direction_accuracy(
                p, y, data[PERSISTENCE].to_numpy()
            )
        per[name] = metrics

    result = dict(per[_MODEL])
    result["n"] = float(len(data))
    result["top_threshold"] = top_threshold
    result["bottom_threshold"] = bottom_threshold
    for baseline in BASELINES:
        key = _BASELINE_KEYS[baseline]
        base_mae = per[baseline]["mae"]
        result[f"skill_{key}"] = (
            result["mae"] / base_mae if base_mae > 0 else float("nan")
        )
        result[f"day_win_{key}"] = float(
            (daily_mae[_MODEL] < daily_mae[baseline]).mean()
        )

    by_hour = None
    if resolution == "hourly":
        grouped = data.groupby(SLOT_COL)
        by_hour = pd.DataFrame(
            {
                name: grouped.apply(
                    lambda g, n=name: float((g[n] - g[Y_TRUE_COL]).abs().mean()),
                    include_groups=False,
                )
                for name in forecasters
            }
        )
        by_hour["price_std"] = grouped[Y_TRUE_COL].std()
        by_hour.index.name = SLOT_COL

    return DiagnosticsResult(
        metrics=result,
        reference={_BASELINE_KEYS[b]: per[b] for b in BASELINES},
        regimes=regimes,
        by_hour=by_hour,
    )


def write_diagnostic_artifacts(
    result: DiagnosticsResult, split: str, output_dir: str | Path
) -> list[str]:
    """Write ``{split}_diagnostics.json``, ``{split}_regimes.csv`` and, at hourly
    resolution, ``{split}_mae_by_hour.csv`` / ``.png``.

    Args:
        result: The diagnostics.
        split: ``"val"`` or ``"test"`` (filename prefix).
        output_dir: Directory to write into (created when missing).

    Returns:
        Paths of the written files.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    summary = {"model": result.metrics, **result.reference}
    json_path = out / f"{split}_diagnostics.json"
    json_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    paths.append(str(json_path))
    regimes_path = out / f"{split}_regimes.csv"
    result.regimes.to_csv(regimes_path, index=False)
    paths.append(str(regimes_path))
    if result.by_hour is not None:
        hour_csv = out / f"{split}_mae_by_hour.csv"
        result.by_hour.to_csv(hour_csv)
        paths.append(str(hour_csv))
        fig, ax = plt.subplots(figsize=(9, 4))
        for name in (_MODEL, *BASELINES):
            ax.plot(result.by_hour.index, result.by_hour[name], marker="o", label=name)
        ax.plot(
            result.by_hour.index,
            result.by_hour["price_std"],
            color="grey",
            ls="--",
            label="price std",
        )
        ax.set_xlabel("local hour (slot)")
        ax.set_ylabel("MAE (EUR/MWh)")
        ax.set_title(f"MAE by hour ({split})")
        ax.legend()
        fig.tight_layout()
        hour_png = out / f"{split}_mae_by_hour.png"
        fig.savefig(hour_png, dpi=110)
        plt.close(fig)
        paths.append(str(hour_png))
    return paths
