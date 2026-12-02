"""training/comparison.py — Diebold–Mariano pipeline.

Leaf module: imports only numpy, pandas, scipy.stats.t, and mlflow.
No imports from training/evaluation orchestration (like common.metrics).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import mlflow
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from src.config.models import PipelineConfig

MODULE_LOGGER_NAME = "src.training.comparison"
logger = logging.getLogger(MODULE_LOGGER_NAME)

__all__ = [
    "DMResult",
    "DMRow",
    "compare_runs",
    "dm_test",
    "load_predictions",
    "log_dm_result",
    "loss_from_errors",
]

#: Significance level for the DM verdict (two-sided).
_ALPHA = 0.05


@dataclass(frozen=True)
class DMResult:
    """Result of a single Diebold–Mariano test."""

    statistic: float
    p_value: float
    verdict: str


@dataclass(frozen=True)
class DMRow:
    """One row of a DM comparison table (candidate vs reference)."""

    candidate_id: str
    reference_id: str
    split: str
    loss: str
    statistic: float | None
    p_value: float | None
    verdict: str


def loss_from_errors(err: np.ndarray, loss: str) -> np.ndarray:
    """Map a loss name to per-observation losses.

    Args:
        err: Element-wise errors ``y_true - y_pred``.
        loss: ``"abs"`` → ``|e|`` (mae binding); ``"sq"`` → ``e^2`` (rmse binding).

    Returns:
        Per-observation loss array of the same shape.

    Raises:
        ValueError: If ``loss`` is not ``"abs"`` or ``"sq"`` (closed
            binding).
    """
    if loss == "abs":
        return np.abs(err)
    if loss == "sq":
        return err**2
    raise ValueError(
        f'Unknown DM loss {loss!r}; supported bindings are "abs" (mae) '
        f'and "sq" (rmse) — closed set.'
    )


def _autocovariance(d: np.ndarray, d_bar: float, lag: int) -> float:
    """Sample autocovariance at a given lag (denominator T, not T - lag)."""
    if lag == 0:
        return float(np.mean((d - d_bar) ** 2))
    return float(np.mean((d[lag:] - d_bar) * (d[:-lag] - d_bar)))


def dm_test(loss_a: np.ndarray, loss_b: np.ndarray, h: int) -> DMResult:
    """Diebold–Mariano test with Harvey–Leybourne–Newbold correction.

    Args:
        loss_a: Per-observation losses for the candidate.
        loss_b: Per-observation losses for the reference.
        h: Forecast horizon (lag order for the long-run variance, L = h - 1).

    Returns:
        ``DMResult(statistic, p_value, verdict)``.

    Raises:
        ValueError: If the loss differential has fewer than 3 observations
            (the HLN correction and t-distribution need T >= 3).
    """
    d = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    T = len(d)
    if T < 3:
        raise ValueError(
            f"Diebold–Mariano test needs at least 3 observations (got {T}); "
            "the loss differential is too short for a reliable statistic."
        )

    d_bar = float(np.mean(d))

    # Degenerate: identical losses — no test needed.
    if np.allclose(d, 0.0):
        return DMResult(statistic=0.0, p_value=1.0, verdict="no significant difference")

    # Long-run variance (Bartlett/Newey-West, lag L = h - 1).
    L = max(h - 1, 0)
    gamma_0 = _autocovariance(d, d_bar, 0)
    v = gamma_0
    for lag in range(1, L + 1):
        gamma_lag = _autocovariance(d, d_bar, lag)
        v += 2.0 * (1.0 - lag / (L + 1)) * gamma_lag

    # Naive DM statistic.
    if v <= 0.0:
        # Zero long-run variance — the differential is constant; treat as
        # degenerate (no significant difference).
        return DMResult(statistic=0.0, p_value=1.0, verdict="no significant difference")

    stat = d_bar / np.sqrt(v / T)

    # Harvey–Leybourne–Newbold small-sample correction.
    hln_factor = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    stat_hln = stat * hln_factor

    # Two-sided p-value from the t-distribution with T - 1 df.
    p_value = float(2.0 * (1.0 - student_t.cdf(abs(stat_hln), df=T - 1)))

    # Verdict: direction from the sign of d_bar, significance from p-value.
    if p_value < _ALPHA:
        direction = "better" if d_bar < 0 else "worse"
        verdict = (
            f"significant: candidate is {direction} than reference (p={p_value:.4g})"
        )
    else:
        verdict = "no significant difference"

    return DMResult(statistic=float(stat), p_value=p_value, verdict=verdict)


def _loss_for_primary_metric(primary_metric: str) -> str:
    """Map the config's primary metric to a DM loss binding.

    Args:
        primary_metric: ``cfg.evaluation.primary_metric`` value.

    Returns:
        ``"abs"`` for ``"mae"``, ``"sq"`` for ``"rmse"``.

    Raises:
        ValueError: If the metric is not ``"mae"`` or ``"rmse"`` (closed binding).
    """
    if primary_metric == "mae":
        return "abs"
    if primary_metric == "rmse":
        return "sq"
    raise ValueError(
        f"Unsupported primary metric {primary_metric!r} for DM test: "
        'expected "mae" (-> "abs") or "rmse" (-> "sq"); closed binding.'
    )


def load_predictions(cfg: PipelineConfig, run_id: str, split: str) -> pd.DataFrame:
    """Download ``predictions_{split}.parquet`` from an MLflow run.

    Args:
        cfg: Pipeline config (MLflow tracking URI/experiment).
        run_id: MLflow run ID that logged the predictions artifact.
        split: ``"val"`` or ``"test"`` — selects the artifact name.

    Returns:
        DataFrame with columns ``timestamp``, ``y_true``, ``y_pred`` (extra
        columns are kept). Multi-step runs log long-format predictions with a
        ``horizon_step`` column; only step 1 is returned, so the DM test
        compares one-step-ahead errors (the convention for mixed strategies).

    Raises:
        ValueError: If the artifact is missing (actionable error naming
            ``make evaluate RUN_ID=``).
    """
    artifact_name = f"predictions_{split}.parquet"
    try:
        local_path = mlflow.artifacts.download_artifacts(
            f"runs:/{run_id}/{artifact_name}"
        )
    except Exception as exc:
        raise ValueError(
            f"Missing predictions artifact {artifact_name!r} for run {run_id} — "
            f"run `make evaluate RUN_ID={run_id}` first to log "
            f"predictions_{split}.parquet."
        ) from exc

    df = pd.read_parquet(local_path)
    required = {"timestamp", "y_true", "y_pred"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Predictions artifact {artifact_name!r} for run {run_id} is missing "
            f"columns {sorted(missing)}; expected {sorted(required)}."
        )
    if "horizon_step" in df.columns:
        df = df[df["horizon_step"] == 1].reset_index(drop=True)
    return df


def compare_runs(
    cfg: PipelineConfig,
    candidate_ids: list[str],
    reference_id: str,
    *,
    split: str,
    loss: str,
) -> list[DMRow]:
    """Compare candidate runs against a reference run via the DM test.

    Args:
        cfg: Pipeline config (horizon, primary metric, MLflow URI).
        candidate_ids: MLflow run IDs to test against the reference.
        reference_id: MLflow run ID of the reference (baseline) run.
        split: ``"val"`` or ``"test"`` — which predictions artifact to compare.
        loss: ``"abs"`` or ``"sq"`` — per-observation loss binding.

    Returns:
        One ``DMRow`` per candidate. Candidates whose predictions artifact is
        missing get a row with ``statistic=None``, ``p_value=None`` and the
        verdict ``"artifact missing"``.
    """
    reference_df = load_predictions(cfg, reference_id, split)
    reference_ts = reference_df["timestamp"].reset_index(drop=True)

    rows: list[DMRow] = []
    for cand_id in candidate_ids:
        if cand_id == reference_id:
            rows.append(
                DMRow(
                    candidate_id=cand_id,
                    reference_id=reference_id,
                    split=split,
                    loss=loss,
                    statistic=None,
                    p_value=None,
                    verdict="candidate == reference",
                )
            )
            continue

        try:
            cand_df = load_predictions(cfg, cand_id, split)
        except ValueError:
            rows.append(
                DMRow(
                    candidate_id=cand_id,
                    reference_id=reference_id,
                    split=split,
                    loss=loss,
                    statistic=None,
                    p_value=None,
                    verdict="artifact missing",
                )
            )
            continue

        # Alignment guard: timestamps must match exactly.
        cand_ts = cand_df["timestamp"].reset_index(drop=True)
        if not cand_ts.equals(reference_ts):
            raise ValueError(
                f"Timestamp mismatch between candidate {cand_id} and "
                f"reference {reference_id} on split {split!r} — the two "
                "predictions frames are not row-aligned; re-score with the "
                "same split/resolution before comparing."
            )

        err_a = cand_df["y_true"].to_numpy(dtype=float) - cand_df["y_pred"].to_numpy(
            dtype=float
        )
        err_b = reference_df["y_true"].to_numpy(dtype=float) - reference_df[
            "y_pred"
        ].to_numpy(dtype=float)
        loss_a = loss_from_errors(err_a, loss)
        loss_b = loss_from_errors(err_b, loss)

        h = cfg.temporal.horizon
        result = dm_test(loss_a, loss_b, h)
        rows.append(
            DMRow(
                candidate_id=cand_id,
                reference_id=reference_id,
                split=split,
                loss=loss,
                statistic=result.statistic,
                p_value=result.p_value,
                verdict=result.verdict,
            )
        )

    return rows


def log_dm_result(
    cfg: PipelineConfig,
    candidate_run_id: str,
    reference_run_id: str,
    row: DMRow,
) -> None:
    """Log a DM comparison result to the candidate's MLflow run.

    The verdict and reference are **tags**, not params: MLflow params are
    immutable, so a param could not record a re-run of ``report --dm``
    against a different reference. Tags (and the ``dm_pvalue`` metric)
    simply record the latest comparison.

    Args:
        cfg: Pipeline config (MLflow tracking URI).
        candidate_run_id: MLflow run ID of the candidate (results go here).
        reference_run_id: MLflow run ID of the reference (logged as a tag).
        row: The comparison row from :func:`compare_runs`.
    """
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    with mlflow.start_run(run_id=candidate_run_id):
        if row.p_value is not None:
            mlflow.log_metric("dm_pvalue", row.p_value)
        mlflow.set_tag("dm_verdict", row.verdict)
        mlflow.set_tag("dm_reference_run_id", reference_run_id)
