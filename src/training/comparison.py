"""training/comparison.py — Diebold–Mariano pipeline.

Leaf module: imports only numpy, pandas, scipy.stats.t, and mlflow.
No imports from training/evaluation orchestration (like common.metrics).

Two comparison modes (``evaluation.dm_mode`` / ``report --dm-mode``):

- ``one_step``: the forecasts of each origin's own period(s) — the 24
  day-ahead hours at hourly resolution (multi-step runs contribute their
  ``lead == 0`` rows, single-step runs every row), paired on the target
  timestamp. Works for every strategy, so it is the common yardstick across
  series. HLN uses ``h = 1``; the long-run variance uses the automatic
  Newey–West lag count, because the hours of one auction share their errors.
- ``trajectory``: "is the whole H-step forecast better?". Both runs must be
  multi-step with the same steps 1..H; each forecast origin's loss is the
  mean loss over its H steps (one loss per delivery day for the day-ahead
  run), paired on the origin. HLN uses ``h`` = the number of origin periods
  a trajectory spans; the lag count is at least ``h - 1``, because forecasts
  from origins less than ``h`` periods apart share target periods. A
  ``single_step`` run (no trajectory) or one with a different horizon gets a
  "not applicable" row.

Results are logged per mode, so one run can carry both.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import mlflow
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from src.common.columns import (
    DELIVERY_DATE_COL,
    HORIZON_STEP_COL,
    TIMESTAMP_COL,
    Y_PRED_COL,
    Y_TRUE_COL,
)
from src.common.mlflow_errors import is_not_found, unavailable
from src.config.models import DMMode, PipelineConfig

MODULE_LOGGER_NAME = "src.training.comparison"
logger = logging.getLogger(MODULE_LOGGER_NAME)

__all__ = [
    "DMResult",
    "DMRow",
    "NoTrajectoryError",
    "PairedComparison",
    "compare_frames",
    "compare_runs",
    "dm_test",
    "load_predictions",
    "load_trajectories",
    "log_dm_result",
    "loss_from_errors",
    "newey_west_lags",
    "one_step_view",
    "periods_spanned",
    "trajectory_losses",
]

#: Significance level for the DM verdict (two-sided).
_ALPHA = 0.05

_ORIGIN_COL = "origin_timestamp"
_LEAD_COL = "lead"


class NoTrajectoryError(ValueError):
    """The run has no multi-step trajectory (a ``single_step`` run)."""


@dataclass(frozen=True)
class DMResult:
    """Result of a single Diebold–Mariano test.

    Attributes:
        statistic: The DM statistic (before the HLN factor).
        p_value: Two-sided p-value (HLN-corrected, Student-t, T - 1 df).
        verdict: Human-readable verdict.
        lags: Autocovariance lags used in the long-run variance.
    """

    statistic: float
    p_value: float
    verdict: str
    lags: int = 0


@dataclass(frozen=True)
class DMRow:
    """One row of a DM comparison table (candidate vs reference).

    ``lags`` and ``n_pairs`` are ``None`` when no test ran (artifact missing,
    not applicable, candidate == reference).
    """

    candidate_id: str
    reference_id: str
    split: str
    loss: str
    statistic: float | None
    p_value: float | None
    verdict: str
    mode: DMMode = "one_step"
    lags: int | None = None
    n_pairs: int | None = None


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


def newey_west_lags(n: int) -> int:
    """Automatic HAC lag count, ``floor(4 * (n / 100) ** (2 / 9))``.

    The Newey–West (1994) rule of thumb for Bartlett weights: it grows
    slowly with the sample (e.g. 11 lags for ~13,000 hourly test rows), so
    autocorrelation in the loss differential is accounted for without fixing
    the lag count to the forecast horizon.

    Args:
        n: Number of paired observations.

    Returns:
        The lag count (0 for tiny samples).
    """
    if n <= 0:
        return 0
    return int(math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))


def _autocovariance(d: np.ndarray, d_bar: float, lag: int) -> float:
    """Sample autocovariance at a given lag (denominator T, not T - lag)."""
    if lag == 0:
        return float(np.mean((d - d_bar) ** 2))
    return float(np.mean((d[lag:] - d_bar) * (d[:-lag] - d_bar)))


def dm_test(
    loss_a: np.ndarray,
    loss_b: np.ndarray,
    h: int,
    *,
    lags: int | None = None,
) -> DMResult:
    """Diebold–Mariano test with Harvey–Leybourne–Newbold correction.

    The long-run variance of the loss differential uses Bartlett
    (Newey–West) weights, which keep it non-negative.

    Args:
        loss_a: Per-observation losses for the candidate.
        loss_b: Per-observation losses for the reference.
        h: Forecast horizon of the compared errors; enters the HLN
            small-sample factor only.
        lags: Autocovariance lags for the long-run variance; ``None`` uses
            :func:`newey_west_lags`. Capped at ``T - 1``.

    Returns:
        ``DMResult(statistic, p_value, verdict, lags)``.

    Raises:
        ValueError: If the loss differential has fewer than 3 observations
            (the HLN correction and t-distribution need T >= 3), ``lags`` is
            negative, or ``T`` is too small for ``h`` (the HLN factor is not
            positive).
    """
    d = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    T = len(d)
    if T < 3:
        raise ValueError(
            f"Diebold–Mariano test needs at least 3 observations (got {T}); "
            "the loss differential is too short for a reliable statistic."
        )
    if lags is not None and lags < 0:
        raise ValueError(f"DM lags must be >= 0, got {lags}")
    L = min(newey_west_lags(T) if lags is None else lags, T - 1)

    d_bar = float(np.mean(d))

    # Degenerate: identical losses — no test needed.
    if np.allclose(d, 0.0):
        return DMResult(
            statistic=0.0, p_value=1.0, verdict="no significant difference", lags=L
        )

    # Long-run variance with Bartlett weights 1 - lag / (L + 1).
    v = _autocovariance(d, d_bar, 0)
    for lag in range(1, L + 1):
        v += 2.0 * (1.0 - lag / (L + 1)) * _autocovariance(d, d_bar, lag)

    if v <= 0.0:
        # Zero long-run variance — the differential is constant; treat as
        # degenerate (no significant difference).
        return DMResult(
            statistic=0.0, p_value=1.0, verdict="no significant difference", lags=L
        )

    stat = d_bar / np.sqrt(v / T)

    # Harvey–Leybourne–Newbold small-sample correction.
    hln_term = (T + 1 - 2 * h + h * (h - 1) / T) / T
    if hln_term <= 0:
        raise ValueError(
            f"Too few paired observations ({T}) for a DM test at h={h}"
        )
    stat_hln = stat * np.sqrt(hln_term)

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

    return DMResult(statistic=float(stat), p_value=p_value, verdict=verdict, lags=L)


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


def _read_predictions(cfg: PipelineConfig, run_id: str, split: str) -> pd.DataFrame:
    """Download ``predictions_{split}.parquet`` from an MLflow run (all rows).

    Raises:
        ValueError: If the artifact is missing (actionable error naming
            ``make evaluate RUN_ID=``) or lacks a required column.
        TrackingUnavailableError: If MLflow could not be asked.
    """
    artifact_name = f"predictions_{split}.parquet"
    try:
        local_path = mlflow.artifacts.download_artifacts(
            f"runs:/{run_id}/{artifact_name}"
        )
    except Exception as exc:
        if not is_not_found(exc):
            raise unavailable(exc, f"for {artifact_name} of run {run_id}") from exc
        raise ValueError(
            f"Missing predictions artifact {artifact_name!r} for run {run_id} — "
            f"run `make evaluate RUN_ID={run_id}` first to log "
            f"predictions_{split}.parquet."
        ) from exc

    df = pd.read_parquet(local_path)
    required = {TIMESTAMP_COL, Y_TRUE_COL, Y_PRED_COL}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Predictions artifact {artifact_name!r} for run {run_id} is missing "
            f"columns {sorted(missing)}; expected {sorted(required)}."
        )
    return df


def load_predictions(cfg: PipelineConfig, run_id: str, split: str) -> pd.DataFrame:
    """One-step-ahead predictions of a run (the ``one_step`` mode input).

    Args:
        cfg: Pipeline config (MLflow tracking URI/experiment).
        run_id: MLflow run ID that logged the predictions artifact.
        split: ``"val"`` or ``"test"`` — selects the artifact name.

    Returns:
        DataFrame with columns ``timestamp``, ``y_true``, ``y_pred`` (extra
        columns are kept). Multi-step runs log long-format predictions; only
        the rows of each origin's own period(s) (``lead == 0``) are returned.

    Raises:
        ValueError: If the artifact is missing (actionable error naming
            ``make evaluate RUN_ID=``).
    """
    return one_step_view(_read_predictions(cfg, run_id, split))


def one_step_view(df: pd.DataFrame) -> pd.DataFrame:
    """The rows of each origin's own period(s) (the ``one_step`` mode input).

    Args:
        df: A predictions frame (single-step, or long-format multi-step).

    Returns:
        Multi-step frames reduced to their ``lead == 0`` rows (``horizon_step
        == 1`` without a ``lead`` column); single-step frames unchanged.
    """
    if _LEAD_COL in df.columns:
        return df[df[_LEAD_COL] == 0].reset_index(drop=True)
    if HORIZON_STEP_COL in df.columns:
        return df[df[HORIZON_STEP_COL] == 1].reset_index(drop=True)
    return df


def load_trajectories(cfg: PipelineConfig, run_id: str, split: str) -> pd.DataFrame:
    """Every ``(origin, step)`` prediction of a multi-step run.

    Args:
        cfg: Pipeline config (MLflow tracking URI/experiment).
        run_id: MLflow run ID that logged the predictions artifact.
        split: ``"val"`` or ``"test"``.

    Returns:
        The long-format frame (``origin_timestamp``, ``horizon_step``,
        ``timestamp``, ``y_true``, ``y_pred``).

    Raises:
        NoTrajectoryError: If the run has no ``horizon_step`` /
            ``origin_timestamp`` columns (a ``single_step`` run).
        ValueError: If the artifact is missing.
    """
    df = _read_predictions(cfg, run_id, split)
    if not {HORIZON_STEP_COL, _ORIGIN_COL} <= set(df.columns):
        raise NoTrajectoryError(
            f"Run {run_id} has no multi-step trajectory (single_step run)"
        )
    return df


def trajectory_losses(df: pd.DataFrame, loss: str) -> pd.Series:
    """Mean loss over each origin's steps, indexed by origin (sorted).

    Args:
        df: Long-format predictions from :func:`load_trajectories`.
        loss: ``"abs"`` or ``"sq"``.

    Returns:
        One loss per forecast origin.

    Raises:
        ValueError: If an origin lacks some of the run's steps.
    """
    per_step = loss_from_errors(
        df[Y_TRUE_COL].to_numpy(dtype=float) - df[Y_PRED_COL].to_numpy(dtype=float),
        loss,
    )
    frame = pd.DataFrame(
        {_ORIGIN_COL: df[_ORIGIN_COL].to_numpy(), "loss": per_step}
    )
    grouped = frame.groupby(_ORIGIN_COL, sort=True)["loss"]
    counts = grouped.size()
    n_steps = df[HORIZON_STEP_COL].nunique()
    if (counts != n_steps).any():
        raise ValueError(
            f"{int((counts != n_steps).sum())} forecast origin(s) lack some of "
            f"the {n_steps} horizon steps — the trajectories are incomplete."
        )
    return grouped.mean()


def _row(
    cand_id: str,
    reference_id: str,
    split: str,
    loss: str,
    mode: DMMode,
    verdict: str,
) -> DMRow:
    """A row for a candidate that was not tested."""
    return DMRow(
        candidate_id=cand_id,
        reference_id=reference_id,
        split=split,
        loss=loss,
        statistic=None,
        p_value=None,
        verdict=verdict,
        mode=mode,
    )


#: Minimum share of each run's observations that must find a partner. A
#: multi-day run lacks the origins whose later days cross a split boundary
#: and selections can drop a few NaN rows, so exact equality is too strict; a
#: different split or resolution (daily vs hourly overlaps in 1 of 24
#: timestamps) must still fail.
_MIN_PAIRED_SHARE = 0.9


def _paired(
    cand: pd.Series,
    ref: pd.Series,
    key: str,
    cand_id: str,
    reference_id: str,
    split: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Losses of both runs on their shared ``key`` values (sorted).

    Raises:
        ValueError: If the shared keys cover less than ``_MIN_PAIRED_SHARE``
            of either run (different split, resolution or horizon grid).
    """
    shared = cand.index.intersection(ref.index).sort_values()
    if len(shared) < _MIN_PAIRED_SHARE * max(len(cand), len(ref)):
        raise ValueError(
            f"{key} mismatch between candidate {cand_id} and reference "
            f"{reference_id} on split {split!r}: only {len(shared)} shared of "
            f"{len(cand)} / {len(ref)} — re-score both with the same "
            "split/resolution before comparing."
        )
    if len(shared) < max(len(cand), len(ref)):
        logger.info(
            "DM %s vs %s: pairing %d shared %s values (%d / %d available)",
            cand_id,
            reference_id,
            len(shared),
            key,
            len(cand),
            len(ref),
        )
    return cand.loc[shared].to_numpy(), ref.loc[shared].to_numpy()


def _one_step_losses(df: pd.DataFrame, loss: str) -> pd.Series:
    """One-step losses indexed by target timestamp."""
    err = df[Y_TRUE_COL].to_numpy(dtype=float) - df[Y_PRED_COL].to_numpy(dtype=float)
    losses = pd.Series(loss_from_errors(err, loss), index=df[TIMESTAMP_COL].to_numpy())
    if losses.index.has_duplicates:
        raise ValueError("One-step predictions hold duplicate timestamps")
    return losses


def periods_spanned(df: pd.DataFrame) -> int:
    """Origin periods one trajectory spans (delivery dates per origin).

    Falls back to the number of steps for artifacts without
    ``delivery_date``.
    """
    if DELIVERY_DATE_COL not in df.columns:
        return int(df[HORIZON_STEP_COL].nunique())
    return int(df.groupby(_ORIGIN_COL)[DELIVERY_DATE_COL].nunique().max())


def _steps(df: pd.DataFrame) -> tuple[int, ...]:
    """The sorted horizon steps a long-format frame holds."""
    return tuple(sorted(int(s) for s in df[HORIZON_STEP_COL].unique()))


@dataclass(frozen=True)
class PairedComparison:
    """A DM test of two prediction frames on their shared keys.

    Attributes:
        mode: The comparison mode used.
        candidate_losses: Candidate losses on the shared keys (sorted).
        reference_losses: Reference losses on the same keys.
        result: The DM test (candidate minus reference; a positive statistic
            means the candidate is worse).
    """

    mode: DMMode
    candidate_losses: np.ndarray
    reference_losses: np.ndarray
    result: DMResult

    @property
    def n_pairs(self) -> int:
        """Number of paired observations."""
        return len(self.candidate_losses)


def compare_frames(
    candidate: pd.DataFrame,
    reference: pd.DataFrame,
    *,
    loss: str,
    mode: DMMode,
    candidate_id: str = "candidate",
    reference_id: str = "reference",
    split: str = "test",
) -> PairedComparison:
    """DM-compare two in-memory prediction frames (same rules as runs).

    Args:
        candidate: Candidate predictions (``timestamp``, ``y_true``,
            ``y_pred``; multi-step frames also ``origin_timestamp`` and
            ``horizon_step``).
        reference: Reference predictions, same layout.
        loss: ``"abs"`` or ``"sq"``.
        mode: ``"one_step"`` or ``"trajectory"`` (module docstring).
        candidate_id: Label for error messages.
        reference_id: Label for error messages.
        split: Label for error messages.

    Returns:
        The paired losses and the DM result.

    Raises:
        NoTrajectoryError: In trajectory mode, if a frame has no trajectory
            or the two frames have different horizon steps.
        ValueError: If the frames share too few keys (:func:`_paired`).
    """
    if mode == "trajectory":
        for name, frame in ((candidate_id, candidate), (reference_id, reference)):
            if not {HORIZON_STEP_COL, _ORIGIN_COL} <= set(frame.columns):
                raise NoTrajectoryError(
                    f"{name} has no multi-step trajectory (single_step run)"
                )
        if _steps(candidate) != _steps(reference):
            raise NoTrajectoryError(
                f"{candidate_id} has steps 1..{max(_steps(candidate))}, "
                f"{reference_id} 1..{max(_steps(reference))}"
            )
        loss_a, loss_b = _paired(
            trajectory_losses(candidate, loss),
            trajectory_losses(reference, loss),
            "Forecast-origin",
            candidate_id,
            reference_id,
            split,
        )
        h = periods_spanned(reference)
        lags: int | None = max(h - 1, newey_west_lags(len(loss_a)))
    else:
        loss_a, loss_b = _paired(
            _one_step_losses(one_step_view(candidate), loss),
            _one_step_losses(one_step_view(reference), loss),
            "Timestamp",
            candidate_id,
            reference_id,
            split,
        )
        h, lags = 1, None
    return PairedComparison(
        mode=mode,
        candidate_losses=loss_a,
        reference_losses=loss_b,
        result=dm_test(loss_a, loss_b, h, lags=lags),
    )


def compare_runs(
    cfg: PipelineConfig,
    candidate_ids: list[str],
    reference_id: str,
    *,
    split: str,
    loss: str,
    mode: DMMode = "one_step",
) -> list[DMRow]:
    """Compare candidate runs against a reference run via the DM test.

    Args:
        cfg: Pipeline config (MLflow URI).
        candidate_ids: MLflow run IDs to test against the reference.
        reference_id: MLflow run ID of the reference (baseline) run.
        split: ``"val"`` or ``"test"`` — which predictions artifact to compare.
        loss: ``"abs"`` or ``"sq"`` — per-observation loss binding.
        mode: ``"one_step"`` or ``"trajectory"`` (module docstring).

    Returns:
        One ``DMRow`` per candidate. A candidate that could not be tested
        gets ``statistic=None`` / ``p_value=None`` and a verdict saying why:
        ``"artifact missing"``, ``"candidate == reference"``, or (trajectory
        mode) ``"not applicable (single_step run)"`` /
        ``"not applicable (steps 1..N, reference 1..M)"``.

    Observations are paired on the target timestamp (one_step) or the
    forecast origin (trajectory); keys only one run has are left out, as long
    as the shared keys cover at least 90% of each run.

    Raises:
        ValueError: If the reference artifact is missing, a candidate does not
            share enough observations with the reference, or (trajectory
            mode) the reference is not a multi-step run.
    """
    if mode == "trajectory":
        try:
            reference_df = load_trajectories(cfg, reference_id, split)
        except NoTrajectoryError as exc:
            raise ValueError(
                f"DM trajectory mode needs a multi-step reference run; {exc}. "
                "Pick a direct/shared/native run with the same horizon as the "
                "candidates."
            ) from exc
        reference_steps = _steps(reference_df)
        reference_losses = trajectory_losses(reference_df, loss)
        h = periods_spanned(reference_df)
    else:
        reference_losses = _one_step_losses(
            load_predictions(cfg, reference_id, split), loss
        )
        h = 1

    rows: list[DMRow] = []
    for cand_id in candidate_ids:
        if cand_id == reference_id:
            rows.append(
                _row(cand_id, reference_id, split, loss, mode, "candidate == reference")
            )
            continue

        try:
            if mode == "trajectory":
                cand_df = load_trajectories(cfg, cand_id, split)
            else:
                cand_df = load_predictions(cfg, cand_id, split)
        except NoTrajectoryError:
            rows.append(
                _row(
                    cand_id, reference_id, split, loss, mode,
                    "not applicable (single_step run)",
                )
            )
            continue
        except ValueError:
            rows.append(
                _row(cand_id, reference_id, split, loss, mode, "artifact missing")
            )
            continue

        if mode == "trajectory":
            cand_steps = _steps(cand_df)
            if cand_steps != reference_steps:
                rows.append(
                    _row(
                        cand_id, reference_id, split, loss, mode,
                        f"not applicable (steps 1..{max(cand_steps)}, "
                        f"reference 1..{max(reference_steps)})",
                    )
                )
                continue
            loss_a, loss_b = _paired(
                trajectory_losses(cand_df, loss),
                reference_losses,
                "Forecast-origin",
                cand_id,
                reference_id,
                split,
            )
            lags = max(h - 1, newey_west_lags(len(loss_a)))
        else:
            loss_a, loss_b = _paired(
                _one_step_losses(cand_df, loss),
                reference_losses,
                "Timestamp",
                cand_id,
                reference_id,
                split,
            )
            lags = None

        result = dm_test(loss_a, loss_b, h, lags=lags)
        rows.append(
            DMRow(
                candidate_id=cand_id,
                reference_id=reference_id,
                split=split,
                loss=loss,
                statistic=result.statistic,
                p_value=result.p_value,
                verdict=result.verdict,
                mode=mode,
                lags=result.lags,
                n_pairs=len(loss_a),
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

    Keys carry the mode (``dm_pvalue_one_step``, ``dm_verdict_trajectory``,
    ...), so a run compared in both modes keeps both results. The verdict and
    reference are **tags**, not params: MLflow params are immutable, so a
    param could not record a re-run against a different reference. Tags (and
    the ``dm_pvalue_<mode>`` / ``dm_lags_<mode>`` metrics) record the latest
    comparison per mode.

    Args:
        cfg: Pipeline config (MLflow tracking URI).
        candidate_run_id: MLflow run ID of the candidate (results go here).
        reference_run_id: MLflow run ID of the reference (logged as a tag).
        row: The comparison row from :func:`compare_runs`.
    """
    suffix = row.mode
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    with mlflow.start_run(run_id=candidate_run_id):
        if row.p_value is not None:
            mlflow.log_metric(f"dm_pvalue_{suffix}", row.p_value)
        if row.lags is not None:
            mlflow.log_metric(f"dm_lags_{suffix}", row.lags)
        mlflow.set_tag(f"dm_verdict_{suffix}", row.verdict)
        mlflow.set_tag(f"dm_reference_run_id_{suffix}", reference_run_id)
