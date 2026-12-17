"""evaluation/diagnose.py — run the diagnostics for one split of one run.

Glue between the pure :mod:`src.evaluation.diagnostics` and the pipeline:
selects the own-day periods (``lead == 0``) of a predictions frame, builds the
naive baselines on exactly those periods from the period-target history
(``evaluation.drift.baseline_forecasts``), computes the diagnostics and writes
their artifacts. Shared by ``evaluation.main`` (test), ``workflows.train`` (val)
and ``scripts/diagnose_runs.py`` (backfill from logged predictions).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.common.columns import DELIVERY_DATE_COL, SLOT_COL, Y_PRED_COL, Y_TRUE_COL
from src.config.models import PipelineConfig
from src.evaluation.diagnostics import (
    DiagnosticsResult,
    compute_diagnostics,
    prefixed,
    write_diagnostic_artifacts,
)
from src.evaluation.drift import baseline_forecasts
from src.modeling.bundle import resolve_naive_period, target_publication_lag

MODULE_LOGGER_NAME = "src.evaluation.diagnose"
logger = logging.getLogger(MODULE_LOGGER_NAME)

#: Lead column of long multi-step predictions frames.
_LEAD_COL = "lead"


@dataclass
class SplitDiagnostics:
    """Diagnostics of one split, ready to log.

    Attributes:
        metrics: ``diag_{split}_*`` metrics.
        artifact_paths: Written artifact files.
        result: The underlying :class:`DiagnosticsResult`.
    """

    metrics: dict[str, float]
    artifact_paths: list[str]
    result: DiagnosticsResult


def own_day_periods(predictions: pd.DataFrame) -> pd.DataFrame:
    """The own-day rows (``lead == 0``) with keys, truth and forecast.

    Args:
        predictions: A predictions frame with ``delivery_date``, ``slot``,
            ``y_true``, ``y_pred`` and, for multi-step runs, ``lead``.

    Returns:
        ``delivery_date``, ``slot``, ``y_true``, ``y_pred`` (RangeIndex).

    Raises:
        KeyError: If a required column is missing.
    """
    frame = predictions
    if _LEAD_COL in frame.columns:
        frame = frame[frame[_LEAD_COL] == 0]
    required = (DELIVERY_DATE_COL, SLOT_COL, Y_TRUE_COL, Y_PRED_COL)
    missing = [c for c in required if c not in frame]
    if missing:
        raise KeyError(f"predictions frame lacks {missing}")
    return frame[[DELIVERY_DATE_COL, SLOT_COL, Y_TRUE_COL, Y_PRED_COL]].reset_index(
        drop=True
    )


def diagnose_split(
    cfg: PipelineConfig,
    predictions: pd.DataFrame,
    history: pd.Series,
    split: str,
    output_dir: str | Path = "reports",
) -> SplitDiagnostics | None:
    """Diagnostics of one split, or ``None`` when disabled or impossible.

    A failure is a WARNING, never a failed train/evaluate run. Artifacts are
    written only when ``evaluation.generate_plots`` is true.

    Args:
        cfg: Pipeline config (resolution, naive period, diagnostics settings).
        predictions: The split's predictions frame.
        history: Period target by ``(delivery_date, slot)``
            (``modeling.baselines.target_lookup``).
        split: ``"val"`` or ``"test"``.
        output_dir: Where the artifacts are written.

    Returns:
        The :class:`SplitDiagnostics`, or ``None``.
    """
    settings = cfg.evaluation.diagnostics
    if not settings.enabled:
        return None
    try:
        frame = own_day_periods(predictions)
        resolution = cfg.temporal.resolution
        baselines = baseline_forecasts(
            frame[[DELIVERY_DATE_COL, SLOT_COL]],
            history,
            resolution=resolution,
            season_length=resolve_naive_period(resolution, cfg.evaluation.naive_period),
            publication_lag_hours=target_publication_lag(cfg),
        )
        result = compute_diagnostics(
            frame,
            baselines,
            resolution=resolution,
            tail_quantile=settings.tail_quantile,
        )
        # Plots off = no report files at all (the analysis hermiticity
        # contract); the metrics are still returned.
        paths = (
            write_diagnostic_artifacts(result, split, output_dir)
            if cfg.evaluation.generate_plots
            else []
        )
    except Exception as exc:  # noqa: BLE001 - diagnostics never fail a run
        logger.warning("Could not compute %s diagnostics: %s", split, exc)
        return None
    metrics = prefixed(result.metrics, split)
    logger.info(
        "Diagnostics (%s): bias %.2f, P90 AE %.1f, skill vs persistence %.3f, "
        "days won %.0f%%",
        split,
        result.metrics["bias"],
        result.metrics["p90_ae"],
        result.metrics["skill_persistence"],
        100 * result.metrics["day_win_persistence"],
    )
    return SplitDiagnostics(metrics=metrics, artifact_paths=paths, result=result)
