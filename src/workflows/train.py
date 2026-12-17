"""workflows/train.py — the ``train`` command: train, then the post-train hooks.

Resolves the split once, trains and registers the model and its baselines
(``training.main.run``), then attaches to the primary run:

1. the val residual analysis (``evaluation.analysis``),
2. the val diagnostics (``diag_val_*``, ``evaluation.diagnose``) — both
   gated on ``evaluation.run_analysis_after_train``,
3. a drift report (``monitoring``), gated on ``monitoring.run_after_train``.

The hooks are best-effort: a failure is a WARNING, never a failed train.
"""

import logging

from src.common.logsetup import setup_logging
from src.common.selection import resolve_superset_split
from src.config import load_config
from src.config.models import PipelineConfig
from src.evaluation.analysis import run_analysis
from src.evaluation.diagnose import diagnose_split
from src.monitoring.main import monitor
from src.tracking.client import MlflowTracker, Tracker
from src.tracking.runs import log_evaluation_results
from src.training import main as training

MODULE_LOGGER_NAME = "src.workflows.train"
logger = logging.getLogger(MODULE_LOGGER_NAME)


def attach_val_analysis(cfg: PipelineConfig, outcome: training.TrainOutcome) -> None:
    """Run the val-split residual analysis and attach it to the primary run.

    Train (val) and evaluate (test) emit the same artifact family under
    split-prefixed names. Empty metrics = artifacts only.

    Args:
        cfg: The config the run was trained with.
        outcome: The primary model's outcome.
    """
    if not cfg.evaluation.run_analysis_after_train:
        return
    inputs = outcome.val_analysis
    result = run_analysis(
        cfg, inputs.model, inputs.frame, "val", inputs.feature_names, **inputs.options
    )
    try:
        log_evaluation_results(
            cfg, {}, list(result.artifact_paths), run_id=outcome.run_id
        )
    except Exception as exc:  # noqa: BLE001 - a train-time hook never fails training
        logger.warning("Could not attach val-split analysis artifacts: %s", exc)
        return
    logger.info("Val-split residual analysis attached to run %s", outcome.run_id)


def attach_val_diagnostics(
    cfg: PipelineConfig, outcome: training.TrainOutcome
) -> None:
    """Val-split diagnostics (``diag_val_*``) on the primary run.

    Args:
        cfg: The config the run was trained with.
        outcome: The primary model's outcome.
    """
    if not cfg.evaluation.run_analysis_after_train or outcome.val_predictions is None:
        return
    diagnostics = diagnose_split(
        cfg, outcome.val_predictions, outcome.baseline.history, "val"
    )
    if diagnostics is None:
        return
    try:
        log_evaluation_results(
            cfg,
            diagnostics.metrics,
            diagnostics.artifact_paths,
            run_id=outcome.run_id,
        )
    except Exception as exc:  # noqa: BLE001 - a train-time hook never fails training
        logger.warning("Could not attach val diagnostics: %s", exc)


def monitor_after_train(cfg: PipelineConfig, run_id: str) -> None:
    """Log a drift report on the run just trained.

    The report compares the run's training rows with the newest superset
    days.

    Args:
        cfg: The config the run was trained with.
        run_id: The primary run.
    """
    if not cfg.monitoring.run_after_train:
        return
    try:
        result = monitor(cfg, run_id=run_id, log_to_run=True)
    except Exception as exc:  # noqa: BLE001 - a train-time hook never fails training
        logger.warning("Could not attach the drift report to run %s: %s", run_id, exc)
        return
    if result.failed:
        logger.warning(
            "Input drift: %s is %.0f%% out of range (monitoring.oor_share_fail %.0f%%)",
            result.oor_family,
            100 * result.oor_share_max,
            100 * cfg.monitoring.oor_share_fail,
        )


def run(cfg: PipelineConfig, tracker: Tracker) -> str:
    """Train, register and run the post-train hooks.

    Args:
        cfg: The validated config.
        tracker: Where the runs are logged.

    Returns:
        The run id of the primary model.
    """
    # One split for the whole command: a rolling split is resolved here
    # against the superset, and training and every hook get it.
    cfg = resolve_superset_split(cfg)
    outcome = training.run(cfg, tracker)
    attach_val_analysis(cfg, outcome)
    attach_val_diagnostics(cfg, outcome)
    monitor_after_train(cfg, outcome.run_id)
    logger.info("Training complete")
    return outcome.run_id


def main() -> str:
    """``python -m src train``: train with the active config.

    Returns:
        The run id of the primary model — ``scripts/run_experiment.py``
        chains it into ``evaluate``.
    """
    cfg = load_config()
    # The whole ``src`` logger tree: every package this command calls logs
    # with the same handlers and level.
    setup_logging(cfg.logging)
    logger.info("Stage: training")
    return run(cfg, MlflowTracker(cfg.mlflow))
