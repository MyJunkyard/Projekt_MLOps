"""training/promote.py — the challenger → champion promotion gate.

``python -m src promote [--model-type T] [--dry-run]``:

1. Resolve the ``challenger`` and ``champion`` versions of the registered
   model ``T`` (``mlflow.challenger_alias`` / ``mlflow.champion_alias``).
   Without a champion the challenger is promoted directly (bootstrap).
2. Score both runs on the challenger's test window (its resolved split).
   The window is out of sample for both: the champion was trained on older
   data. Neither run's artifacts are touched.
3. Gate (``mlflow.promotion``): promote when the challenger's MAE is lower
   (``require_lower_mae``) and the Diebold–Mariano test does not find it
   significantly worse at ``dm_alpha``. Both are computed on the paired
   observations, so the two MAEs cover the same periods.
4. Log a promotion run (tag ``kind=promotion``) with both MAEs, the DM
   statistic and p-value, the decision and both prediction sets.
5. On promote, move the champion alias to the challenger's version, tag it
   ``promoted=true`` / ``promoted_at`` and tag the old champion
   ``retired_at``.

``--dry-run`` prints the decision and changes nothing (no run, no alias).
Baselines are never candidates.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any

import mlflow
import numpy as np
import pandas as pd

from src.common.logsetup import setup_logging
from src.common.selection import open_superset
from src.config import load_config
from src.config.models import DMMode, PipelineConfig, PromotionConfig
from src.evaluation.main import score_run_predictions
from src.modeling.comparison import (
    NoTrajectoryError,
    PairedComparison,
    compare_frames,
)
from src.tracking.errors import alias_version
from src.tracking.runs import get_run_split
from src.tracking.tags import KIND_TAG, PROMOTED_TAG, STAGE
from src.tracking.training_runs import log_predictions_artifact

MODULE_LOGGER_NAME = "src.training.promote"
logger = logging.getLogger(MODULE_LOGGER_NAME)

#: ``kind`` tag value of promotion runs.
PROMOTION_KIND = "promotion"
#: Model-version tags written on promotion.
PROMOTED_AT_TAG = "promoted_at"
RETIRED_AT_TAG = "retired_at"
#: Prediction artifacts of the promotion run.
CHALLENGER_PREDICTIONS = "predictions_challenger.parquet"
CHAMPION_PREDICTIONS = "predictions_champion.parquet"

_BASELINE_PREFIX = "baseline_"


@dataclass(frozen=True)
class PromotionDecision:
    """The outcome of one promotion check.

    Attributes:
        model_type: Registered-model name.
        challenger_version: Version holding the challenger alias.
        challenger_run_id: Training run of the challenger.
        champion_version: Version holding the champion alias (``None`` when
            there is none yet).
        champion_run_id: Training run of the champion.
        promote: Whether the champion alias moves to the challenger.
        reason: Human-readable reason for the decision.
        mae_challenger: Challenger MAE on the paired window.
        mae_champion: Champion MAE on the paired window.
        dm_statistic: DM statistic (challenger minus champion; positive =
            challenger worse).
        dm_p_value: Two-sided DM p-value.
        dm_mode: The DM mode actually used.
        n_pairs: Number of paired observations.
    """

    model_type: str
    challenger_version: str
    challenger_run_id: str
    champion_version: str | None
    champion_run_id: str | None
    promote: bool
    reason: str
    mae_challenger: float | None = None
    mae_champion: float | None = None
    dm_statistic: float | None = None
    dm_p_value: float | None = None
    dm_mode: DMMode | None = None
    n_pairs: int | None = None


def gate(
    mae_challenger: float,
    mae_champion: float,
    dm_statistic: float,
    dm_p_value: float,
    policy: PromotionConfig,
) -> tuple[bool, str]:
    """Apply the promotion rule to the comparison results.

    Args:
        mae_challenger: Challenger MAE on the paired window.
        mae_champion: Champion MAE on the same window.
        dm_statistic: DM statistic of challenger minus champion losses.
        dm_p_value: Two-sided DM p-value.
        policy: ``mlflow.promotion``.

    Returns:
        ``(promote, reason)``.
    """
    if policy.require_lower_mae and not mae_challenger < mae_champion:
        return False, (
            f"challenger MAE {mae_challenger:.4f} is not lower than champion "
            f"MAE {mae_champion:.4f}"
        )
    if dm_p_value < policy.dm_alpha and dm_statistic > 0:
        return False, (
            f"challenger is significantly worse (DM p={dm_p_value:.4g} < "
            f"{policy.dm_alpha})"
        )
    return True, (
        f"challenger MAE {mae_challenger:.4f} vs champion {mae_champion:.4f}, "
        f"DM p={dm_p_value:.4g}"
    )


def _version_by_alias(
    client: mlflow.MlflowClient, model_type: str, alias: str
) -> Any | None:
    """The model version holding ``alias``, or ``None`` when it does not exist.

    Raises:
        TrackingUnavailableError: When the registry could not be asked — an
            outage must not look like "no champion" (that would promote the
            challenger without the gate).
    """
    return alias_version(client, model_type, alias)


def _is_baseline(model_type: str, version: Any) -> bool:
    """Whether a registered version is a baseline (never a candidate)."""
    tags = dict(getattr(version, "tags", None) or {})
    return model_type.startswith(_BASELINE_PREFIX) or tags.get("is_baseline") == "true"


def _compare(
    cfg: PipelineConfig, challenger: pd.DataFrame, champion: pd.DataFrame
) -> PairedComparison:
    """DM-compare the two prediction sets in the configured mode.

    Falls back to ``one_step`` when the trajectories are not comparable
    (a single-step run, or different horizons).
    """
    mode = cfg.mlflow.promotion.dm_mode
    kwargs: dict[str, Any] = {
        "loss": "abs",
        "candidate_id": "challenger",
        "reference_id": "champion",
    }
    try:
        return compare_frames(challenger, champion, mode=mode, **kwargs)
    except NoTrajectoryError as exc:
        logger.warning("trajectory comparison not possible (%s); using one_step", exc)
        return compare_frames(challenger, champion, mode="one_step", **kwargs)


def score_on_window(
    cfg: PipelineConfig, challenger_run_id: str, champion_run_id: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score both runs on the challenger's test window.

    Args:
        cfg: The validated config.
        challenger_run_id: The challenger's training run (its split sets the
            window).
        champion_run_id: The champion's training run.

    Returns:
        ``(challenger_predictions, champion_predictions)``.
    """
    frame, schema = open_superset(cfg)
    window_cfg = cfg.model_copy(
        update={"data": get_run_split(cfg, challenger_run_id, frame)}
    )
    logger.info(
        "Scoring on the challenger's test window: %s <= delivery date < %s",
        window_cfg.data.val_end,
        window_cfg.data.test_end or "end of data",
    )
    challenger = score_run_predictions(window_cfg, frame, schema, challenger_run_id)
    champion = score_run_predictions(window_cfg, frame, schema, champion_run_id)
    return challenger, champion


def decide(
    cfg: PipelineConfig, client: mlflow.MlflowClient, model_type: str
) -> tuple[PromotionDecision, tuple[pd.DataFrame, pd.DataFrame] | None]:
    """Resolve the aliases, score both models and apply the gate.

    Args:
        cfg: The validated config.
        client: MLflow client.
        model_type: Registered-model name.

    Returns:
        ``(decision, (challenger_predictions, champion_predictions))``; the
        predictions are ``None`` when nothing was scored (bootstrap, or the
        challenger already is the champion).

    Raises:
        ValueError: For a baseline model type or when no challenger exists.
    """
    mlflow_cfg = cfg.mlflow
    challenger = _version_by_alias(client, model_type, mlflow_cfg.challenger_alias)
    if challenger is None:
        logger.error(
            "no '%s' alias on model %s", mlflow_cfg.challenger_alias, model_type
        )
        raise ValueError(
            f"Model {model_type!r} has no {mlflow_cfg.challenger_alias!r} alias — "
            "train a model first (`make train`)."
        )
    if _is_baseline(model_type, challenger):
        logger.error("baseline model %s cannot be promoted", model_type)
        raise ValueError(f"Baselines are never promoted ({model_type!r}).")

    champion = _version_by_alias(client, model_type, mlflow_cfg.champion_alias)
    base = PromotionDecision(
        model_type=model_type,
        challenger_version=str(challenger.version),
        challenger_run_id=str(challenger.run_id),
        champion_version=None if champion is None else str(champion.version),
        champion_run_id=None if champion is None else str(champion.run_id),
        promote=False,
        reason="",
    )
    if champion is None:
        return replace(base, promote=True, reason="no champion yet (bootstrap)"), None
    if base.champion_version == base.challenger_version:
        return replace(base, reason="challenger already is the champion"), None

    predictions = score_on_window(cfg, str(challenger.run_id), str(champion.run_id))
    comparison = _compare(cfg, *predictions)
    mae_challenger = float(np.mean(comparison.candidate_losses))
    mae_champion = float(np.mean(comparison.reference_losses))
    promote, reason = gate(
        mae_challenger,
        mae_champion,
        comparison.result.statistic,
        comparison.result.p_value,
        mlflow_cfg.promotion,
    )
    return replace(
        base,
        promote=promote,
        reason=reason,
        mae_challenger=mae_challenger,
        mae_champion=mae_champion,
        dm_statistic=comparison.result.statistic,
        dm_p_value=comparison.result.p_value,
        dm_mode=comparison.mode,
        n_pairs=comparison.n_pairs,
    ), predictions


def log_promotion_run(
    cfg: PipelineConfig,
    decision: PromotionDecision,
    predictions: tuple[pd.DataFrame, pd.DataFrame] | None,
) -> str:
    """Log the decision as a promotion run (tag ``kind=promotion``).

    Args:
        cfg: The validated config.
        decision: The promotion decision.
        predictions: Both prediction sets, when the models were scored.

    Returns:
        The promotion run id.
    """
    mlflow.set_experiment(cfg.mlflow.experiment_name)
    with mlflow.start_run(run_name=f"promote-{decision.model_type}") as run:
        mlflow.set_tags(
            {
                KIND_TAG: PROMOTION_KIND,
                "stage": STAGE,
                "model_type": decision.model_type,
                "decision": "promote" if decision.promote else "keep",
                "reason": decision.reason,
            }
        )
        mlflow.log_params(
            {
                "challenger_version": decision.challenger_version,
                "challenger_run_id": decision.challenger_run_id,
                "champion_version": decision.champion_version or "none",
                "champion_run_id": decision.champion_run_id or "none",
                "dm_mode": decision.dm_mode or "none",
                "dm_alpha": cfg.mlflow.promotion.dm_alpha,
                "require_lower_mae": cfg.mlflow.promotion.require_lower_mae,
            }
        )
        metrics = {
            "mae_challenger": decision.mae_challenger,
            "mae_champion": decision.mae_champion,
            "dm_statistic": decision.dm_statistic,
            "dm_pvalue": decision.dm_p_value,
            "n_pairs": decision.n_pairs,
        }
        mlflow.log_metrics({k: float(v) for k, v in metrics.items() if v is not None})
        mlflow.log_metric("promoted", 1.0 if decision.promote else 0.0)
        if predictions is not None:
            log_predictions_artifact(predictions[0], CHALLENGER_PREDICTIONS)
            log_predictions_artifact(predictions[1], CHAMPION_PREDICTIONS)
        return str(run.info.run_id)


def apply_promotion(
    cfg: PipelineConfig, client: mlflow.MlflowClient, decision: PromotionDecision
) -> None:
    """Move the champion alias to the challenger and tag both versions.

    Args:
        cfg: The validated config.
        client: MLflow client.
        decision: A decision with ``promote=True``.
    """
    name = decision.model_type
    now = datetime.now(UTC).isoformat(timespec="seconds")
    client.set_registered_model_alias(
        name=name, alias=cfg.mlflow.champion_alias, version=decision.challenger_version
    )
    version = decision.challenger_version
    client.set_model_version_tag(name, version, PROMOTED_TAG, "true")
    client.set_model_version_tag(name, version, PROMOTED_AT_TAG, now)
    client.set_tag(decision.challenger_run_id, PROMOTED_TAG, "true")
    if decision.champion_version is not None:
        client.set_model_version_tag(
            name, decision.champion_version, RETIRED_AT_TAG, now
        )
    logger.info(
        "Model %s version %s set as '%s' alias (was %s)",
        name,
        decision.challenger_version,
        cfg.mlflow.champion_alias,
        decision.champion_version or "none",
    )


def _summary(decision: PromotionDecision) -> str:
    """One log line describing the decision."""
    verdict = "PROMOTE" if decision.promote else "KEEP champion"
    return (
        f"{verdict} — {decision.model_type}: challenger v{decision.challenger_version}"
        f" vs champion v{decision.champion_version or '-'}; {decision.reason}"
    )


def main(model_type: str | None = None, dry_run: bool = False) -> PromotionDecision:
    """Run the promotion check for one registered model.

    Args:
        model_type: Registered-model name (default
            ``serving.default_model_type``).
        dry_run: Only report the decision: no promotion run, no alias move.

    Returns:
        The decision.
    """
    cfg = load_config()
    # The whole ``src`` logger tree: every package this stage calls logs
    # with the same handlers and level.
    setup_logging(cfg.logging)
    logger.info("Stage: promote")
    model_type = model_type or cfg.serving.default_model_type
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    client = mlflow.MlflowClient()

    decision, predictions = decide(cfg, client, model_type)
    logger.info("%s", _summary(decision))
    if dry_run:
        logger.info("dry run: no promotion run logged, aliases unchanged")
        return decision
    if decision.challenger_version == decision.champion_version:
        return decision  # nothing was compared; re-runs leave no runs behind

    run_id = log_promotion_run(cfg, decision, predictions)
    logger.info("promotion run %s logged", run_id)
    if decision.promote:
        apply_promotion(cfg, client, decision)
    logger.info("Promote complete")
    return decision


if __name__ == "__main__":
    main()
