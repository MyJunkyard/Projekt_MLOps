"""monitoring/main.py — input-drift monitoring with Evidently.

``python -m src monitor [--run-id R] [--model-type T]`` compares the inputs a
model was trained on with the newest inputs:

- **Reference** — the monitored run's training rows: the superset restricted
  to the run's logged feature columns, NaN-dropped per subset as in training,
  before the run's resolved ``train_end``. The monitored run is the champion
  of ``T`` by default, so a promotion moves the reference with it. Without a
  champion, ``data.reference_path`` (written by featurise) is the fallback.
- **Current** — the newest ``monitoring.current_window_days`` delivery days of
  the superset (rows complete in the run's features; the realised target may
  still be missing).

Outputs:

- an Evidently report (``DataDriftPreset`` + ``DataSummaryPreset``) at
  ``{monitoring.report_dir}/{run_id}_{date}.html``;
- per family the median share of current values outside the training
  [p1, p99] range (``evaluation.drift.column_drift``), and the share of
  columns Evidently flags as drifted;
- MLflow metrics and artifacts (``monitoring/``) on the monitored run (after
  train) or on a new run tagged ``kind=monitoring`` (scheduled).

A family out-of-range share at or above ``monitoring.oor_share_fail`` marks
the result ``failed``; the CLI then exits with code 2. Evidently's
drifted-column share is informational: against a multi-year reference its
distance tests flag most columns in any four-week window, training months
included, so it does not separate good months from bad ones.

TODO: Stage 5 - current window from the served-input log once ``/forecast``
exists.
TODO: Stage 5 - fail on the realised forecast error of the served forecasts
(WS8).
"""

from __future__ import annotations

import logging
import shutil
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd

from src.common.clock import delivery_dates, market_tz
from src.common.logsetup import setup_logging
from src.common.schema import FeatureSchema
from src.common.selection import (
    drop_selected_nan_rows,
    open_superset,
    resolve_selection,
)
from src.common.splits import get_split_masks
from src.config import load_config
from src.config.models import DataConfig, PipelineConfig
from src.evaluation.drift import column_drift
from src.evaluation.reporting import (
    get_model_run_id,
    get_run_split,
    resolve_evaluate_columns,
)
from src.training.registry import KIND_TAG, STAGE

MODULE_LOGGER_NAME = "src.monitoring.main"
logger = logging.getLogger(MODULE_LOGGER_NAME)

#: ``kind`` tag value of scheduled monitoring runs.
MONITORING_KIND = "monitoring"
#: MLflow artifact directory of the report files.
ARTIFACT_DIR = "monitoring"
#: Report label when no run is monitored (reference-file fallback).
REFERENCE_LABEL = "reference"
#: Shared-model input built at score time, never a superset column.
_HORIZON_STEP = "horizon_step"


@dataclass(frozen=True)
class DriftSummary:
    """Evidently's column-drift verdicts.

    Attributes:
        share: Fraction of monitored columns that drifted.
        n_drifted: Number of drifted columns.
        columns: One row per column: ``column``, ``method``, ``threshold``,
            ``value`` (p-value or distance) and ``drifted``.
    """

    share: float
    n_drifted: int
    columns: pd.DataFrame


@dataclass(frozen=True)
class MonitorResult:
    """The outcome of one monitoring check.

    Attributes:
        run_id: The monitored training run (``None`` for the fallback).
        drift_share: Fraction of feature columns Evidently flags as drifted
            (informational).
        n_drifted: Number of drifted feature columns.
        n_columns: Number of monitored feature columns.
        oor_share_max: The highest family out-of-range share (0 when no
            family is monitored).
        oor_family: The family with that share.
        failed: ``oor_share_max >= monitoring.oor_share_fail``.
        family_table: Per family: median ``share_outside`` and ``shift``.
        report_path: The local HTML report.
        mlflow_run_id: The run the results were logged to.
    """

    run_id: str | None
    drift_share: float
    n_drifted: int
    n_columns: int
    oor_share_max: float
    oor_family: str | None
    failed: bool
    family_table: pd.DataFrame
    report_path: Path
    mlflow_run_id: str | None


# ---------------------------------------------------------------------------
# Frames
# ---------------------------------------------------------------------------


def _model_columns(columns: list[str]) -> list[str]:
    """The run's columns without the score-time ``horizon_step`` input."""
    return [c for c in columns if c != _HORIZON_STEP]


def build_reference(
    frame: pd.DataFrame, columns: list[str], data: DataConfig
) -> pd.DataFrame:
    """The training rows of a run, restricted to its feature columns.

    Args:
        frame: The superset.
        columns: The run's feature columns (``horizon_step`` is ignored).
        data: ``DataConfig`` with the run's resolved split boundaries.

    Returns:
        Rows before ``train_end`` that are complete in ``columns`` and the
        target (the per-subset NaN drop of training), with ``columns`` only.
    """
    cols = _model_columns(columns)
    clean = drop_selected_nan_rows(frame, cols, data.target_col)
    train_mask, _, _ = get_split_masks(clean, data)
    return clean.loc[train_mask, cols].reset_index(drop=True)


def build_current(
    frame: pd.DataFrame, columns: list[str], data: DataConfig, window_days: int
) -> pd.DataFrame:
    """The newest ``window_days`` delivery days, restricted to ``columns``.

    Only the features must be complete: the newest days may not have a
    realised target yet.

    Args:
        frame: The superset (with ``timestamp``).
        columns: The run's feature columns (``horizon_step`` is ignored).
        data: ``DataConfig`` (bidding zone → local delivery dates).
        window_days: Number of delivery days.

    Returns:
        The window's rows with ``columns`` only.

    Raises:
        ValueError: If no row is complete in ``columns``.
    """
    cols = _model_columns(columns)
    complete = frame.dropna(subset=cols)
    if complete.empty:
        raise ValueError(
            f"No superset row is complete in the {len(cols)} monitored columns; "
            "re-run `make featurise`."
        )
    days = delivery_dates(complete["timestamp"], market_tz(data.entsoe.bidding_zone))
    newest = np.sort(days.unique())[-window_days:]
    in_window = np.asarray(days.isin(newest))
    return complete.loc[in_window, cols].reset_index(drop=True)


def _as_numeric(frame: pd.DataFrame) -> pd.DataFrame:
    """Bool columns as 0/1 so every feature is compared as numerical."""
    bools = frame.select_dtypes(include="bool").columns
    return frame.astype(dict.fromkeys(bools, "int64")) if len(bools) else frame


# ---------------------------------------------------------------------------
# Drift statistics
# ---------------------------------------------------------------------------


def evidently_report(reference: pd.DataFrame, current: pd.DataFrame) -> Any:
    """Run Evidently's data-drift and data-summary presets.

    Args:
        reference: Reference rows (numerical columns).
        current: Current rows with the same columns.

    Returns:
        The Evidently ``Snapshot`` (``save_html``, ``dict``).
    """
    # Imported here: Evidently is slow to import and only this stage needs it.
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset, DataSummaryPreset

    reference = _as_numeric(reference)
    current = _as_numeric(current)
    definition = DataDefinition(numerical_columns=list(reference.columns))
    report = Report([DataDriftPreset(), DataSummaryPreset()])
    return report.run(
        Dataset.from_pandas(current, data_definition=definition),
        Dataset.from_pandas(reference, data_definition=definition),
    )


def _metric_type(metric: dict[str, Any]) -> str:
    return str(metric.get("config", {}).get("type", "")).rsplit(":", 1)[-1]


def drift_summary(snapshot_dict: dict[str, Any]) -> DriftSummary:
    """Extract the column-drift verdicts from ``Snapshot.dict()``.

    A column drifted when its p-value is below the threshold (statistical
    tests) or its distance is at or above it (distance methods, which
    Evidently picks for large samples).

    Args:
        snapshot_dict: ``snapshot.dict()`` of :func:`evidently_report`.

    Returns:
        The drift share, count and per-column table.

    Raises:
        ValueError: If the snapshot has no ``DriftedColumnsCount`` metric.
    """
    metrics = snapshot_dict.get("metrics", [])
    counts = [m for m in metrics if _metric_type(m) == "DriftedColumnsCount"]
    if not counts:
        raise ValueError("Evidently snapshot has no DriftedColumnsCount metric")
    value = counts[0]["value"]
    rows = []
    for metric in metrics:
        if _metric_type(metric) != "ValueDrift":
            continue
        config = metric["config"]
        method = str(config.get("method", ""))
        threshold = float(config["threshold"])
        score = float(metric["value"])
        drifted = score < threshold if "p_value" in method else score >= threshold
        rows.append(
            {
                "column": config["column"],
                "method": method,
                "threshold": threshold,
                "value": score,
                "drifted": drifted,
            }
        )
    columns = pd.DataFrame(
        rows, columns=["column", "method", "threshold", "value", "drifted"]
    )
    return DriftSummary(
        share=float(value["share"]), n_drifted=int(value["count"]), columns=columns
    )


def family_out_of_range(
    reference: pd.DataFrame, current: pd.DataFrame, schema: FeatureSchema
) -> pd.DataFrame:
    """Per family: share of current values outside the training [p1, p99].

    ``evaluation.drift.column_drift`` with the reference as the training rows
    and the current window as one bucket. About 2 % is expected without
    drift.

    Args:
        reference: Reference rows.
        current: Current rows with the same columns.
        schema: Schema covering the columns (their families).

    Returns:
        Indexed by family: the median ``share_outside`` and ``shift`` of its
        columns, sorted by ``share_outside`` descending.
    """
    both = pd.concat([reference, current], ignore_index=True)
    is_reference = np.r_[np.ones(len(reference), bool), np.zeros(len(current), bool)]
    buckets = np.where(is_reference, -1, 0)
    table = column_drift(both, schema, is_reference, buckets)
    if table.empty:
        return pd.DataFrame(columns=["share_outside", "shift"])
    by_family = table.groupby("family")[["share_outside", "shift"]].median()
    return by_family.sort_values("share_outside", ascending=False)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def _frames(
    cfg: PipelineConfig, run_id: str | None
) -> tuple[pd.DataFrame, pd.DataFrame, FeatureSchema]:
    """Reference, current and the columns' schema for ``run_id`` (or fallback)."""
    frame, schema = open_superset(cfg)
    if run_id is not None:
        columns, subset = resolve_evaluate_columns(cfg, schema, run_id=run_id)
        data = get_run_split(cfg, run_id, frame)
        reference = build_reference(frame, columns, data)
    else:
        path = Path(cfg.data.reference_path)
        if not path.exists():
            raise FileNotFoundError(
                f"No champion to monitor and no reference dataset at {path}. "
                "Train a model, or run `make featurise` to write the reference."
            )
        logger.warning("No champion run; using the reference dataset %s", path)
        columns = resolve_selection(schema, cfg.features.select)
        subset = schema.subset(columns)
        data = cfg.data
        reference = pd.read_parquet(path, columns=columns)
    current = build_current(frame, columns, data, cfg.monitoring.current_window_days)
    return reference, current, subset


def _log_results(
    cfg: PipelineConfig,
    result: MonitorResult,
    summary: DriftSummary,
    n_rows: tuple[int, int],
    model_type: str,
    log_to_run: bool,
) -> str:
    """Log metrics and artifacts; return the MLflow run id used."""
    metrics = {
        "drift_share": result.drift_share,
        "drift_detected": float(result.failed),
        "n_drifted_columns": float(result.n_drifted),
        "n_monitored_columns": float(result.n_columns),
        "oor_share_max": result.oor_share_max,
        "n_reference_rows": float(n_rows[0]),
        "n_current_rows": float(n_rows[1]),
    }
    for family, row in result.family_table.iterrows():
        if pd.notna(row["share_outside"]):
            metrics[f"oor_share_{family}"] = float(row["share_outside"])

    tmp = Path(tempfile.mkdtemp(prefix="monitoring_"))
    try:
        family_csv = tmp / "family_drift.csv"
        result.family_table.to_csv(family_csv, index_label="family")
        columns_csv = tmp / "column_drift.csv"
        summary.columns.to_csv(columns_csv, index=False)

        if log_to_run and result.run_id is not None:
            context = mlflow.start_run(run_id=result.run_id)
        else:
            mlflow.set_experiment(cfg.mlflow.experiment_name)
            context = mlflow.start_run(run_name=f"monitor-{model_type}")
        with context as run:
            if not (log_to_run and result.run_id is not None):
                mlflow.set_tags(
                    {
                        KIND_TAG: MONITORING_KIND,
                        "stage": STAGE,
                        "model_type": model_type,
                        "monitored_run_id": result.run_id or "none",
                    }
                )
            mlflow.log_metrics(metrics)
            for path in (result.report_path, family_csv, columns_csv):
                mlflow.log_artifact(str(path), artifact_path=ARTIFACT_DIR)
            return str(run.info.run_id)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def monitor(
    cfg: PipelineConfig,
    run_id: str | None = None,
    model_type: str | None = None,
    log_to_run: bool = False,
) -> MonitorResult:
    """Compare a run's training inputs with the newest inputs.

    Args:
        cfg: The validated config.
        run_id: The run to monitor (default: the champion of ``model_type``).
        model_type: Registered model (default ``serving.default_model_type``).
        log_to_run: Log to ``run_id`` itself (the train hook) instead of a new
            ``kind=monitoring`` run.

    Returns:
        The result; ``failed`` when a family's out-of-range share reaches
        ``monitoring.oor_share_fail``.

    Raises:
        FileNotFoundError: Without a champion and without the reference file.
    """
    model_type = model_type or cfg.serving.default_model_type
    if run_id is None:
        run_id = get_model_run_id(cfg, model_type)
    reference, current, schema = _frames(cfg, run_id)
    logger.info(
        "Monitoring %s: %s reference rows vs %s current rows, %d columns",
        run_id or REFERENCE_LABEL,
        f"{len(reference):,}",
        f"{len(current):,}",
        reference.shape[1],
    )

    snapshot = evidently_report(reference, current)
    summary = drift_summary(snapshot.dict())
    families = family_out_of_range(reference, current, schema)

    report_dir = Path(cfg.monitoring.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    today = datetime.now(UTC).date().isoformat()
    report_path = report_dir / f"{run_id or REFERENCE_LABEL}_{today}.html"
    snapshot.save_html(str(report_path))

    oor = families["share_outside"].dropna()
    oor_family = str(oor.idxmax()) if not oor.empty else None
    oor_share_max = float(oor.max()) if not oor.empty else 0.0
    result = MonitorResult(
        run_id=run_id,
        drift_share=summary.share,
        n_drifted=summary.n_drifted,
        n_columns=reference.shape[1],
        oor_share_max=oor_share_max,
        oor_family=oor_family,
        failed=oor_share_max >= cfg.monitoring.oor_share_fail,
        family_table=families,
        report_path=report_path,
        mlflow_run_id=None,
    )
    mlflow_run_id = _log_results(
        cfg, result, summary, (len(reference), len(current)), model_type, log_to_run
    )
    logger.info(
        "Out of range: %s %.1f%% (fail at %.0f%%) — %s; Evidently flags %d/%d "
        "columns; report %s",
        oor_family or "no family",
        100 * oor_share_max,
        100 * cfg.monitoring.oor_share_fail,
        "FAIL" if result.failed else "ok",
        result.n_drifted,
        result.n_columns,
        report_path,
    )
    if not families.empty:
        top = families.head(3)["share_outside"]
        logger.info(
            "Highest out-of-range families: %s",
            ", ".join(f"{name}={share:.1%}" for name, share in top.items()),
        )
    return MonitorResult(**{**result.__dict__, "mlflow_run_id": mlflow_run_id})


def main(run_id: str | None = None, model_type: str | None = None) -> MonitorResult:
    """Monitor the champion (or ``run_id``) and log a ``kind=monitoring`` run.

    Args:
        run_id: The run to monitor (default: the champion).
        model_type: Registered model (default ``serving.default_model_type``).

    Returns:
        The result; the CLI exits with code 2 when ``result.failed``.
    """
    cfg = load_config()
    # The whole ``src`` logger tree: every package this stage calls logs
    # with the same handlers and level.
    setup_logging(cfg.logging)
    logger.info("Stage: monitor")
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    result = monitor(cfg, run_id=run_id, model_type=model_type)
    logger.info("Monitor complete")
    return result


if __name__ == "__main__":
    main()
