"""evaluation/report.py — cross-run comparison table.

``make report`` reads the MLflow tracking store of record and prints a markdown
comparison of runs, which makes logged runs *readable back* as experiments.
The plain table is a pure reader (no MLflow writes, no files; it only prints
to stdout). ``--dm`` is the one exception: it records each
candidate's result on that candidate run, per DM mode (``dm_pvalue_<mode>`` /
``dm_lags_<mode>`` metrics, ``dm_verdict_<mode>`` / ``dm_reference_run_id_<mode>``
tags — see ``log_dm_result``).

Selection is **explicit-args-first**: a ``run_id`` (one run) wins over the tag
filters; ``series`` / ``exp_id`` become an MLflow filter string on the
``series`` / ``exp_id`` run tags written via ``mlflow.run_tags``.
No filter at all → the whole experiment, capped (newest-first) so an
accidental full dump stays readable.

``--dm`` compares one or more candidate runs to a DM reference run
using ``predictions_{split}.parquet`` artifacts and the loss binding from
``src.modeling.comparison``. A single candidate (``--run-id``) or a whole
series (``--series``) may be compared against one reference
(``--reference`` or ``evaluation.dm_reference_run_id``), in the mode set by
``--dm-mode`` or ``evaluation.dm_mode`` (``one_step`` / ``trajectory``, see
``modeling.comparison``). See ``docs/contracts.md`` §6.
"""

import argparse
import logging
import sys
from collections.abc import Sequence

import mlflow

from src.config import load_config
from src.config.models import DMMode, PipelineConfig
from src.modeling import comparison
from src.tracking.runs import log_to_run, read_predictions

MODULE_LOGGER_NAME = "src.evaluation.report"
logger = logging.getLogger(MODULE_LOGGER_NAME)

#: Experiment params shown as columns, in order: config echoes (dotted config
#: paths, see ``tracking.training_runs.config_echo``) followed by derived run facts
#: — the settings that define an experiment, readable back in one table.
REPORT_PARAM_COLUMNS: tuple[str, ...] = (
    "model.type",
    "temporal.resolution",
    "temporal.horizon",
    "temporal.strategy",
    "temporal.target_aggregation",
    "features.target.derivative.order",
    "features.target.derivative.smooth_windows",
    "features.weather.derivative.order",
    "features.weather.derivative.smooth_windows",
    "features.select.families",
    "features.select.columns",
    "superset_families",
    "feature_families",
    "n_features",
    "n_features_known",
    "n_features_observed",
    "n_rows_train",
    "n_rows_val",
    "n_rows_test",
)

#: Diagnostic columns of ``--diagnostics`` (``evaluation.diagnostics``; test
#: split), shown next to the primary metric.
DIAGNOSTIC_REPORT_COLUMNS: tuple[str, ...] = (
    "diag_test_bias",
    "diag_test_p90_ae",
    "diag_test_skill_persistence",
    "diag_test_day_win_persistence",
    "diag_test_top_mae",
    "diag_test_neg_mae",
    "diag_test_neg_recall",
    "diag_test_shape_corr_median",
)

#: Cap on runs returned when no explicit filter is given, so an accidental full
#: experiment dump stays readable. Newest-first.
DEFAULT_MAX_RESULTS = 50


def _build_filter_string(series: str | None, exp_id: str | None) -> str | None:
    """Build an MLflow ``search_runs`` filter string from the tag selectors.

    ``series`` / ``exp_id`` map to the ``series`` / ``exp_id`` run tags that
    the config's ``mlflow.run_tags`` writes verbatim. Both may be combined with ``and``.

    Args:
        series: Optional ``series`` tag value to match.
        exp_id: Optional ``exp_id`` tag value to match.

    Returns:
        The filter string, or ``None`` when neither selector is given (no
        filter → the whole experiment).
    """
    clauses = []
    if exp_id is not None:
        clauses.append(f"tags.`exp_id` = '{exp_id}'")
    if series is not None:
        clauses.append(f"tags.`series` = '{series}'")
    return " and ".join(clauses) if clauses else None


def _select_runs(
    client: mlflow.MlflowClient,
    experiment_id: str,
    *,
    run_id: str | None,
    series: str | None,
    exp_id: str | None,
    max_results: int = DEFAULT_MAX_RESULTS,
) -> list:
    """Select runs from the tracking store, explicit-args-first.

    A ``run_id`` addresses exactly one run and wins over any tag filter. With no
    ``run_id`` the ``series``/``exp_id`` tags filter the experiment (see
    :func:`_build_filter_string`); with no filter at all the whole experiment is
    returned, newest-first and capped.

    Args:
        client: An MLflow tracking client.
        experiment_id: The experiment to search.
        run_id: Optional single run to select (wins over the tag filters).
        series: Optional ``series`` tag value.
        exp_id: Optional ``exp_id`` tag value.
        max_results: Cap when no explicit ``run_id`` is given.

    Returns:
        The selected MLflow run objects, newest-first. Promotion and
        monitoring runs (any ``kind`` tag) are left out unless addressed by
        ``run_id``.
    """
    if run_id is not None:
        run = client.get_run(run_id)
        return [run]

    filter_string = _build_filter_string(series, exp_id)
    runs = client.search_runs(
        experiment_ids=[experiment_id],
        # MLflow treats an empty filter string as "no filter" (whole
        # experiment); _build_filter_string returns None for that case.
        filter_string=filter_string or "",
        max_results=max_results,
        order_by=["attributes.start_time DESC"],
    )
    # Promotion and monitoring runs record a decision or a report, not a model.
    return [r for r in runs if "kind" not in r.data.tags]


def _format_row(run, metric_names: Sequence[str]) -> dict[str, str]:
    """Flatten one run into a row of display strings (blank when absent).

    Columns are the run name, the experiment params, and the evaluation
    metrics. A run with no evaluation metrics yet shows blanks for those — the
    table is what *shows* which arms still need ``make evaluate RUN_ID=``.
    Multi-step runs (direct/shared/native) log per-step ``{metric}_h{h}``
    plus ``{metric}_h_mean``; the mean is shown under the plain metric name.

    Args:
        run: An MLflow run object.
        metric_names: Metric column names to include (from ``evaluation.metrics``).

    Returns:
        A dict of column name → display string.
    """
    row: dict[str, str] = {
        "run_name": run.data.tags.get("mlflow.runName", run.info.run_id)
    }
    for key in REPORT_PARAM_COLUMNS:
        row[key] = run.data.params.get(key, "")
    for metric in metric_names:
        value = run.data.metrics.get(metric)
        if value is None:
            value = run.data.metrics.get(f"{metric}_h_mean")
        row[metric] = "" if value is None else f"{value:.4f}"
    return row


def _format_diagnostics_row(run, primary: str) -> dict[str, str]:
    """One run of the ``--diagnostics`` table ("—" where a value is missing).

    Args:
        run: An MLflow run object.
        primary: The primary metric (its ``_h_mean`` for multi-step runs).

    Returns:
        A dict of column name → display string.
    """
    metrics = run.data.metrics
    value = metrics.get(primary, metrics.get(f"{primary}_h_mean"))
    row: dict[str, str] = {
        "run_name": run.data.tags.get("mlflow.runName", run.info.run_id),
        "exp_id": run.data.tags.get("exp_id", ""),
        "arm": run.data.tags.get("arm", ""),
        primary: "—" if value is None else f"{value:.4f}",
    }
    for key in DIAGNOSTIC_REPORT_COLUMNS:
        diag = metrics.get(key)
        row[key] = "—" if diag is None else f"{diag:.3f}"
    return row


def _render_markdown(rows: list[dict[str, str]], columns: list[str]) -> str:
    """Render the rows as a GitHub-flavoured markdown table.

    Args:
        rows: One dict per run (column name → display string).
        columns: Ordered column names.

    Returns:
        The markdown table as a single string (empty rows → a note).
    """
    if not rows:
        return "_No runs matched the selection._"
    header = "| " + " | ".join(columns) + " |"
    divider = "| " + " | ".join("---" for _ in columns) + " |"
    body = [
        "| " + " | ".join(str(row.get(col, "")) for col in columns) + " |"
        for row in rows
    ]
    return "\n".join([header, divider, *body])


def build_report(
    cfg: PipelineConfig,
    run_id: str | None = None,
    series: str | None = None,
    exp_id: str | None = None,
    dm: bool | None = None,
    reference: str | None = None,
    split: str = "test",
    dm_mode: DMMode | None = None,
    diagnostics: bool = False,
) -> str:
    """Build the cross-run comparison table as a markdown string.

    Args:
        cfg: The validated ``PipelineConfig`` (uses ``mlflow`` for the tracking
            URI/experiment and ``evaluation.metrics`` for the metric columns).
        run_id: Optional single run to report on (wins over the tag filters).
        series: Optional ``series`` tag value to filter on.
        exp_id: Optional ``exp_id`` tag value to filter on.
        dm: When truthy, build a Diebold–Mariano comparison table instead of
            the regular run table.
        reference: Optional MLflow run ID of the DM reference run. Falls back
            to ``cfg.evaluation.dm_reference_run_id``.
        split: Predictions split to compare — ``"test"`` or ``"val"``.
        dm_mode: DM mode override (``one_step`` / ``trajectory``); falls back
            to ``cfg.evaluation.dm_mode``.
        diagnostics: Show the compact diagnostics table (run, ``exp_id``,
            ``arm``, primary metric and :data:`DIAGNOSTIC_REPORT_COLUMNS`;
            baseline runs left out) instead of the parameter table.

    Returns:
        The markdown table.

    Raises:
        ValueError: If DM is requested but no reference can be resolved,
            or if the reference run lacks predictions artifacts.
    """
    if dm:
        return build_dm_report(
            cfg,
            run_id=run_id,
            series=series,
            exp_id=exp_id,
            reference=reference,
            split=split,
            dm_mode=dm_mode,
        )

    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    client = mlflow.MlflowClient()
    experiment = client.get_experiment_by_name(cfg.mlflow.experiment_name)
    if experiment is None:
        return (
            f"_Experiment {cfg.mlflow.experiment_name!r} not found — "
            "run `make train` first._"
        )

    runs = _select_runs(
        client,
        experiment.experiment_id,
        run_id=run_id,
        series=series,
        exp_id=exp_id,
    )

    if diagnostics:
        primary = cfg.evaluation.primary_metric
        columns = ["run_name", "exp_id", "arm", primary, *DIAGNOSTIC_REPORT_COLUMNS]
        # Baseline runs carry no diagnostics (they appear inside each run's).
        candidates = [r for r in runs if r.data.tags.get("is_baseline") != "true"]
        return _render_markdown(
            [_format_diagnostics_row(run, primary) for run in candidates], columns
        )

    metric_names = list(cfg.evaluation.metrics)
    columns = ["run_name", *REPORT_PARAM_COLUMNS, *metric_names]
    rows = [_format_row(run, metric_names) for run in runs]
    return _render_markdown(rows, columns)


def build_dm_report(
    cfg: PipelineConfig,
    run_id: str | None = None,
    series: str | None = None,
    exp_id: str | None = None,
    reference: str | None = None,
    split: str = "test",
    dm_mode: DMMode | None = None,
) -> str:
    """Build a Diebold–Mariano comparison table as a markdown string.

    Delegates to ``comparison.compare_runs`` for the per-candidate test and
    ``log_dm_result`` for MLflow logging of each row.

    Args:
        cfg: The validated ``PipelineConfig``.
        run_id: Optional single candidate run (wins over tag filters).
        series: Optional ``series`` tag value to filter candidates on.
        exp_id: Optional ``exp_id`` tag value to filter candidates on.
        reference: Optional MLflow run ID of the DM reference run. Falls back
            to ``cfg.evaluation.dm_reference_run_id``.
        split: Predictions split to compare — ``"test"`` or ``"val"``.
        dm_mode: ``one_step`` or ``trajectory``; falls back to
            ``cfg.evaluation.dm_mode``.

    Returns:
        The markdown table, one row per candidate, with a footnote on
        reading the verdict and the mode's lag rule.

    Raises:
        ValueError: If no reference can be resolved, if the candidate is the
            reference itself, if the reference run lacks predictions
            artifacts (the message names `make evaluate RUN_ID=`), or if
            ``primary_metric`` has no DM loss binding. With ``dm_test``
            false nothing is raised: the regular table is returned with a
            note.
    """
    if not cfg.evaluation.dm_test:
        logger.warning(
            "DM requested but evaluation.dm_test is false — rendering the "
            "regular comparison table with a DM-disabled note."
        )
        table = build_report(
            cfg,
            run_id=run_id,
            series=series,
            exp_id=exp_id,
            dm=False,
        )
        return table + "\n\n_DM disabled by evaluation.dm_test._"

    # --- resolve the reference run (before touching MLflow) -------------
    ref_id = reference or cfg.evaluation.dm_reference_run_id
    if ref_id is None:
        raise ValueError(
            "--reference (or evaluation.dm_reference_run_id) is required for "
            "the DM comparison: the reference run must be a run that has "
            "already been scored via `make evaluate RUN_ID=<reference>`."
        )

    # --- select candidates (run_id wins; candidate == reference refused) --
    if run_id is not None and run_id == ref_id:
        raise ValueError(
            f"Candidate run {run_id} is the same as the reference run "
            f"{ref_id} — cannot compare a run to itself."
        )

    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    client = mlflow.MlflowClient()
    experiment = client.get_experiment_by_name(cfg.mlflow.experiment_name)
    if experiment is None:
        return (
            f"_Experiment {cfg.mlflow.experiment_name!r} not found — "
            "run `make train` first._"
        )

    runs = _select_runs(
        client,
        experiment.experiment_id,
        run_id=run_id,
        series=series,
        exp_id=exp_id,
    )
    candidate_ids = [run.info.run_id for run in runs]
    if not candidate_ids:
        return "_No candidate runs found for the given filter._"

    mode: DMMode = dm_mode or cfg.evaluation.dm_mode

    # --- reference predictions (hard guard: missing → whole command fails) --
    try:
        if mode == "trajectory":
            comparison.load_trajectories(read_predictions, ref_id, split)
        else:
            comparison.load_predictions(read_predictions, ref_id, split)
    except comparison.NoTrajectoryError as exc:
        raise ValueError(
            f"Reference run {ref_id} is a single_step run — DM trajectory mode "
            "needs a multi-step reference with the candidates' horizon "
            "(a direct/shared/native run)."
        ) from exc
    except ValueError as exc:
        raise ValueError(
            f"Reference run {ref_id} has no predictions_{split}.parquet "
            "artifact — score it first with `make evaluate RUN_ID="
            f"{ref_id} --split {split}` (or retrain it if it was logged "
            "without predictions artifacts)."
        ) from exc

    # --- derive loss from primary_metric (closed binding) ------------------
    primary = cfg.evaluation.primary_metric
    if primary == "mae":
        loss = "abs"
    elif primary == "rmse":
        loss = "sq"
    else:
        raise ValueError(
            f"DM loss binding is closed: primary_metric {primary!r} is not "
            f"'mae' (-> 'abs') or 'rmse' (-> 'sq')."
        )

    # --- run DM tests and log each row -----------------------------------
    rows = comparison.compare_runs(
        read_predictions,
        candidate_ids,
        ref_id,
        split=split,
        loss=loss,
        mode=mode,
    )
    for row in rows:
        log_dm_result(cfg, row.candidate_id, ref_id, row)

    # --- render -----------------------------------------------------------
    dm_columns = [
        "candidate",
        "reference",
        "mode",
        "split",
        "loss",
        "n_pairs",
        "lags",
        "statistic",
        "p_value",
        "verdict",
    ]
    dm_rows = [
        {
            "candidate": r.candidate_id[:12],
            "reference": r.reference_id[:12],
            "mode": r.mode,
            "split": r.split,
            "loss": r.loss,
            "n_pairs": str(r.n_pairs) if r.n_pairs is not None else "—",
            "lags": str(r.lags) if r.lags is not None else "—",
            "statistic": (f"{r.statistic:.4f}" if r.statistic is not None else "—"),
            "p_value": f"{r.p_value:.4f}" if r.p_value is not None else "—",
            "verdict": r.verdict,
        }
        for r in rows
    ]
    table = _render_markdown(dm_rows, dm_columns)

    # --- footnotes ----------------------------------------------------------
    table += _DM_MODE_NOTES[mode]
    table += (
        '\n\n_F8: verdict column is paired with this footnote — “significant" '
        "means a measurable difference on this split, not a ship-it signal. "
        "Promotion stays `evaluate`-champion-alias only._"
    )
    return table


#: Footnote per DM mode: what is paired and which lag rule applies.
_DM_MODE_NOTES: dict[str, str] = {
    "one_step": (
        "\n\n_Mode one_step: errors of each origin's own period(s) (the "
        "day-ahead hours; multi-step runs contribute lead 0) paired on the "
        "target time; HLN with h=1; HAC lags = floor(4·(n/100)^(2/9)) "
        "(Newey–West)._"
    ),
    "trajectory": (
        "\n\n_Mode trajectory: per forecast origin, the mean loss over steps "
        "1..H, paired on the origin; HLN with h = origin periods spanned "
        "(1 for the day-ahead day); HAC lags = max(h−1, "
        "floor(4·(n/100)^(2/9)))._"
    ),
}


def build_parser() -> argparse.ArgumentParser:
    """Build the argparse parser for the ``report`` subcommand."""
    parser = argparse.ArgumentParser(
        prog="src report",
        description="Compare MLflow runs as a markdown table.",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Report a single run by ID (wins over --series/--exp-id).",
    )
    parser.add_argument(
        "--series", default=None, help="Filter runs by the series run tag."
    )
    parser.add_argument(
        "--exp-id", default=None, help="Filter runs by the exp_id run tag."
    )
    parser.add_argument(
        "--dm",
        action="store_true",
        default=None,
        help="Compare runs to the DM reference run.",
    )
    parser.add_argument(
        "--reference",
        default=None,
        help="MLflow run ID of the DM reference (overrides dm_reference_run_id).",
    )
    parser.add_argument(
        "--split",
        default="test",
        choices=["test", "val"],
        help="Predictions split to compare (default: test).",
    )
    parser.add_argument(
        "--dm-mode",
        default=None,
        choices=["one_step", "trajectory"],
        help="DM comparison mode (overrides evaluation.dm_mode).",
    )
    parser.add_argument(
        "--diagnostics",
        action="store_true",
        help="Show the test-split diagnostics table instead of the params table.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """Parse args and print the comparison table to stdout."""
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load_config()
    table = build_report(
        cfg,
        run_id=args.run_id,
        series=args.series,
        exp_id=args.exp_id,
        dm=args.dm,
        reference=args.reference,
        split=args.split,
        dm_mode=args.dm_mode,
        diagnostics=args.diagnostics,
    )
    sys.stdout.write(f"{table}\n")


if __name__ == "__main__":
    main()


def log_dm_result(
    cfg: PipelineConfig,
    candidate_run_id: str,
    reference_run_id: str,
    row: comparison.DMRow,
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
        row: The comparison row from ``comparison.compare_runs``.
    """
    suffix = row.mode
    metrics: dict[str, float] = {}
    if row.p_value is not None:
        metrics[f"dm_pvalue_{suffix}"] = row.p_value
    if row.lags is not None:
        metrics[f"dm_lags_{suffix}"] = row.lags
    tags = {
        f"dm_verdict_{suffix}": row.verdict,
        f"dm_reference_run_id_{suffix}": reference_run_id,
    }
    log_to_run(cfg, candidate_run_id, metrics=metrics, tags=tags)
