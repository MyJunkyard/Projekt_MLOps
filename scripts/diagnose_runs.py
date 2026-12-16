r"""scripts/diagnose_runs.py — add evaluation diagnostics to existing runs.

Usage (from the repository root, venv active, MLflow up)::

    python scripts/diagnose_runs.py --series A B F
    python scripts/diagnose_runs.py --runs <run_id> --splits test --dry-run
    python scripts/diagnose_runs.py --series C \
        --config configs/series_c/exp_012_daily_shared.yaml

For every selected run (baselines excluded) and split, reads the logged
``predictions_{split}.parquet``, computes the diagnostics of
``src/evaluation/diagnostics.py`` against the naive baselines on the same
periods, and logs the ``diag_{split}_*`` metrics and the diagnostic artifacts
onto that run — the same keys a new run gets from train (val) and evaluate
(test). Re-running overwrites the values (idempotent). ``--dry-run`` prints the
key diagnostics and logs nothing.

``--config`` supplies the superset whose price history feeds the baselines
(default ``configs/ref.yaml``: hourly); runs of another resolution are
skipped with a warning — diagnose them with a config of their resolution.
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config.loader import CONFIG_ENV_VAR, load_config  # noqa: E402

MODULE_LOGGER_NAME = "scripts.diagnose_runs"
logger = logging.getLogger(MODULE_LOGGER_NAME)

DEFAULT_CONFIG = Path("configs/ref.yaml")
SPLITS = ("val", "test")

#: Diagnostics printed per run and split.
SUMMARY_KEYS = (
    "bias",
    "p90_ae",
    "skill_persistence",
    "day_win_persistence",
    "top_mae",
    "neg_mae",
)


def build_parser() -> argparse.ArgumentParser:
    """Command-line interface."""
    parser = argparse.ArgumentParser(
        prog="diagnose_runs",
        description="Compute and log evaluation diagnostics for existing runs.",
    )
    parser.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG, help="Config YAML file."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--runs", nargs="+", metavar="RUN_ID", help="MLflow run ids.")
    source.add_argument(
        "--series", nargs="+", metavar="SERIES", help="Series tags (e.g. A F)."
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=SPLITS,
        default=list(SPLITS),
        help="Splits to diagnose (default: val test).",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print only; log nothing."
    )
    return parser


def _label(tags: dict[str, str], run_id: str) -> str:
    label = tags.get("exp_id") or run_id[:8]
    return f"{label}-{tags['arm']}" if tags.get("arm") else label


def select_runs(client, experiment_id: str, run_ids, series) -> list:
    """The runs to diagnose (explicit ids, or non-baseline runs of the series)."""
    if run_ids:
        return [client.get_run(run_id) for run_id in run_ids]
    runs = []
    for tag in series:
        runs.extend(
            client.search_runs(
                [experiment_id],
                filter_string=f"tags.series = '{tag}' and tags.is_baseline = 'false'",
                order_by=["attributes.start_time ASC"],
            )
        )
    return runs


def diagnose_run(cfg, run, history, splits: Sequence[str], dry_run: bool) -> int:
    """Diagnose one run; return the number of splits diagnosed."""
    import mlflow
    import pandas as pd

    from src.evaluation.diagnose import diagnose_split
    from src.evaluation.reporting import log_evaluation_results

    run_id = run.info.run_id
    label = _label(run.data.tags, run_id)
    resolution = run.data.params.get("temporal.resolution", cfg.temporal.resolution)
    if resolution != cfg.temporal.resolution:
        logger.warning(
            "%s (%s) is %s but --config is %s — skipped",
            label,
            run_id,
            resolution,
            cfg.temporal.resolution,
        )
        return 0
    done = 0
    for split in splits:
        workdir = Path(tempfile.mkdtemp(prefix="diagnose_"))
        try:
            try:
                path = mlflow.artifacts.download_artifacts(
                    run_id=run_id,
                    artifact_path=f"predictions_{split}.parquet",
                    dst_path=str(workdir),
                )
            except Exception as exc:  # noqa: BLE001 - a backfill skips what it cannot read
                logger.warning("%s: no predictions_%s.parquet (%s)", label, split, exc)
                continue
            result = diagnose_split(
                cfg, pd.read_parquet(path), history, split, output_dir=workdir / "out"
            )
            if result is None:
                continue
            summary = ", ".join(
                f"{key} {result.result.metrics[key]:.3f}"
                for key in SUMMARY_KEYS
                if key in result.result.metrics
            )
            print(f"{label} [{split}] {summary}")
            if not dry_run:
                log_evaluation_results(
                    cfg, result.metrics, result.artifact_paths, run_id=run_id
                )
            done += 1
        finally:
            shutil.rmtree(workdir, ignore_errors=True)
    return done


def main(argv: Sequence[str] | None = None) -> int:
    """Diagnose the selected runs.

    Args:
        argv: Arguments (default: ``sys.argv[1:]``).

    Returns:
        Process exit code (0 = success).
    """
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    previous = os.environ.get(CONFIG_ENV_VAR)
    try:
        import mlflow

        from src.common.selection import open_superset
        from src.modeling.baselines import target_lookup

        os.environ[CONFIG_ENV_VAR] = str(args.config)
        cfg = load_config()
        mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
        client = mlflow.MlflowClient()
        experiment = client.get_experiment_by_name(cfg.mlflow.experiment_name)
        if experiment is None:
            raise ValueError(
                f"MLflow experiment {cfg.mlflow.experiment_name!r} not found"
            )
        runs = select_runs(client, experiment.experiment_id, args.runs, args.series)
        frame, _ = open_superset(cfg)
        history = target_lookup(frame, cfg.data.target_col)
        total = sum(
            diagnose_run(cfg, run, history, args.splits, args.dry_run) for run in runs
        )
        logger.info(
            "%d run(s), %d split diagnostic(s) %s",
            len(runs),
            total,
            "computed (dry run)" if args.dry_run else "logged",
        )
    except Exception:
        logger.exception("diagnosis failed")
        return 1
    finally:
        if previous is None:
            os.environ.pop(CONFIG_ENV_VAR, None)
        else:
            os.environ[CONFIG_ENV_VAR] = previous
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
