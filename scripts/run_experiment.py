r"""scripts/run_experiment.py — run experiment configs end to end.

Usage (from the repository root, venv active)::

    python scripts/run_experiment.py configs/series_a/exp_001_calendar.yaml
    python scripts/run_experiment.py configs/series_a/*.yaml --evaluate
    python scripts/run_experiment.py configs/series_c/exp_012_daily_shared.yaml \\
        --featurise --evaluate
    python scripts/run_experiment.py configs/series_d/*.yaml --dry-run

For each config, in order: refuse ``*.BLOCKED.yaml`` (experiments waiting on
an unimplemented workstream), point the pipeline at the config through
``$ENERGY_FORECAST_CONFIG`` (``params.yaml`` is never touched), validate it,
optionally re-materialise the feature superset (``--featurise``; needed once
per resolution / feature-block change), train (``workflows.train`` returns the
primary run id) and optionally score that run on the test split
(``--evaluate``). Results are traceable in MLflow through the configs'
``mlflow.run_tags`` (``exp_id``, ``series``, ``arm``): ``make report
EXP_ID=EXP-010``.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config.loader import CONFIG_ENV_VAR, load_config  # noqa: E402

MODULE_LOGGER_NAME = "scripts.run_experiment"
logger = logging.getLogger(MODULE_LOGGER_NAME)

BLOCKED_MARKER = ".BLOCKED."


def _stage_mains() -> tuple[Callable[[], None], Callable[[], str], Callable[..., None]]:
    """Import the stage entry points lazily (heavy imports, test patching)."""
    from src.evaluation.main import main as evaluate_main
    from src.features.main import main as featurise_main
    from src.workflows.train import main as train_main

    return featurise_main, train_main, evaluate_main


def build_parser() -> argparse.ArgumentParser:
    """Command-line interface."""
    parser = argparse.ArgumentParser(
        prog="run_experiment",
        description="Run experiment configs (validate, [featurise], train, "
        "[evaluate]) without modifying params.yaml.",
    )
    parser.add_argument("configs", nargs="+", type=Path, help="Config YAML files.")
    parser.add_argument(
        "--featurise",
        action="store_true",
        help="Re-materialise the feature superset before training.",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Score the trained run on the test split afterwards.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate the configs only; run no stage.",
    )
    return parser


def run_one(
    path: Path, *, featurise: bool, evaluate: bool, dry_run: bool
) -> str | None:
    """Run one experiment config.

    Args:
        path: Config file.
        featurise: Re-materialise the superset first.
        evaluate: Score the trained run on the test split.
        dry_run: Validate only.

    Returns:
        The primary MLflow run id (``None`` for a dry run).

    Raises:
        ValueError: For a ``*.BLOCKED.yaml`` config.
        FileNotFoundError: If the config does not exist.
        pydantic.ValidationError: If the config is invalid.
    """
    if BLOCKED_MARKER in path.name:
        raise ValueError(
            f"{path} is BLOCKED (see its header: it needs an unimplemented "
            "workstream) — refusing to run it"
        )
    if not path.is_file():
        raise FileNotFoundError(f"config not found: {path}")
    os.environ[CONFIG_ENV_VAR] = str(path)
    cfg = load_config()
    tags = cfg.mlflow.run_tags
    logger.info(
        "experiment %s (series %s%s): %s, strategy=%s, resolution=%s",
        tags.get("exp_id", "?"),
        tags.get("series", "?"),
        f", arm {tags['arm']}" if "arm" in tags else "",
        cfg.model.model_type,
        cfg.temporal.strategy,
        cfg.temporal.resolution,
    )
    if dry_run:
        return None

    featurise_main, train_main, evaluate_main = _stage_mains()
    if featurise:
        featurise_main()
    run_id = train_main()
    logger.info("trained run %s", run_id)
    if evaluate:
        evaluate_main(run_id=run_id)
    return run_id


def main(argv: Sequence[str] | None = None) -> int:
    """Run every config given on the command line; stop at the first error.

    Args:
        argv: Arguments (default: ``sys.argv[1:]``).

    Returns:
        Process exit code (0 = all configs ran).
    """
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    previous = os.environ.get(CONFIG_ENV_VAR)
    try:
        for path in args.configs:
            run_one(
                path,
                featurise=args.featurise,
                evaluate=args.evaluate,
                dry_run=args.dry_run,
            )
    except Exception:
        logger.exception("experiment run aborted")
        return 1
    finally:
        if previous is None:
            os.environ.pop(CONFIG_ENV_VAR, None)
        else:
            os.environ[CONFIG_ENV_VAR] = previous
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
