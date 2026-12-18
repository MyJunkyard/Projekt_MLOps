"""cli.py — Single entry point for all pipeline commands.

Usage: ``python -m src <command>`` with one of:

- ``ingest``    — download/validate/save raw data (src.ingestion.main)
- ``featurise`` — engineer features and save splits (src.features.main)
- ``train``     — train model + baselines, log to MLflow (src.workflows.train)
- ``evaluate``  — evaluate the champion model on the test split (or the
                  challenger via --challenger, or a specific run via
                  --run-id) (src.evaluation.main)
- ``report``    — compare MLflow runs as a markdown table (src.evaluation.report)
- ``promote``   — challenger → champion promotion gate (src.promotion.main)
- ``monitor``   — input-drift report for the champion (src.monitoring.main);
                  exits with code 2 on severe drift
- ``store fetch`` — fetch ENTSO-E actuals, Open-Meteo forecast vintages and
                  ENTSO-E day-ahead forecasts into the information store
                  (src.store.main); exits with code 4 when a request group
                  failed
- ``forecast``  — day-ahead forecast of one delivery day by the champion
                  (src.serving.forecast); exits with code 3 when its inputs
                  are incomplete

A global ``--config PATH`` (before the command) selects the config file
for every stage — e.g. an experiment config under ``configs/`` — without
touching ``params.yaml``. It is exported as ``$ENERGY_FORECAST_CONFIG``,
which ``config.load_config()`` and the provenance hashes resolve.

Every command exits with :data:`CONFIG_EXIT_CODE` on a configuration error (a
config that fails validation, an invalid bidding zone, or no usable ENTSO-E
API key), which a scheduler must not retry.

Pipeline order is expressed here (and in the Makefile), not in the
directory tree.
"""

import argparse
import os
import sys
from collections.abc import Callable

from pydantic import ValidationError

from src.common.errors import ConfigError, DataUnavailableError
from src.config.loader import CONFIG_ENV_VAR
from src.evaluation.main import main as evaluate_main
from src.evaluation.report import main as report_main
from src.features.main import main as featurise_main
from src.ingestion.entsoe_client import redact_api_key
from src.ingestion.main import main as ingest_main
from src.monitoring.main import main as monitor_main
from src.promotion.main import main as promote_main
from src.serving.forecast import main as forecast_main
from src.store.main import fetch_main as store_fetch_main
from src.workflows.train import main as train_main


def build_parser() -> argparse.ArgumentParser:
    """Build the argparse parser with one subcommand per pipeline stage."""
    parser = argparse.ArgumentParser(
        prog="src",
        description="Energy price forecasting pipeline (MLOps project).",
    )
    parser.add_argument(
        "--config",
        default=None,
        metavar="PATH",
        help="Config YAML for this run (default: $ENERGY_FORECAST_CONFIG, "
        "else params.yaml).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser(
        "ingest", help="Download (or synthesize), validate, and save raw data."
    )
    ingest_parser.add_argument(
        "--full-refresh",
        action="store_true",
        help="Download the whole window again instead of extending the caches.",
    )
    subparsers.add_parser(
        "featurise", help="Engineer calendar/lag/rolling/derivative features."
    )
    subparsers.add_parser(
        "train", help="Train the model plus baselines and log to MLflow."
    )

    evaluate_parser = subparsers.add_parser(
        "evaluate",
        help="Evaluate the champion model (or a given run) on the test split.",
    )
    evaluate_target = evaluate_parser.add_mutually_exclusive_group()
    evaluate_target.add_argument(
        "--run-id",
        default=None,
        help="Score this MLflow run on the test split instead of the champion.",
    )
    evaluate_target.add_argument(
        "--challenger",
        action="store_true",
        help="Score the challenger of the config's model type (the model the "
        "last train registered) instead of the champion.",
    )

    report_parser = subparsers.add_parser(
        "report", help="Compare MLflow runs as a markdown table."
    )
    report_parser.add_argument(
        "--run-id", default=None, help="Report a single run (wins over filters)."
    )
    report_parser.add_argument(
        "--series", default=None, help="Filter runs by the series run tag."
    )
    report_parser.add_argument(
        "--exp-id", default=None, help="Filter runs by the exp_id run tag."
    )
    report_parser.add_argument(
        "--dm",
        action="store_true",
        default=None,
        help="Compare runs to the DM reference run.",
    )
    report_parser.add_argument(
        "--reference",
        default=None,
        help="MLflow run ID of the DM reference (overrides dm_reference_run_id).",
    )
    report_parser.add_argument(
        "--split",
        default="test",
        choices=["test", "val"],
        help="Predictions split to compare (default: test).",
    )
    report_parser.add_argument(
        "--dm-mode",
        default=None,
        choices=["one_step", "trajectory"],
        help="DM comparison mode (overrides evaluation.dm_mode).",
    )
    report_parser.add_argument(
        "--diagnostics",
        action="store_true",
        help="Show the test-split diagnostics table.",
    )

    promote_parser = subparsers.add_parser(
        "promote",
        help="Promote the challenger to champion if it passes the gate.",
    )
    promote_parser.add_argument(
        "--model-type",
        default=None,
        help="Registered model to check (default: serving.default_model_type).",
    )
    promote_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the decision only: no promotion run, no alias move.",
    )

    monitor_parser = subparsers.add_parser(
        "monitor",
        help="Drift report of the champion's inputs (exit code 2 on severe drift).",
    )
    monitor_parser.add_argument(
        "--run-id",
        default=None,
        help="Monitor this training run instead of the champion.",
    )
    monitor_parser.add_argument(
        "--model-type",
        default=None,
        help="Registered model whose champion to monitor "
        "(default: serving.default_model_type).",
    )

    store_parser = subparsers.add_parser(
        "store", help="Information store of the day-ahead forecast inputs."
    )
    store_commands = store_parser.add_subparsers(dest="store_command", required=True)
    fetch_parser = store_commands.add_parser(
        "fetch",
        help="Fetch ENTSO-E actuals, Open-Meteo forecast vintages and ENTSO-E "
        "day-ahead forecasts (all unless some are named).",
    )
    fetch_parser.add_argument(
        "--actuals", action="store_true", help="Fetch the ENTSO-E actuals."
    )
    fetch_parser.add_argument(
        "--weather", action="store_true", help="Fetch the weather vintages."
    )
    fetch_parser.add_argument(
        "--forecasts",
        action="store_true",
        help="Fetch the ENTSO-E day-ahead load and wind/solar forecasts.",
    )
    fetch_parser.add_argument(
        "--days",
        type=int,
        default=None,
        help="Only the last N days (availability probe) instead of the "
        "feature lookback.",
    )

    forecast_parser = subparsers.add_parser(
        "forecast",
        help="Day-ahead forecast of one delivery day (exit code 3 on missing inputs).",
    )
    forecast_parser.add_argument(
        "--date",
        default=None,
        metavar="YYYY-MM-DD",
        help="Delivery day (default: tomorrow, market time).",
    )
    forecast_parser.add_argument(
        "--model-type",
        default=None,
        help="Registered model (default: serving.default_model_type).",
    )
    forecast_parser.add_argument(
        "--inputs",
        choices=["live", "archive"],
        default="live",
        help="live: the information store; archive: the training raw store "
        "(backfills).",
    )
    forecast_parser.add_argument(
        "--no-fetch",
        action="store_true",
        help="Live inputs without a store fetch first.",
    )

    return parser


#: Exit code of any command whose input data does not exist yet
#: (``DataUnavailableError``; e.g. ``forecast`` before its inputs are
#: published): retry later.
FORECAST_INPUTS_EXIT_CODE = 3


#: Exit code of ``monitor`` when a family's out-of-range share reaches the threshold.
DRIFT_EXIT_CODE = 2

#: Exit code of ``store fetch`` when a request group failed.
FETCH_FAILED_EXIT_CODE = 4

#: Exit code of any command on a configuration error (invalid config, no or a
#: misconfigured ENTSO-E API key): retrying cannot help.
CONFIG_EXIT_CODE = 5


COMMANDS: dict[str, Callable[[], object]] = {
    "featurise": featurise_main,
    "train": train_main,
    "evaluate": evaluate_main,
    "report": report_main,
    "promote": promote_main,
    "monitor": monitor_main,
}


#: Exceptions that mean the configuration is wrong (see :func:`is_config_error`).
_CONFIG_ERRORS = (ConfigError, ValidationError)


def _find_in_chain(
    exc: BaseException, kinds: tuple[type[BaseException], ...]
) -> BaseException | None:
    """The first exception of ``kinds`` in ``exc``'s cause/context chain."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        if isinstance(current, kinds):
            return current
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return None


def is_config_error(exc: BaseException) -> bool:
    """Whether ``exc``, or an exception it was raised from, is a config error.

    The whole ``__cause__`` / ``__context__`` chain is searched, so a config
    error wrapped by a library or a retry loop is still recognised.

    Args:
        exc: The exception a command raised.

    Returns:
        True for a :class:`~src.common.errors.ConfigError` (e.g. a missing or
        misconfigured ENTSO-E key, an invalid bidding zone) or a pydantic
        ``ValidationError`` anywhere in the chain.
    """
    return _find_in_chain(exc, _CONFIG_ERRORS) is not None


def main(argv: list[str] | None = None) -> None:
    """Parse the command line and dispatch to the selected stage's entry point.

    ``ingest``, ``evaluate``, ``report``, ``promote``, ``monitor``, ``store fetch`` and
    ``forecast`` take options, passed through as keywords (or ``argv``) so the other
    stages keep their zero-arg signatures. ``monitor`` exits with
    :data:`DRIFT_EXIT_CODE` when its result failed, ``store fetch`` with
    :data:`FETCH_FAILED_EXIT_CODE` when a request group failed, ``forecast``
    with :data:`FORECAST_INPUTS_EXIT_CODE` when its inputs are incomplete. Every
    command exits with :data:`CONFIG_EXIT_CODE` on a configuration error.

    Args:
        argv: Arguments to parse (default: ``sys.argv[1:]``).
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.config:
        if not os.path.isfile(args.config):
            parser.error(f"--config file not found: {args.config}")
        os.environ[CONFIG_ENV_VAR] = args.config
    try:
        _dispatch(args)
    except Exception as exc:
        if is_config_error(exc):
            message = redact_api_key(f"{type(exc).__name__}: {exc}")
            sys.stderr.write(f"configuration error: {message}\n")
            sys.exit(CONFIG_EXIT_CODE)
        unavailable = _find_in_chain(exc, (DataUnavailableError,))
        if unavailable is None:
            raise
        sys.stderr.write(f"{unavailable}\n")
        sys.exit(FORECAST_INPUTS_EXIT_CODE)


def _dispatch(args: argparse.Namespace) -> None:
    """Run the parsed command (see :func:`main` for the exit codes)."""
    if args.command == "ingest":
        ingest_main(full_refresh=args.full_refresh)
    elif args.command == "evaluate":
        evaluate_main(run_id=args.run_id, challenger=args.challenger)
    elif args.command == "promote":
        promote_main(model_type=args.model_type, dry_run=args.dry_run)
    elif args.command == "monitor":
        result = monitor_main(run_id=args.run_id, model_type=args.model_type)
        if result.failed:
            sys.exit(DRIFT_EXIT_CODE)
    elif args.command == "forecast":
        forecast_main(
            delivery_date=args.date,
            model_type=args.model_type,
            inputs=args.inputs,
            fetch=not args.no_fetch,
        )
    elif args.command == "store":
        every = not (args.actuals or args.weather or args.forecasts)
        summary = store_fetch_main(
            actuals=args.actuals or every,
            weather=args.weather or every,
            forecasts=args.forecasts or every,
            days=args.days,
        )
        if summary.failed:
            sys.exit(FETCH_FAILED_EXIT_CODE)
    elif args.command == "report":
        report_main(
            argv=[
                *(["--run-id", args.run_id] if args.run_id else []),
                *(["--series", args.series] if args.series else []),
                *(["--exp-id", args.exp_id] if args.exp_id else []),
                *(["--dm"] if args.dm else []),
                *(["--reference", args.reference] if args.reference else []),
                *(["--split", args.split] if args.split else []),
                *(["--dm-mode", args.dm_mode] if args.dm_mode else []),
                *(["--diagnostics"] if args.diagnostics else []),
            ]
        )
    else:
        COMMANDS[args.command]()


if __name__ == "__main__":
    main()
