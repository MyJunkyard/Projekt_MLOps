"""Retry rules for the pipeline's CLI exit codes.

Plain Python without Airflow imports, so the main test suite checks it. The
codes mirror the constants in ``src/cli.py``; the Airflow image has no project
code to import them from.
"""

from typing import Literal

#: ``monitor`` found severe drift (``src.cli.DRIFT_EXIT_CODE``); argparse also
#: exits 2 on invalid arguments.
DRIFT_EXIT_CODE = 2

#: ``forecast``: the inputs of the delivery day are incomplete.
FORECAST_INPUTS_EXIT_CODE = 3

#: ``store fetch``: a request group failed.
FETCH_FAILED_EXIT_CODE = 4

#: Any command: invalid config or no ENTSO-E API key.
CONFIG_EXIT_CODE = 5

#: Exit codes whose outcome a retry cannot change.
NO_RETRY_EXIT_CODES = frozenset({DRIFT_EXIT_CODE, CONFIG_EXIT_CODE})

#: What each non-zero exit code means, for the task log.
EXIT_CODE_MEANINGS = {
    DRIFT_EXIT_CODE: "severe drift (monitor) or invalid arguments",
    FORECAST_INPUTS_EXIT_CODE: "forecast inputs incomplete",
    FETCH_FAILED_EXIT_CODE: "a store fetch request group failed",
    CONFIG_EXIT_CODE: "configuration error",
}

Decision = Literal["success", "fail", "retry"]


def retry_decision(exit_code: int) -> Decision:
    """Map a CLI exit code to the task outcome.

    Args:
        exit_code: Exit status of ``python -m src ...``.

    Returns:
        ``"success"`` for 0, ``"fail"`` (no retry) for a code in
        :data:`NO_RETRY_EXIT_CODES`, ``"retry"`` for any other code.
    """
    if exit_code == 0:
        return "success"
    if exit_code in NO_RETRY_EXIT_CODES:
        return "fail"
    return "retry"


def describe_exit(exit_code: int) -> str:
    """Return ``"exit <code> (<meaning>)"``; an unknown code without meaning."""
    meaning = EXIT_CODE_MEANINGS.get(exit_code)
    return f"exit {exit_code} ({meaning})" if meaning else f"exit {exit_code}"
