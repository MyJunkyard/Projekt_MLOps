"""Tests for the DAG tasks' retry rules (``orchestration/dags/_exit_codes.py``)."""

import importlib.util
from pathlib import Path

import pytest

from src import cli

_MODULE_PATH = (
    Path(__file__).resolve().parents[3] / "orchestration" / "dags" / "_exit_codes.py"
)


def _load_exit_codes():
    spec = importlib.util.spec_from_file_location("_exit_codes", _MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


exit_codes = _load_exit_codes()


class TestRetryDecision:
    """``retry_decision`` maps the CLI exit codes to task outcomes."""

    def test_zero_is_success(self):
        """Positive: exit 0 succeeds."""
        assert exit_codes.retry_decision(0) == "success"

    @pytest.mark.parametrize("code", [2, 5])
    def test_drift_and_config_errors_fail_without_retry(self, code):
        """Positive: drift (and argparse errors) and config errors are final."""
        assert exit_codes.retry_decision(code) == "fail"

    @pytest.mark.parametrize("code", [1, 3, 4, 137])
    def test_other_codes_are_retried(self, code):
        """Positive: crashes, incomplete inputs, failed fetches, kills retry."""
        assert exit_codes.retry_decision(code) == "retry"


class TestDescribeExit:
    """``describe_exit`` names the meaning of a known code."""

    def test_known_code(self):
        """Positive: a known code carries its meaning."""
        assert exit_codes.describe_exit(5) == "exit 5 (configuration error)"

    def test_unknown_code(self):
        """Edge: an unknown code is shown bare."""
        assert exit_codes.describe_exit(1) == "exit 1"


class TestMirrorsCli:
    """The Airflow image has no project code; the copies must match src.cli."""

    def test_codes_match_cli_constants(self):
        """Positive: every mirrored exit code equals the CLI's constant."""
        assert exit_codes.DRIFT_EXIT_CODE == cli.DRIFT_EXIT_CODE
        assert exit_codes.FORECAST_INPUTS_EXIT_CODE == cli.FORECAST_INPUTS_EXIT_CODE
        assert exit_codes.FETCH_FAILED_EXIT_CODE == cli.FETCH_FAILED_EXIT_CODE
        assert exit_codes.CONFIG_EXIT_CODE == cli.CONFIG_EXIT_CODE
