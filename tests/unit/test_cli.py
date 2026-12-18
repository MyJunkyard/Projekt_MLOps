"""Tests for the CLI entry point (``src/cli.py``)."""

from unittest.mock import patch

import pytest

from src import cli
from src.common.errors import DataUnavailableError, SyntheticDataRefusedError
from src.config.loader import CONFIG_ENV_VAR
from src.ingestion.entsoe_client import (
    ApiKeyConfigError,
    InvalidBiddingZoneError,
    MissingApiKeyError,
)
from src.serving.coverage import MissingInputsError


class TestGlobalConfigFlag:
    """``python -m src --config PATH <command>``."""

    def test_config_flag_sets_env_var(self, monkeypatch, tmp_path):
        """Positive: --config exports the path for every stage's load_config."""
        monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
        cfg_path = tmp_path / "exp.yaml"
        cfg_path.write_text("data: {}\n")
        with patch.dict(cli.COMMANDS, {"train": lambda: None}):
            cli.main(["--config", str(cfg_path), "train"])
        # The autouse ``_clean_env`` fixture restores the environment.
        assert cli.os.environ[CONFIG_ENV_VAR] == str(cfg_path)

    def test_missing_config_file_errors(self, monkeypatch, tmp_path):
        """Negative: a nonexistent --config path exits before any stage runs."""
        monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
        called = []
        with patch.dict(cli.COMMANDS, {"train": lambda: called.append(1)}):
            with pytest.raises(SystemExit):
                cli.main(["--config", str(tmp_path / "nope.yaml"), "train"])
        assert not called
        assert CONFIG_ENV_VAR not in cli.os.environ

    def test_without_flag_env_untouched(self, monkeypatch):
        """Positive: no --config leaves the env var as it was."""
        monkeypatch.setenv(CONFIG_ENV_VAR, "preset.yaml")
        with patch.dict(cli.COMMANDS, {"featurise": lambda: None}):
            cli.main(["featurise"])
        assert cli.os.environ[CONFIG_ENV_VAR] == "preset.yaml"


class TestIngestCommand:
    """``python -m src ingest [--full-refresh]``."""

    @pytest.mark.parametrize(
        ("argv", "expected"),
        [(["ingest"], False), (["ingest", "--full-refresh"], True)],
    )
    def test_full_refresh_flag(self, argv, expected):
        """Positive: the flag reaches ingest; without it the caches are extended."""
        with patch.object(cli, "ingest_main") as ingest:
            cli.main(argv)
        ingest.assert_called_once_with(full_refresh=expected)


class TestReportDmMode:
    """``python -m src report --dm --dm-mode trajectory`` reaches the report."""

    def test_dm_mode_passed_through(self):
        with patch.object(cli, "report_main") as report:
            cli.main(["report", "--dm", "--dm-mode", "trajectory"])
        argv = report.call_args.kwargs["argv"]
        assert argv[argv.index("--dm-mode") + 1] == "trajectory"

    def test_unknown_dm_mode_rejected(self):
        with pytest.raises(SystemExit):
            cli.main(["report", "--dm", "--dm-mode", "h24"])


class TestPromoteCommand:
    """``python -m src promote [--model-type T] [--dry-run]``."""

    def test_defaults(self):
        """Positive: bare promote checks the default type for real."""
        with patch.object(cli, "promote_main") as promote:
            cli.main(["promote"])
        promote.assert_called_once_with(model_type=None, dry_run=False)

    def test_flags_passed_through(self):
        """Positive: --model-type and --dry-run reach the command."""
        with patch.object(cli, "promote_main") as promote:
            cli.main(["promote", "--model-type", "lightgbm", "--dry-run"])
        promote.assert_called_once_with(model_type="lightgbm", dry_run=True)

    def test_unknown_flag_rejected(self):
        """Negative: a typo exits before anything runs."""
        with patch.object(cli, "promote_main") as promote:
            with pytest.raises(SystemExit):
                cli.main(["promote", "--dryrun"])
        promote.assert_not_called()


class TestMonitorCommand:
    """``python -m src monitor [--run-id R] [--model-type T]``."""

    def test_flags_passed_through_and_ok_exits_normally(self):
        """Positive: options reach the command; no drift → no exit."""
        with patch.object(cli, "monitor_main") as monitor:
            monitor.return_value.failed = False
            cli.main(["monitor", "--run-id", "r1", "--model-type", "lightgbm"])
        monitor.assert_called_once_with(run_id="r1", model_type="lightgbm")

    def test_drift_failure_exits_with_code_2(self):
        """Negative: a failed drift check exits with DRIFT_EXIT_CODE."""
        with patch.object(cli, "monitor_main") as monitor:
            monitor.return_value.failed = True
            with pytest.raises(SystemExit) as exit_info:
                cli.main(["monitor"])
        assert exit_info.value.code == cli.DRIFT_EXIT_CODE == 2
        monitor.assert_called_once_with(run_id=None, model_type=None)


class TestStoreFetchCommand:
    """``python -m src store fetch`` with its part flags and ``--days``."""

    def test_everything_by_default(self):
        """Positive: no flag fetches all three; success exits normally."""
        with patch.object(cli, "store_fetch_main") as fetch:
            fetch.return_value.failed = False
            cli.main(["store", "fetch"])
        fetch.assert_called_once_with(
            actuals=True, weather=True, forecasts=True, days=None
        )

    def test_forecasts_only(self):
        """Positive: --forecasts collects the ENTSO-E forecasts alone."""
        with patch.object(cli, "store_fetch_main") as fetch:
            fetch.return_value.failed = False
            cli.main(["store", "fetch", "--forecasts"])
        fetch.assert_called_once_with(
            actuals=False, weather=False, forecasts=True, days=None
        )

    def test_one_side_and_days(self):
        """Positive: --actuals --days 2 is the availability probe."""
        with patch.object(cli, "store_fetch_main") as fetch:
            fetch.return_value.failed = False
            cli.main(["store", "fetch", "--actuals", "--days", "2"])
        fetch.assert_called_once_with(
            actuals=True, weather=False, forecasts=False, days=2
        )

    def test_failed_group_exits_with_code_4(self):
        """Negative: a failed request group fails the command."""
        with patch.object(cli, "store_fetch_main") as fetch:
            fetch.return_value.failed = True
            with pytest.raises(SystemExit) as exit_info:
                cli.main(["store", "fetch"])
        assert exit_info.value.code == cli.FETCH_FAILED_EXIT_CODE == 4

    def test_store_needs_a_subcommand(self):
        """Negative: bare ``store`` is a usage error."""
        with patch.object(cli, "store_fetch_main") as fetch:
            with pytest.raises(SystemExit):
                cli.main(["store"])
        fetch.assert_not_called()


class TestForecastCommand:
    """``python -m src forecast`` with its options."""

    def test_defaults(self):
        """Positive: tomorrow, default type, live inputs with a fetch."""
        with patch.object(cli, "forecast_main") as forecast:
            cli.main(["forecast"])
        forecast.assert_called_once_with(
            delivery_date=None, model_type=None, inputs="live", fetch=True
        )

    def test_backfill_flags(self):
        """Positive: an archive backfill of one day."""
        with patch.object(cli, "forecast_main") as forecast:
            argv = ["forecast", "--date", "2026-11-15", "--inputs", "archive"]
            cli.main([*argv, "--no-fetch"])
        forecast.assert_called_once_with(
            delivery_date="2026-11-15", model_type=None, inputs="archive", fetch=False
        )

    def test_missing_inputs_exit_with_code_3(self):
        """Negative: incomplete inputs -> retryable exit code."""
        error = MissingInputsError({"load_mw": "7 h behind"})
        with patch.object(cli, "forecast_main", side_effect=error):
            with pytest.raises(SystemExit) as exit_info:
                cli.main(["forecast"])
        assert exit_info.value.code == cli.FORECAST_INPUTS_EXIT_CODE == 3

    def test_unknown_inputs_rejected(self):
        """Negative: only live and archive inputs exist."""
        with patch.object(cli, "forecast_main") as forecast:
            with pytest.raises(SystemExit):
                cli.main(["forecast", "--inputs", "guess"])
        forecast.assert_not_called()


class TestEvaluateChallenger:
    """``python -m src evaluate --challenger``."""

    def test_challenger_flag_reaches_evaluate(self):
        """Positive: --challenger scores the challenger alias."""
        with patch.object(cli, "evaluate_main") as evaluate:
            cli.main(["evaluate", "--challenger"])
        evaluate.assert_called_once_with(run_id=None, challenger=True)

    def test_challenger_and_run_id_are_exclusive(self):
        """Negative: one target only; nothing runs."""
        with patch.object(cli, "evaluate_main") as evaluate:
            with pytest.raises(SystemExit) as exit_info:
                cli.main(["evaluate", "--challenger", "--run-id", "r1"])
        assert exit_info.value.code == 2
        evaluate.assert_not_called()


def _validation_error() -> Exception:
    """A real pydantic ValidationError from the config schema."""
    from pydantic import ValidationError

    from src.config.models import SplitConfig

    try:
        SplitConfig.model_validate({"mode": "sometimes"})
    except ValidationError as exc:
        return exc
    raise AssertionError("SplitConfig accepted an invalid mode")


class TestConfigExitCode:
    """Configuration errors exit with CONFIG_EXIT_CODE (never retried)."""

    def test_missing_api_key_exits_with_code_5(self, capsys):
        """Negative: no ENTSO-E key -> configuration exit code."""
        error = MissingApiKeyError("no key")
        with patch.object(cli, "forecast_main", side_effect=error):
            with pytest.raises(SystemExit) as exit_info:
                cli.main(["forecast"])
        assert exit_info.value.code == cli.CONFIG_EXIT_CODE == 5
        assert "MissingApiKeyError" in capsys.readouterr().err

    def test_wrapped_missing_key_is_found_in_the_chain(self):
        """Negative: ingest's RuntimeError raised from the key error -> code 5."""

        def ingest(full_refresh):
            try:
                raise MissingApiKeyError("no key")
            except MissingApiKeyError as exc:
                raise RuntimeError("ENTSO-E download unavailable") from exc

        with patch.object(cli, "ingest_main", side_effect=ingest):
            with pytest.raises(SystemExit) as exit_info:
                cli.main(["ingest"])
        assert exit_info.value.code == cli.CONFIG_EXIT_CODE

    @pytest.mark.parametrize(
        "error",
        [
            ApiKeyConfigError("Unable to read ENTSOE secret file: /x"),
            InvalidBiddingZoneError("PSE"),
        ],
    )
    def test_key_setup_and_zone_errors_exit_with_code_5(self, error):
        """Negative: a broken key source or an invalid zone -> code 5."""
        with patch.object(cli, "forecast_main", side_effect=error):
            with pytest.raises(SystemExit) as exit_info:
                cli.main(["forecast"])
        assert exit_info.value.code == cli.CONFIG_EXIT_CODE

    def test_invalid_config_exits_with_code_5(self):
        """Negative: a config that fails validation -> code 5."""
        with patch.dict(cli.COMMANDS, {"train": _raise(_validation_error())}):
            with pytest.raises(SystemExit) as exit_info:
                cli.main(["train"])
        assert exit_info.value.code == cli.CONFIG_EXIT_CODE

    def test_other_errors_propagate(self):
        """Positive: anything else keeps its traceback (exit 1, retryable)."""
        with patch.dict(cli.COMMANDS, {"train": _raise(RuntimeError("599"))}):
            with pytest.raises(RuntimeError, match="599"):
                cli.main(["train"])

    def test_is_config_error_survives_a_cycle(self):
        """Positive: a self-referencing chain terminates."""
        exc = RuntimeError("loop")
        exc.__context__ = exc
        assert not cli.is_config_error(exc)

    def test_refused_synthetic_data_exits_with_code_5(self):
        """Negative: synthetic data not allowed by the config -> code 5."""
        error = SyntheticDataRefusedError("Price cache is SYNTHETIC")
        with patch.object(cli, "ingest_main", side_effect=error):
            with pytest.raises(SystemExit) as exit_info:
                cli.main(["ingest"])
        assert exit_info.value.code == cli.CONFIG_EXIT_CODE


class TestDataUnavailableExitCode:
    """Data that does not exist yet exits with code 3 (retry later)."""

    def test_any_command_maps_data_unavailable_to_code_3(self, capsys):
        """Negative: not only forecast — any stage's missing data -> code 3."""
        error = DataUnavailableError("prices of D-1 not published yet")
        with patch.dict(cli.COMMANDS, {"train": _raise(error)}):
            with pytest.raises(SystemExit) as exit_info:
                cli.main(["train"])
        assert exit_info.value.code == cli.FORECAST_INPUTS_EXIT_CODE
        assert "not published yet" in capsys.readouterr().err

    def test_wrapped_data_unavailable_is_found_in_the_chain(self):
        """Negative: a wrapped DataUnavailableError still maps to code 3."""

        def forecast(**_):
            try:
                raise MissingInputsError({"load_mw": "7 h behind"})
            except MissingInputsError as exc:
                raise RuntimeError("forecast failed") from exc

        with patch.object(cli, "forecast_main", side_effect=forecast):
            with pytest.raises(SystemExit) as exit_info:
                cli.main(["forecast"])
        assert exit_info.value.code == cli.FORECAST_INPUTS_EXIT_CODE

    def test_config_error_wins_over_data_unavailable(self):
        """Edge: a config error in the chain is never retried."""

        def ingest(full_refresh):
            try:
                raise MissingApiKeyError("no key")
            except MissingApiKeyError as exc:
                raise DataUnavailableError("no prices") from exc

        with patch.object(cli, "ingest_main", side_effect=ingest):
            with pytest.raises(SystemExit) as exit_info:
                cli.main(["ingest"])
        assert exit_info.value.code == cli.CONFIG_EXIT_CODE


def _raise(exc: Exception):
    """A zero-argument command that raises ``exc``."""

    def command():
        raise exc

    return command
