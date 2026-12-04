"""Tests for the CLI entry point (``src/cli.py``)."""

from unittest.mock import patch

import pytest

from src import cli
from src.config.loader import CONFIG_ENV_VAR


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
