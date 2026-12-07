"""``scripts/diagnose_runs.py`` — command line and run labels."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "diagnose_runs.py"


@pytest.fixture
def script():
    spec = importlib.util.spec_from_file_location("diagnose_runs", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestParser:
    def test_defaults(self, script):
        """Positive: both splits, logging on, ref.yaml config."""
        args = script.build_parser().parse_args(["--series", "A", "F"])
        assert args.series == ["A", "F"]
        assert args.splits == ["val", "test"]
        assert not args.dry_run
        assert args.config == Path("configs/ref.yaml")

    def test_runs_and_series_are_exclusive(self, script):
        """Negative: --runs and --series cannot be combined."""
        with pytest.raises(SystemExit):
            script.build_parser().parse_args(["--runs", "r1", "--series", "A"])

    def test_bad_split(self, script):
        """Negative: only val and test exist."""
        with pytest.raises(SystemExit):
            script.build_parser().parse_args(["--runs", "r1", "--splits", "train"])


class TestLabel:
    def test_exp_id_arm(self, script):
        """Positive: exp_id plus arm."""
        assert script._label({"exp_id": "EXP-022", "arm": "b"}, "x") == "EXP-022-b"
