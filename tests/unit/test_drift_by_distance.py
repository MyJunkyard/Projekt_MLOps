"""``scripts/drift_by_distance.py`` — command line and run labels."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "drift_by_distance.py"


@pytest.fixture
def script():
    spec = importlib.util.spec_from_file_location("drift_by_distance", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestParser:
    def test_series_and_pairs(self, script):
        """Positive: series, repeatable pairs and defaults."""
        args = script.build_parser().parse_args(
            ["--series", "A", "B", "--pair", "EXP-004", "EXP-005", "--pair", "X", "Y"]
        )
        assert args.series == ["A", "B"]
        assert args.pair == [["EXP-004", "EXP-005"], ["X", "Y"]]
        assert args.bucket_months == 3
        assert args.reference == "persistence"
        assert args.plot is None

    def test_runs_and_series_are_exclusive(self, script):
        """Negative: --runs and --series cannot be combined."""
        with pytest.raises(SystemExit):
            script.build_parser().parse_args(["--runs", "r1", "--series", "A"])

    def test_a_source_is_required(self, script):
        """Negative: neither --runs nor --series."""
        with pytest.raises(SystemExit):
            script.build_parser().parse_args([])


class TestLabel:
    def test_exp_id_and_arm(self, script):
        """Positive: exp_id plus arm."""
        assert script._label({"exp_id": "EXP-010", "arm": "w3"}, "abc") == "EXP-010-w3"

    def test_fallback_to_run_id(self, script):
        """Edge: untagged run -> first 8 characters of its id."""
        assert script._label({}, "0123456789") == "01234567"
