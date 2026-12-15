"""The scripts under ``scripts/`` import cleanly against the current ``src``.

A refactor that moves or renames a function a script uses fails here, not on
the next manual run of the script.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
SCRIPTS = sorted(SCRIPTS_DIR.glob("*.py"))


def _import_script(path: Path):
    spec = importlib.util.spec_from_file_location(f"script_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestScriptsImport:
    """Every script imports without running and exposes ``main``."""

    def test_scripts_found(self):
        """Positive: the glob sees the scripts (guards against a moved folder)."""
        assert SCRIPTS

    @pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.name)
    def test_imports_and_exposes_main(self, path, monkeypatch):
        """Positive: the module imports and has a callable ``main``."""
        monkeypatch.setattr(sys, "path", list(sys.path))
        module = _import_script(path)
        assert callable(module.main)

    @pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.name)
    def test_import_does_not_run_main(self, path, monkeypatch):
        """Negative: importing never parses ``sys.argv`` (a ``__main__`` guard).

        An invalid option would make argparse exit if the script ran on import.
        """
        monkeypatch.setattr(sys, "path", list(sys.path))
        monkeypatch.setattr(sys, "argv", [str(path), "--no-such-option"])
        _import_script(path)
