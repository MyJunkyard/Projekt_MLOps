"""The experiment configs under ``configs/series_*`` (the run book).

Every runnable config must validate; configs of one resolution and superset
directory must share one feature superset (only ``features.select`` / model /
strategy differ), ``run_tags`` must link each run to its EXPERIMENTS.md entry,
and file names must match the ``exp_id`` tag.
"""

import re
from pathlib import Path

import pytest

from src.common.superset import compute_materialisation_hash
from src.config import load_config
from src.config.models import SEQUENCE_MODEL_TYPES

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"
ALL = sorted(CONFIG_DIR.glob("series_*/*.yaml"))
RUNNABLE = [p for p in ALL if ".BLOCKED." not in p.name]
BLOCKED = [p for p in ALL if ".BLOCKED." in p.name]

pytestmark = [
    pytest.mark.local_data,
    pytest.mark.skipif(
        not ALL, reason="configs/ is git-ignored; local-only run-book check"
    ),
]


def _id(path: Path) -> str:
    return f"{path.parent.name}/{path.name}"


@pytest.mark.parametrize("path", RUNNABLE, ids=_id)
class TestExperimentConfigsValidate:
    def test_validates(self, path):
        """Positive: the config loads against the schema."""
        assert load_config(str(path))

    def test_run_tags_link_to_notebook(self, path):
        """Positive: exp_id/series tags match the file and folder names."""
        tags = load_config(str(path)).mlflow.run_tags
        number = re.match(r"exp_(\d{3})_", path.name).group(1)
        assert tags["exp_id"] == f"EXP-{number}"
        assert tags["series"] == path.parent.name.removeprefix("series_").upper()

    def test_never_serves_sequence_models(self, path):
        """Negative: served model types exclude lstm/tft."""
        cfg = load_config(str(path))
        assert not set(cfg.mlflow.supported_model_types) & SEQUENCE_MODEL_TYPES


def test_one_superset_per_resolution():
    """Positive: configs sharing a superset share its materialisation hash.

    So one featurise serves every experiment at that resolution and superset
    directory. A series that changes the feature content itself (Series G:
    ENTSO-E publication lags) points at its own ``data.superset_dir``.
    """
    hashes: dict[tuple[str, str], set[str]] = {}
    for path in RUNNABLE:
        cfg = load_config(str(path))
        key = (cfg.temporal.resolution, cfg.data.superset_dir)
        hashes.setdefault(key, set()).add(compute_materialisation_hash(cfg))
    assert hashes and all(len(h) == 1 for h in hashes.values()), hashes


def test_blocked_configs_name_their_workstream():
    """Positive: every blocked placeholder says what it waits for."""
    for path in BLOCKED:
        text = path.read_text(encoding="utf-8")
        assert "BLOCKED: needs WS" in text, path


def test_arms_are_unique_per_experiment():
    """Negative: two files of one experiment must differ by arm."""
    seen: set[tuple[str, str | None]] = set()
    for path in RUNNABLE:
        tags = load_config(str(path)).mlflow.run_tags
        key = (tags["exp_id"], tags.get("arm"))
        assert key not in seen, f"duplicate {key} in {path}"
        seen.add(key)
