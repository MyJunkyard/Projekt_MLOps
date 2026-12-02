"""``scripts/run_experiment.py`` — the experiment runner."""

import importlib.util
from pathlib import Path
from unittest import mock

import pytest
import yaml

from src.config.loader import CONFIG_ENV_VAR

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "run_experiment.py"


@pytest.fixture
def runner():
    spec = importlib.util.spec_from_file_location("run_experiment", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def config_file(tmp_path):
    path = tmp_path / "exp_001_x.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "data": {
                    "target_col": "price_eur_mwh",
                    "train_end": "2023-12-31",
                    "val_end": "2024-01-01",
                },
                "model": {"type": "sklearn.dummy.DummyRegressor"},
                "mlflow": {"run_tags": {"exp_id": "EXP-001", "series": "A"}},
            }
        )
    )
    return path


def _mains():
    calls: list[str] = []
    featurise = mock.Mock(side_effect=lambda: calls.append("featurise"))
    train = mock.Mock(side_effect=lambda: calls.append("train") or "run-9")
    evaluate = mock.Mock(side_effect=lambda run_id: calls.append(f"evaluate:{run_id}"))
    return calls, (featurise, train, evaluate)


class TestRunExperiment:
    def test_stages_in_order_with_run_id(self, runner, config_file, monkeypatch):
        """Positive: featurise -> train -> evaluate(run_id of train)."""
        monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
        calls, mains = _mains()
        with mock.patch.object(runner, "_stage_mains", return_value=mains):
            code = runner.main([str(config_file), "--featurise", "--evaluate"])
        assert code == 0
        assert calls == ["featurise", "train", "evaluate:run-9"]

    def test_env_var_points_at_config_and_is_restored(
        self, runner, config_file, monkeypatch
    ):
        """Positive: stages see the config; params.yaml is never written."""
        monkeypatch.setenv(CONFIG_ENV_VAR, "before.yaml")
        seen = []
        train = mock.Mock(
            side_effect=lambda: seen.append(runner.os.environ[CONFIG_ENV_VAR])
        )
        with mock.patch.object(
            runner, "_stage_mains", return_value=(mock.Mock(), train, mock.Mock())
        ):
            runner.main([str(config_file)])
        assert seen == [str(config_file)]
        assert runner.os.environ[CONFIG_ENV_VAR] == "before.yaml"

    def test_blocked_config_refused(self, runner, tmp_path):
        """Negative: *.BLOCKED.yaml never runs."""
        blocked = tmp_path / "exp_006_x.BLOCKED.yaml"
        blocked.write_text("# BLOCKED\n")
        calls, mains = _mains()
        with mock.patch.object(runner, "_stage_mains", return_value=mains):
            assert runner.main([str(blocked)]) == 1
        assert calls == []

    def test_dry_run_runs_no_stage(self, runner, config_file):
        """Positive: --dry-run only validates."""
        calls, mains = _mains()
        with mock.patch.object(runner, "_stage_mains", return_value=mains):
            assert runner.main([str(config_file), "--dry-run"]) == 0
        assert calls == []

    def test_invalid_config_fails(self, runner, tmp_path):
        """Negative: a schema violation aborts with exit code 1."""
        bad = tmp_path / "exp_001_bad.yaml"
        bad.write_text("data: {}\nmodel: {type: x.Y}\n")
        assert runner.main([str(bad), "--dry-run"]) == 1
