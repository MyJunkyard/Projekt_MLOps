"""Tests for the Airflow DAGs (``orchestration/dags/``).

They need Airflow and its docker provider, so they run inside the Airflow
image (``pytest --noconftest tests/orchestration -m airflow``); the main suite
skips them.
"""

import os
import sys
from datetime import timedelta
from pathlib import Path
from unittest.mock import MagicMock, PropertyMock, patch

import pytest

pytest.importorskip("airflow.providers.docker")

pytestmark = pytest.mark.airflow

DAGS_DIR = Path(__file__).resolve().parents[2] / "orchestration" / "dags"
HOST_DIR = "C:/host/project"

os.environ["HOST_PROJECT_DIR"] = HOST_DIR
sys.path.insert(0, str(DAGS_DIR))

import _cli  # noqa: E402
from airflow.dag_processing.dagbag import DagBag  # noqa: E402
from airflow.providers.docker.exceptions import (  # noqa: E402
    DockerContainerFailedException,
)
from airflow.providers.docker.operators.docker import DockerOperator  # noqa: E402
from airflow.sdk.exceptions import (  # noqa: E402
    AirflowException,
    AirflowFailException,
)

DAG_IDS = {
    "energy_forecast_retrain",
    "energy_forecast_daily",
    "energy_forecast_store_forecasts",
    "energy_forecast_store_probe",
}


@pytest.fixture(scope="module")
def dagbag():
    return DagBag(dag_folder=str(DAGS_DIR))


def _command(task) -> list[str]:
    """The CLI part of a task's command (after ``python -m src``)."""
    assert task.command[:3] == ["python", "-m", "src"]
    return task.command[3:]


def _cli_tasks(dag):
    return [t for t in dag.tasks if isinstance(t, _cli.CliOperator)]


class TestDagBag:
    """Every DAG file imports and defines the expected DAGs."""

    def test_no_import_errors(self, dagbag):
        """Positive: no DAG file fails to import."""
        assert dagbag.import_errors == {}

    def test_dag_ids(self, dagbag):
        """Positive: exactly the four pipeline DAGs; helpers define none."""
        assert set(dagbag.dag_ids) == DAG_IDS

    @pytest.mark.parametrize("dag_id", sorted(DAG_IDS))
    def test_common_settings(self, dagbag, dag_id):
        """Positive: paused at creation, no catchup, one run at a time, Warsaw time."""
        dag = dagbag.dags[dag_id]
        assert dag.is_paused_upon_creation is True
        assert dag.catchup is False
        assert dag.max_active_runs == 1
        assert dag.timezone.name == "Europe/Warsaw"

    @pytest.mark.parametrize(
        ("dag_id", "schedule"),
        [
            ("energy_forecast_retrain", "0 3 * * 1"),
            ("energy_forecast_daily", "45 10 * * *"),
            ("energy_forecast_store_forecasts", "0 19 * * *"),
            ("energy_forecast_store_probe", "*/15 9-12 * * *"),
        ],
    )
    def test_schedules(self, dagbag, dag_id, schedule):
        """Positive: each DAG's cron schedule, in Warsaw time."""
        timetable = dagbag.dags[dag_id].timetable
        assert timetable.expression == schedule
        assert str(timetable.timezone) == "Europe/Warsaw"


class TestCliTasks:
    """Every pipeline task runs the CLI in an app container."""

    def test_container_settings(self, dagbag):
        """Positive: app image, compose network, cleanup, host mounts."""
        for dag_id in DAG_IDS:
            for task in _cli_tasks(dagbag.dags[dag_id]):
                assert task.image == "energy-app"
                assert task.network_mode == "energy-forecast"
                assert task.auto_remove == "never"
                assert task.execution_timeout is not None
                sources = {m["Source"] for m in task.mounts}
                assert f"{HOST_DIR}/data" in sources
                assert f"{HOST_DIR}/secrets/entsoe_api_token.txt" in sources
                assert task.command[3] == "--config"

    def test_missing_host_dir_fails(self, monkeypatch):
        """Negative: without HOST_PROJECT_DIR the DAGs cannot build mounts."""
        monkeypatch.delenv("HOST_PROJECT_DIR")
        with pytest.raises(RuntimeError, match="make airflow-up"):
            _cli.host_project_dir()

    def test_store_writers_share_the_pool(self, dagbag):
        """Positive: every task that writes the store holds the store_writer slot."""
        for dag_id in DAG_IDS:
            for task in _cli_tasks(dagbag.dags[dag_id]):
                args = _command(task)
                writes_store = "store" in args or (
                    "forecast" in args and "--no-fetch" not in args
                )
                assert (task.pool == "store_writer") == writes_store, task.task_id


class TestRetrainDag:
    """Weekly retrain: ingest, featurise, then monitor next to three train chains."""

    @pytest.fixture
    def dag(self, dagbag):
        return dagbag.dags["energy_forecast_retrain"]

    @pytest.mark.parametrize("model_type", ["xgboost", "lstm", "tft"])
    def test_chain_per_model_type(self, dag, model_type):
        """Positive: featurise -> train -> evaluate -> promote, per type."""
        train = dag.get_task(f"train_{model_type}")
        evaluate = dag.get_task(f"evaluate_{model_type}")
        promote = dag.get_task(f"promote_{model_type}")
        assert train.upstream_task_ids == {"featurise"}
        assert evaluate.upstream_task_ids == {train.task_id}
        assert promote.upstream_task_ids == {evaluate.task_id}
        config = _cli.CONFIGS[model_type]
        assert _command(train) == ["--config", config, "train"]
        assert _command(evaluate) == ["--config", config, "evaluate", "--challenger"]
        assert _command(promote)[:5] == [
            "--config", config, "promote", "--model-type", model_type,
        ]
        assert {train.pool, evaluate.pool, promote.pool} == {"training"}

    def test_monitor_gates_nothing(self, dag):
        """Positive: monitor follows featurise and has no downstream task."""
        monitor = dag.get_task("monitor")
        assert monitor.upstream_task_ids == {"featurise"}
        assert monitor.downstream_task_ids == set()

    def test_ingest_then_featurise(self, dag):
        """Positive: featurise waits for ingest, which starts the DAG."""
        assert dag.get_task("ingest").upstream_task_ids == set()
        assert dag.get_task("featurise").upstream_task_ids == {"ingest"}

    def test_reload_after_all_promotions(self, dag):
        """Positive: reload_api follows the three promotions whatever their outcome."""
        reload_api = dag.get_task("reload_api")
        assert reload_api.upstream_task_ids == {
            "promote_xgboost", "promote_lstm", "promote_tft",
        }
        assert reload_api.trigger_rule == "all_done"

    def test_training_order(self, dag):
        """Positive: xgboost takes the training slot first, then lstm, tft."""
        types = ("xgboost", "lstm", "tft")
        weights = [dag.get_task(f"train_{mt}").priority_weight for mt in types]
        assert weights == sorted(weights, reverse=True)
        assert len(set(weights)) == 3

    @pytest.mark.parametrize(
        ("dry_run", "expected"), [(True, ["--dry-run"]), (False, [""])]
    )
    def test_dry_run_param(self, dag, dry_run, expected):
        """Positive: the dry_run param renders --dry-run; off renders an empty arg."""
        promote = dag.get_task("promote_xgboost")
        context = {"params": {"dry_run": dry_run}}
        rendered = promote.render_template(promote.command, context)
        assert rendered[-1:] == expected
        assert dag.params["dry_run"] is False


class TestDailyDag:
    """Daily forecasts: xgboost fetches, lstm and tft use the store as it is."""

    def test_tasks(self, dagbag):
        """Positive: one forecast per type, the fetching one first."""
        dag = dagbag.dags["energy_forecast_daily"]
        xgb = dag.get_task("forecast_xgboost")
        assert _command(xgb) == [
            "--config", _cli.CONFIGS["xgboost"], "forecast", "--model-type", "xgboost",
        ]
        assert xgb.retries == 2
        assert xgb.retry_delay == timedelta(minutes=10)
        for model_type in ("lstm", "tft"):
            task = dag.get_task(f"forecast_{model_type}")
            assert task.upstream_task_ids == {"forecast_xgboost"}
            assert _command(task) == [
                "--config", _cli.CONFIGS[model_type], "forecast",
                "--model-type", model_type, "--no-fetch",
            ]


class TestStoreDags:
    """Store collection and availability probe."""

    def test_collection(self, dagbag):
        """Positive: the evening fetch of the day-ahead forecasts."""
        (task,) = dagbag.dags["energy_forecast_store_forecasts"].tasks
        assert _command(task)[2:] == ["store", "fetch", "--forecasts"]

    def test_probe(self, dagbag):
        """Positive: two days of actuals and forecasts, no retry."""
        (task,) = dagbag.dags["energy_forecast_store_probe"].tasks
        assert _command(task)[2:] == [
            "store", "fetch", "--actuals", "--forecasts", "--days", "2",
        ]
        assert task.retries == 0


class TestCliOperator:
    """Exit codes of the container decide whether Airflow retries."""

    @pytest.fixture
    def operator(self):
        return _cli.CliOperator(
            task_id="t",
            image="energy-app",
            command=["python", "-m", "src", "monitor", ""],
        )

    @staticmethod
    def _patched(client, **execute):
        """Patch the parent's execute and the Docker client."""
        cli = PropertyMock(return_value=client)
        return (
            patch.object(DockerOperator, "execute", **execute),
            patch.object(_cli.CliOperator, "cli", new_callable=lambda: cli),
        )

    def _run_failing(self, operator, exit_code, client=None):
        client = client or MagicMock()
        client.inspect_container.return_value = {"State": {"ExitCode": exit_code}}
        operator.container = {"Id": "abc"}
        failure = DockerContainerFailedException("Docker container failed")
        parent, docker_client = self._patched(client, side_effect=failure)
        with parent, docker_client:
            operator.execute({})
        return client

    def test_empty_args_dropped(self, operator):
        """Positive: an argument rendered empty never reaches the container."""
        with patch.object(DockerOperator, "execute", return_value=None):
            operator.execute({})
        assert operator.command == ["python", "-m", "src", "monitor"]

    @pytest.mark.parametrize("exit_code", [2, 5])
    def test_final_codes_fail_without_retry(self, operator, exit_code):
        """Positive: drift and config errors raise AirflowFailException."""
        with pytest.raises(AirflowFailException, match=f"exit {exit_code}"):
            self._run_failing(operator, exit_code)

    @pytest.mark.parametrize("exit_code", [1, 3, 4])
    def test_other_codes_retry(self, operator, exit_code):
        """Positive: other codes raise a retryable AirflowException."""
        with pytest.raises(AirflowException) as info:
            self._run_failing(operator, exit_code)
        assert not isinstance(info.value, AirflowFailException)

    def test_failed_container_removed(self, operator):
        """Positive: the failed container is removed after reading its code."""
        client = MagicMock()
        with pytest.raises(AirflowException):
            self._run_failing(operator, 3, client)
        client.remove_container.assert_called_once_with("abc", force=True)

    def test_successful_container_removed(self, operator):
        """Positive: the operator removes the container after a success too."""
        client = MagicMock()
        operator.container = {"Id": "abc"}
        parent, docker_client = self._patched(client, return_value=None)
        with parent, docker_client:
            operator.execute({})
        client.remove_container.assert_called_once_with("abc", force=True)
        client.inspect_container.assert_not_called()

    def test_interrupted_container_removed(self, operator):
        """Edge: a timeout while the container runs removes the container."""
        client = MagicMock()
        operator.container = {"Id": "abc"}
        parent, docker_client = self._patched(
            client, side_effect=TimeoutError("timeout")
        )
        with parent, docker_client, pytest.raises(TimeoutError):
            operator.execute({})
        client.remove_container.assert_called_once_with("abc", force=True)
