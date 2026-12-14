"""Pipeline CLI commands as Airflow tasks, each in its own app container.

Every task runs ``python -m src --config <config> <command ...>`` in a new
container of the app image (the API's image), on the compose network, with the
project's folders bind-mounted from the host. Airflow itself holds no project
code or data: it only starts the containers through the Docker API
(``DOCKER_HOST``, the socket proxy) and maps their exit codes to retries
(:func:`_exit_codes.retry_decision`).
"""

import os
from datetime import timedelta
from typing import Any

import pendulum
from _exit_codes import describe_exit, retry_decision
from airflow.providers.docker.exceptions import DockerContainerFailedException
from airflow.providers.docker.operators.docker import DockerOperator
from airflow.sdk.exceptions import AirflowException, AirflowFailException
from docker.types import Mount

#: Image of the task containers (built from ./Dockerfile as the api service).
APP_IMAGE = "energy-app"

#: Compose network (fixed name), so tasks reach mlflow:5000.
NETWORK = "energy-forecast"

#: Working directory of the app image; the pipeline's relative paths start here.
APP_DIR = "/app"

#: Production config of each model type, relative to the app directory.
CONFIGS = {
    "xgboost": "configs/production.yaml",
    "lstm": "configs/production_lstm.yaml",
    "tft": "configs/production_tft.yaml",
}

#: Model types in training and forecast order (the default type first).
MODEL_TYPES = ("xgboost", "lstm", "tft")

#: Config of the tasks shared by all types (ingest, featurise, store fetches).
DEFAULT_CONFIG = CONFIGS["xgboost"]

TIMEZONE = pendulum.timezone("Europe/Warsaw")

#: First data interval of every DAG; catchup is off, so it only anchors schedules.
START_DATE = pendulum.datetime(2026, 12, 1, tz=TIMEZONE)

#: Pool of every task that writes the information store (one at a time).
STORE_WRITER_POOL = "store_writer"

#: Pool of the model-heavy tasks (one model in memory at a time).
TRAINING_POOL = "training"

TASK_ENVIRONMENT = {
    "MLFLOW_TRACKING_URI": "http://mlflow:5000",
    "MLFLOW_DISABLE_AGENT_HINT": "1",
    "ENTSOE_API_TOKEN_FILE": "/run/secrets/entsoe_api_token",
}

#: Settings shared by every DAG.
DAG_DEFAULTS: dict[str, Any] = {
    "start_date": START_DATE,
    "catchup": False,
    "max_active_runs": 1,
    "is_paused_upon_creation": True,
    "tags": ["energy-forecast"],
}


def host_project_dir() -> str:
    """Return the project's host path, the source of the task containers' mounts.

    The Docker daemon resolves bind sources on the host, so the path inside
    the Airflow container would be wrong.

    Raises:
        RuntimeError: If ``HOST_PROJECT_DIR`` is not set (the DAGs then fail
            to import, visibly in the UI).
    """
    value = os.environ.get("HOST_PROJECT_DIR", "").strip()
    if not value:
        raise RuntimeError(
            "HOST_PROJECT_DIR is not set: start Airflow with `make airflow-up`, "
            "which passes the project's host path."
        )
    return value.rstrip("/\\")


def task_mounts(host_dir: str) -> list[Mount]:
    """Bind mounts of a task container.

    Args:
        host_dir: The project's host path (:func:`host_project_dir`).

    Returns:
        ``data``, ``reports`` and ``logs`` writable, ``configs`` and
        ``params.yaml`` read-only, and the ENTSO-E token file read-only at
        ``TASK_ENVIRONMENT["ENTSOE_API_TOKEN_FILE"]``.
    """

    def bind(source: str, target: str, read_only: bool = False) -> Mount:
        return Mount(target, f"{host_dir}/{source}", type="bind", read_only=read_only)

    return [
        bind("data", f"{APP_DIR}/data"),
        bind("reports", f"{APP_DIR}/reports"),
        bind("logs", f"{APP_DIR}/logs"),
        bind("configs", f"{APP_DIR}/configs", read_only=True),
        bind("params.yaml", f"{APP_DIR}/params.yaml", read_only=True),
        bind(
            "secrets/entsoe_api_token.txt",
            TASK_ENVIRONMENT["ENTSOE_API_TOKEN_FILE"],
            read_only=True,
        ),
    ]


class CliOperator(DockerOperator):
    """Run one ``python -m src`` command in an app container.

    The container's output goes to the task log. A non-zero exit fails the
    task; :func:`_exit_codes.retry_decision` decides whether Airflow retries
    it. Containers are removed after the run, also after a failure or a kill.
    """

    def execute(self, context: Any) -> None:
        # A templated flag that renders empty (e.g. --dry-run when off) would
        # reach argparse as an empty positional argument.
        self.command = [arg for arg in self.command if arg]
        try:
            super().execute(context)
        except DockerContainerFailedException as exc:
            exit_code = self._exit_code_and_remove()
            outcome = f"`{' '.join(self.command)}`: {describe_exit(exit_code)}"
            if retry_decision(exit_code) == "fail":
                raise AirflowFailException(f"{outcome}; not retried") from exc
            raise AirflowException(outcome) from exc
        except BaseException:
            # Timeout or any other interruption: the container must not run on.
            if self.container is not None:
                self._remove_container()
            raise

    def on_kill(self) -> None:
        super().on_kill()
        if self.container is not None:
            self._remove_container()

    def _exit_code_and_remove(self) -> int:
        """Read the failed container's exit code, then remove the container."""
        container_id = self.container["Id"]
        state = self.cli.inspect_container(container_id)["State"]
        self._remove_container()
        return int(state["ExitCode"])

    def _remove_container(self) -> None:
        """Remove the task's container (stops it first if it still runs)."""
        try:
            self.cli.remove_container(self.container["Id"], force=True)
        except Exception as exc:  # already gone, or the daemon refused
            self.log.warning("Could not remove container: %s", exc)


def cli_task(
    task_id: str,
    *args: str,
    execution_timeout: timedelta,
    config: str = DEFAULT_CONFIG,
    retries: int = 1,
    retry_delay: timedelta = timedelta(minutes=5),
    pool: str | None = None,
    priority_weight: int = 1,
) -> CliOperator:
    """Create the task that runs ``python -m src --config <config> <args>``.

    Args:
        task_id: Airflow task id.
        *args: The CLI command and its options. An element may be a Jinja
            template; one that renders empty is dropped.
        execution_timeout: Hard limit of one try; the container is stopped.
        config: Config file, relative to the app directory.
        retries: Retries after a retryable exit code.
        retry_delay: Wait between tries.
        pool: Airflow pool (default: ``default_pool``).
        priority_weight: Order among tasks waiting for the same pool slot
            (higher first; absolute, not summed over downstream tasks).

    Returns:
        The operator, attached to the DAG of the enclosing ``with DAG`` block.
    """
    return CliOperator(
        task_id=task_id,
        image=APP_IMAGE,
        command=["python", "-m", "src", "--config", config, *args],
        environment=dict(TASK_ENVIRONMENT),
        mounts=task_mounts(host_project_dir()),
        network_mode=NETWORK,
        auto_remove="success",
        mount_tmp_dir=False,
        do_xcom_push=False,
        labels={"energy-forecast.task": task_id},
        execution_timeout=execution_timeout,
        retries=retries,
        retry_delay=retry_delay,
        pool=pool or "default_pool",
        priority_weight=priority_weight,
        weight_rule="absolute",
    )
