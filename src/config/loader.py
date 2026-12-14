"""config/loader.py — Load and validate the pipeline YAML into ``PipelineConfig``.

The only place that reads the YAML file. Validation happens here, at
load time — a malformed or inconsistent config fails before any pipeline
stage runs. ``FileNotFoundError`` and ``yaml.YAMLError`` propagate
unchanged; schema problems raise ``pydantic.ValidationError``.

Which file is "the config" is resolved by :func:`get_active_config_path`:
an explicit path wins, then the ``ENERGY_FORECAST_CONFIG`` environment
variable (set by ``python -m src --config PATH`` and by
``scripts/run_experiment.py``), then ``params.yaml`` in the working
directory. Every stage and every provenance hash goes through it, so an
experiment config never has to be copied over ``params.yaml``.

``$MLFLOW_TRACKING_URI``, when set, replaces ``mlflow.tracking_uri``: the
config files name the host's ``http://localhost:5000``, while containers
(the API, the Airflow task containers) reach the server as ``mlflow:5000``.
"""

import os

import yaml

from src.config.models import PipelineConfig

#: Environment variable naming the active config file.
CONFIG_ENV_VAR = "ENERGY_FORECAST_CONFIG"

#: Fallback config file (relative to the working directory). It is local and
#: gitignored; ``make init`` creates it from :data:`EXAMPLE_CONFIG_PATH`.
DEFAULT_CONFIG_PATH = "params.yaml"

#: Committed template of :data:`DEFAULT_CONFIG_PATH`.
EXAMPLE_CONFIG_PATH = "params.example.yaml"

#: Environment variable that overrides ``mlflow.tracking_uri`` (MLflow's own).
TRACKING_URI_ENV_VAR = "MLFLOW_TRACKING_URI"


def get_active_config_path(config_path: str | None = None) -> str:
    """Resolve the config file path the pipeline should use.

    Args:
        config_path: Explicit path; wins when given.

    Returns:
        ``config_path`` if given, else ``$ENERGY_FORECAST_CONFIG`` if set and
        non-empty, else ``"params.yaml"``.
    """
    if config_path:
        return config_path
    from_env = os.environ.get(CONFIG_ENV_VAR, "").strip()
    return from_env or DEFAULT_CONFIG_PATH


def load_config(config_path: str | None = None) -> PipelineConfig:
    """Load pipeline configuration from a YAML file and validate it.

    Args:
        config_path: Path to the YAML configuration file. ``None`` resolves
            through :func:`get_active_config_path`.

    Returns:
        The validated ``PipelineConfig`` model, with ``mlflow.tracking_uri``
        replaced by ``$MLFLOW_TRACKING_URI`` when that is set.

    Raises:
        FileNotFoundError: If the config file does not exist. A missing
            default ``params.yaml`` names ``make init`` as the fix.
        yaml.YAMLError: If the file is not parseable YAML.
        pydantic.ValidationError: If the config violates the schema
            (missing required key, wrong type, unknown key, or a
            cross-field inconsistency such as ``val_end <= train_end``).
    """
    path = get_active_config_path(config_path)
    if path == DEFAULT_CONFIG_PATH and not os.path.exists(path):
        raise FileNotFoundError(
            f"{DEFAULT_CONFIG_PATH} not found in {os.getcwd()}. Run `make init` "
            f"(copies {EXAMPLE_CONFIG_PATH}) and set the local values listed "
            "in its header."
        )
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    cfg = PipelineConfig.model_validate(raw)
    tracking_uri = os.environ.get(TRACKING_URI_ENV_VAR, "").strip()
    if tracking_uri:
        cfg.mlflow.tracking_uri = tracking_uri
    return cfg
