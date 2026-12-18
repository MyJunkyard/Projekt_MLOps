"""common/hashing.py — Hash helpers for run provenance.

The config hash, file digests and git commit hash are provenance metadata,
not training logic. They live in ``common`` so every stage (including
``features``, which must not import ``training``) can record provenance.
"""

import hashlib
import os
import subprocess
from pathlib import Path

from src.config.loader import get_active_config_path

#: Environment variable with the commit an image was built from (the app
#: image sets it; containers have no ``.git``).
GIT_COMMIT_ENV_VAR = "GIT_COMMIT"


def compute_params_hash(config_path: str | None = None) -> str:
    """Compute SHA256 hash of the active config file.

    The hash serves as a quick fingerprint for comparing runs — two runs
    with the same hash used identical configuration. For full reproducibility,
    the params.yaml file itself is also logged as an MLflow artifact (see
    ``tracking.training_runs.log_training_run``).

    Args:
        config_path: Path to the config file; ``None`` = the active config
            (``config.loader.get_active_config_path``).

    Returns:
        The SHA256 hex digest of the file contents, or "unknown" if the
        file does not exist.
    """
    path_obj = Path(get_active_config_path(config_path))
    if not path_obj.exists():
        return "unknown"
    return hashlib.sha256(path_obj.read_bytes()).hexdigest()


def compute_sha256_file(path: str | Path) -> str:
    """Return the SHA256 hex digest of a file's bytes (superset provenance).

    Args:
        path: File to hash (superset parquet, schema sidecar, raw CSV...).

    Returns:
        The SHA256 hex digest of the file contents.

    Raises:
        OSError: If the file cannot be read (callers guard on existence).
    """
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def get_git_commit_hash() -> str:
    """Get the current git commit hash.

    ``features`` records it in the superset manifest and must not import
    ``training``. ``training.loader.get_git_commit_hash`` re-exports this
    function.

    Returns:
        The ``HEAD`` commit hash. Outside a git repo or without git, the
        commit in ``$GIT_COMMIT`` (the image's build commit), else
        ``"unknown"``.
    """
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return os.environ.get(GIT_COMMIT_ENV_VAR, "").strip() or "unknown"
