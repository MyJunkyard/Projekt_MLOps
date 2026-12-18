"""Shared pytest fixtures for the MLOps test suite.

Fixtures provide small, deterministic, in-memory data and config so that
tests do not rely on real configuration files or data artifacts. Autouse
fixtures make every test hermetic: it runs in an empty temporary working
directory with the pipeline env vars removed, and the session fails if
anything was written into the repository.

Config fixtures return validated ``PipelineConfig`` models (the type the
pipeline code consumes); tests may mutate attributes on them freely —
fixtures are function-scoped, so each test gets a fresh instance.
"""

import logging
import os
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from src.common.schema import FeatureSchema
from src.config.models import PipelineConfig

_TESTS_ROOT = Path(__file__).parent
_LAYER_MARKERS = ("unit", "integration", "functional")


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Mark every test with its layer (unit / integration / functional).

    The layer is the first directory under ``tests/``, so ``pytest -m unit``
    selects ``tests/unit/**`` without each module declaring ``pytestmark``.
    """
    for item in items:
        try:
            relative = Path(str(item.fspath)).resolve().relative_to(_TESTS_ROOT)
        except ValueError:
            continue
        layer = relative.parts[0] if relative.parts else ""
        if layer in _LAYER_MARKERS:
            item.add_marker(getattr(pytest.mark, layer))


#: Repository root. Tests run in a per-test temporary working directory
#: (see ``_isolated_cwd``), so a test that means to read a tracked repo file
#: must build its path from this constant.
REPO_ROOT = Path(__file__).resolve().parents[1]

#: Folders that ML libraries write into the working directory by default.
#: The pipeline switches these writes off; a test run must not create them.
_TOOL_ARTIFACT_DIRS = ("catboost_info", "lightning_logs")

#: Repo folders the pipeline writes to by default; watched recursively.
_OUTPUT_DIRS = ("data", "logs", "models", "mlruns", "reports")

#: Root entries that pytest and its plugins create themselves.
_ALLOWED_ROOT_PREFIXES = ("__pycache__", ".pytest_cache", ".coverage")

#: Environment variables that change pipeline behaviour. Removed for every
#: test so the developer's shell (or docker-compose) cannot leak in.
_PIPELINE_ENV_VARS = (
    "ENERGY_FORECAST_CONFIG",
    "ENTSOE_API_KEY",
    "ENTSOE_API_TOKEN_FILE",
    "GIT_COMMIT",
    "MLFLOW_TRACKING_URI",
)


_saved_env: dict[str, str] = {}


def pytest_configure(config: pytest.Config) -> None:
    """Remove the pipeline env vars before collection.

    Collection imports every module under test, before any fixture runs; a
    module that read an env var at import would see the developer's shell.
    """
    for name in _PIPELINE_ENV_VARS:
        if name in os.environ:
            _saved_env[name] = os.environ.pop(name)


def pytest_unconfigure(config: pytest.Config) -> None:
    """Restore the env vars removed in ``pytest_configure``."""
    os.environ.update(_saved_env)
    _saved_env.clear()


def _repo_snapshot() -> set[str]:
    """Return the repo root entries plus every file under the output dirs."""
    entries = {p.name for p in REPO_ROOT.iterdir()}
    for name in _OUTPUT_DIRS:
        folder = REPO_ROOT / name
        if folder.is_dir():
            entries.update(
                p.relative_to(REPO_ROOT).as_posix() for p in folder.rglob("*")
            )
    return entries


@pytest.fixture(scope="session", autouse=True)
def _no_writes_into_repo():
    """Fail the run if any test wrote into the repository.

    Covers new root entries (e.g. CatBoost's ``catboost_info/``) and new
    files under the pipeline's default output folders.
    """
    before = _repo_snapshot()
    yield
    created = sorted(
        entry
        for entry in _repo_snapshot() - before
        if not entry.startswith(_ALLOWED_ROOT_PREFIXES)
    )
    tool_dirs = [name for name in created if name in _TOOL_ARTIFACT_DIRS]
    assert not tool_dirs, (
        f"Test run created {tool_dirs} in the project root — switch the "
        "library's file writing off (see training.fitting) instead."
    )
    assert not created, (
        f"Test run wrote into the repository: {created[:20]} — point the "
        "code under test at tmp_path instead."
    )


@pytest.fixture
def repo_root() -> Path:
    """Absolute repository root, for tests that read tracked repo files."""
    return REPO_ROOT


@pytest.fixture(autouse=True)
def _isolated_cwd(tmp_path, monkeypatch):
    """Run every test in its own empty working directory.

    Config defaults are relative (``data/raw/``, ``params.yaml``,
    ``reports/`` …). Without this, they resolve to the developer's
    git-ignored local data, and a test can pass locally but fail in a clean
    CI checkout.
    """
    monkeypatch.chdir(tmp_path)


@pytest.fixture(autouse=True)
def _clean_env():
    """Remove pipeline env vars and restore the whole environment afterwards.

    ``patch.dict`` snapshots ``os.environ``, so variables set by the code
    under test (e.g. ``--config`` exporting ``ENERGY_FORECAST_CONFIG``) are
    undone too.
    """
    with mock.patch.dict(os.environ):
        for name in _PIPELINE_ENV_VARS:
            os.environ.pop(name, None)
        yield


@pytest.fixture(autouse=True)
def _no_project_log_pollution(tmp_path, monkeypatch):
    """Keep pytest runs out of the project-local pipeline log.

    ``src.common.logsetup.setup_logging`` mirrors every pipeline log record
    to ``logs/energy_forecast_pipeline.log``. Contract/ingest tests call the
    real ``main()`` entry points, so without isolation dozens of temp-dir
    runs interleave in that one file and look like a single failing app run
    (see log range 11552+ / pytest-125).

    The fixture redirects the *default* log file to a per-test tmp path and
    detaches any pre-existing ``FileHandler`` from the ``src*`` package
    loggers for the duration of the test. Explicit ``logging.file`` configs
    still write where asked, and ``caplog`` keeps working (``propagate`` is
    untouched — only handlers are managed).
    """
    import src.common.logsetup as logsetup

    redirected = tmp_path / "logs" / "pytest.log"
    monkeypatch.setattr(logsetup, "DEFAULT_LOG_FILE", str(redirected))
    # ``tests/unit/common/test_utils.py`` does
    # ``from src.common.logsetup import DEFAULT_LOG_FILE`` at module import,
    # so the constant is also bound as ``test_utils.DEFAULT_LOG_FILE`` —
    # patch that reference too when the module is already imported.
    import sys

    tu = sys.modules.get("tests.unit.common.test_utils")
    if tu is not None and hasattr(tu, "DEFAULT_LOG_FILE"):
        monkeypatch.setattr(tu, "DEFAULT_LOG_FILE", str(redirected))

    managed_names = [
        "src",
        "src.ingestion",
        "src.features",
        "src.training",
        "src.evaluation",
        "src.serving",
        "src.monitoring",
    ]
    # Detach handlers that would write to the project log so records from a
    # previous test (same worker process) cannot leak into this one.
    detached: list[tuple[logging.Logger, logging.Handler]] = []
    for name in managed_names:
        logger = logging.getLogger(name)
        for handler in list(logger.handlers):
            if isinstance(handler, logging.FileHandler):
                logger.removeHandler(handler)
                detached.append((logger, handler))

    try:
        yield redirected
    finally:
        # Close + drop any FileHandler the test created (e.g. via
        # setup_logging with the redirected default), then restore what we
        # detached. Closing matters on Windows (file locks).
        for name in managed_names:
            logger = logging.getLogger(name)
            for handler in list(logger.handlers):
                if isinstance(handler, logging.FileHandler):
                    logger.removeHandler(handler)
                    try:
                        handler.close()
                    except Exception:  # noqa: BLE001 - best-effort cleanup
                        pass
        for logger, handler in detached:
            logger.addHandler(handler)



@pytest.fixture(autouse=True)
def _no_tracking_server(monkeypatch):
    """Fail a test that points MLflow at a tracking server.

    The config default (``http://localhost:5000``) is the developer's live
    server; a test that reaches it reads or writes real runs. Tests log to
    ``tests.fakes.tracker.FakeTracker``, patch ``connect`` / ``mlflow`` in the
    module under test, or use a ``file:`` store under ``tmp_path``.
    """
    import mlflow

    real_set_tracking_uri = mlflow.set_tracking_uri

    def guarded(uri, *args, **kwargs):
        if str(uri).startswith(("http://", "https://")):
            raise AssertionError(
                f"test pointed MLflow at the tracking server {uri} — use "
                "FakeTracker or patch src.tracking.client.connect"
            )
        return real_set_tracking_uri(uri, *args, **kwargs)

    monkeypatch.setattr(mlflow, "set_tracking_uri", guarded)


@pytest.fixture
def sample_config() -> PipelineConfig:
    """Minimal valid PipelineConfig; model defaults fill every other key."""
    return PipelineConfig.model_validate(
        {
            "data": {
                "target_col": "price_eur_mwh",
                "train_end": "2023-12-31",
                "val_end": "2024-01-01",
            },
            "features": {
                "calendar": {
                    "basic": {"enabled": True},
                    "holiday_adjacent": {"enabled": True},
                },
                "target": {
                    "recent": {"enabled": True, "hours": [0, 1, 23]},
                    "rolling": {"enabled": True, "windows": [24]},
                },
            },
            "model": {
                "type": "sklearn.dummy.DummyRegressor",
                "params": {"strategy": "mean"},
            },
            "evaluation": {"metrics": ["rmse", "mae"]},
        }
    )


@pytest.fixture
def sample_config_stage2() -> PipelineConfig:
    """Full-featured config: XGBoost, lags enabled, holidays, window-free metrics."""
    return PipelineConfig.model_validate(
        {
            "data": {
                "target_col": "price_eur_mwh",
                "train_end": "2023-12-31",
                "val_end": "2024-01-01",
                "entsoe": {"bidding_zone": "PL", "start_date": "2018-01-01"},
            },
            "features": {
                "calendar": {
                    "basic": {"enabled": True},
                    "holiday_adjacent": {"enabled": True},
                },
                "target": {
                    "recent": {"enabled": True, "hours": [0, 1, 23]},
                    "rolling": {"enabled": True, "windows": [24]},
                    "derivative": {
                        "enabled": False,
                        "order": [1, 2],
                        "smooth_windows": [3],
                    },
                },
            },
            "model": {
                "type": "xgboost.XGBRegressor",
                "params": {
                    "n_estimators": 10,
                    "max_depth": 3,
                    "learning_rate": 0.1,
                },
            },
            "evaluation": {
                # Window-free metrics only: rmae needs an evaluation window
                # longer than naive_period, which the short fixture splits
                # do not have.
                "primary_metric": "mae",
                "metrics": ["mae", "rmse", "smape", "r2"],
                "generate_plots": True,
                "residual_breakdown": ["hour", "day_of_week", "month", "is_holiday"],
            },
        }
    )


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Small hourly DataFrame spanning train/val/test boundaries.

    Covers the local (Europe/Warsaw, UTC+1) delivery days 2023-12-30 ..
    2024-01-01: 72 hours from 2023-12-29 23:00 UTC. With train_end=2023-12-31
    and val_end=2024-01-01 the train, val and test splits hold one delivery
    day (24h) each.
    """
    timestamps = pd.date_range(
        start="2023-12-29 23:00:00", periods=72, freq="h", tz="UTC"
    )
    prices = np.linspace(40.0, 60.0, num=72)
    return pd.DataFrame({"timestamp": timestamps, "price_eur_mwh": prices})


@pytest.fixture
def entsoe_sample_df() -> pd.DataFrame:
    """DataFrame mimicking ENTSO-E price data with gaps.

    Spans 2024-03-30 00:00 to 2024-04-01 23:00 (72 hours) with
    two rows removed to simulate data gaps.
    """
    timestamps = pd.date_range(
        start="2024-03-30 00:00:00", periods=72, freq="h", tz="UTC"
    )
    prices = np.linspace(40.0, 60.0, num=72)

    # Remove two rows to simulate gaps
    df = pd.DataFrame({"timestamp": timestamps, "price_eur_mwh": prices})
    df = df.drop(index=[26, 34]).reset_index(drop=True)
    return df


@pytest.fixture
def known_holidays_2024() -> list:
    """Known Polish public holiday dates for 2024."""
    return [
        "2024-01-01",  # New Year
        "2024-04-01",  # Easter Monday
        "2024-05-01",  # Labour Day
        "2024-05-03",  # Constitution Day
        "2024-05-30",  # Corpus Christi
        "2024-08-15",  # Assumption
        "2024-11-01",  # All Saints
        "2024-11-11",  # Independence Day
        "2024-12-25",  # Christmas Day
        "2024-12-26",  # Second Day of Christmas
    ]


#: Families of the columns ``sample_df_with_features`` adds.
SAMPLE_FEATURE_FAMILIES: dict[str, str] = {
    "hour": "calendar.basic",
    "day_of_week": "calendar.basic",
    "month": "calendar.basic",
    "week_of_year": "calendar.basic",
    "is_holiday": "calendar.basic",
    "is_workday": "calendar.basic",
    "lag_1h": "target.recent",
    "lag_2h": "target.recent",
    "lag_24h": "target.recent",
}


@pytest.fixture
def sample_df_with_features(sample_df: pd.DataFrame) -> pd.DataFrame:
    """sample_df with its delivery keys plus calendar and lag-style features."""
    from src.common.clock import delivery_dates, slots

    df = sample_df.copy()
    ts = df["timestamp"]
    df.insert(1, "delivery_date", delivery_dates(ts, "Europe/Warsaw"))
    df.insert(2, "slot", slots(ts, "Europe/Warsaw"))
    df["hour"] = ts.dt.hour
    df["day_of_week"] = ts.dt.dayofweek
    df["month"] = ts.dt.month
    df["week_of_year"] = ts.dt.isocalendar().week.astype(int)
    df["is_holiday"] = False
    df["is_workday"] = (df["day_of_week"] < 5) & (~df["is_holiday"])
    df["lag_1h"] = df["price_eur_mwh"].shift(1)
    df["lag_2h"] = df["price_eur_mwh"].shift(2)
    df["lag_24h"] = df["price_eur_mwh"].shift(24)
    return df


@pytest.fixture
def raw_csv_path(tmp_path, sample_df: pd.DataFrame) -> str:
    """Write sample_df to a temp CSV and return its path."""
    path = tmp_path / "raw" / "synthetic.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    sample_df.to_csv(path, index=False)
    return str(path)


@pytest.fixture
def superset_dir(
    tmp_path, sample_df_with_features: pd.DataFrame, sample_config
) -> str:
    """Materialise a superset in a temp dir and point the config at it.

    Training and evaluation read the superset produced by ``make featurise``.
    This fixture
    reproduces that artifact for unit/integration tests — parquet, schema
    sidecar and manifest — and repoints ``data.superset_dir`` so
    ``common.selection.open_superset`` finds it without touching the project tree.

    Args:
        tmp_path: Pytest temp directory.
        sample_df_with_features: Feature frame to materialise.
        sample_config: Config whose ``superset_dir`` is redirected.

    Returns:
        The superset directory path.
    """
    from src.common.schema import schema_from_dataframe
    from src.common.superset import (
        build_manifest,
        superset_paths,
        write_manifest,
    )

    directory = tmp_path / "superset"
    directory.mkdir(parents=True, exist_ok=True)
    sample_config.data.superset_dir = str(directory) + "/"

    paths = superset_paths(sample_config)
    sample_df_with_features.to_parquet(paths.parquet, index=False)

    # Feature columns get their real families, so selection tests resolve
    # the same families a featurised superset would carry.
    schema = schema_from_dataframe(
        sample_df_with_features,
        target_col=sample_config.data.target_col,
        families=SAMPLE_FEATURE_FAMILIES,
    )
    schema.save(paths.schema)

    write_manifest(paths, build_manifest(paths, sample_config, raw_csv_path=None))
    return str(directory)


@pytest.fixture
def superset_path(superset_dir: str, sample_config) -> str:
    """Path to the parquet inside the fixture-materialised superset."""
    from src.common.superset import superset_paths

    return str(superset_paths(sample_config).parquet)


@pytest.fixture
def sample_superset_frame() -> tuple[pd.DataFrame, FeatureSchema]:
    """Realistic hourly day-ahead superset plus its schema.

    25 local delivery days (2024-01-01..25) of a daily-seasonal price, load and
    temperature, featurised by the real ``build_features``: calendar of the
    target hour, ``warsaw__temperature_2m_recent_0h`` and
    ``load_mw_recent_0h`` (known at the 10:00 cutoff), and the price features
    ``price_eur_mwh_rolling_mean_24h`` / ``_seasonal_fresh`` (origin-aligned)
    and ``_seasonal_week`` (weekly-aligned). Three rows of one day are removed
    (a deliberate gap) and warm-up NaNs are kept, as in a materialised
    superset.

    Used by the horizon, strategy and evaluation tests that need real
    delivery-day structure.

    Returns:
        ``(frame, schema)`` — the superset frame (RangeIndex) and its schema.
    """
    from src.config.models import FeaturesConfig
    from src.features.build import build_features

    rng = np.random.default_rng(7)
    n_rows = 25 * 24
    timestamps = pd.date_range(
        "2023-12-31 23:00", periods=n_rows, freq="h", tz="UTC"
    )
    hours = timestamps.hour.to_numpy()
    raw = pd.DataFrame(
        {
            "timestamp": timestamps,
            "price_eur_mwh": 80.0
            + 20.0 * np.sin(2 * np.pi * hours / 24)
            + rng.normal(0.0, 3.0, n_rows),
            "load_mw": 15000.0 + 2000.0 * np.sin(2 * np.pi * (hours - 6) / 24),
        }
    )
    weather = {
        "warsaw": pd.DataFrame(
            {
                "timestamp": timestamps,
                "temperature_2m": 2.0
                + 5.0 * np.sin(2 * np.pi * (hours - 14) / 24)
                + rng.normal(0.0, 0.5, n_rows),
            }
        )
    }
    observed = {"recent_hours": [0], "rolling_windows": [], "seasonal": {
        "fresh": False, "weekly": False}}
    features = FeaturesConfig.model_validate(
        {
            "calendar": {"basic": {"enabled": True}},
            "weather": {
                "variables": ["temperature_2m"],
                "locations": ["warsaw"],
                "level": {"enabled": True, **observed},
            },
            "target": {
                "rolling": {"enabled": True, "windows": [24]},
                "seasonal": {"enabled": True},
            },
            "external": {"load": {"enabled": True, **observed}},
        }
    )
    frame, schema = build_features(
        raw, features, "price_eur_mwh", weather=weather, drop_na=False,
        tz="Europe/Warsaw",
    )
    # Deliberate gap: 3 consecutive hours of delivery day 2024-01-05 missing
    # (inside the 7-day warm-up of the weekly feature).
    frame = frame.drop(index=[96, 97, 98]).reset_index(drop=True)
    return frame, schema
