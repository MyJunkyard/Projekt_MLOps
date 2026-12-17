r"""scripts/refactor_parity.py — prove that a refactor changed no values.

Usage (from the directory that holds the data and configs, venv active,
MLflow up)::

    python scripts/refactor_parity.py record --day 2026-12-01 --out DIR \
        --config configs/production.yaml
    # ... refactor ...
    python scripts/refactor_parity.py check --day 2026-12-01 --out DIR \
        --config configs/production.yaml

``record`` captures, with the code as it is now:

- the feature superset rebuilt from the raw store (the frame and its schema,
  built like ``python -m src featurise`` but written only under ``--out``);
- which registered versions the champions of ``--model-types`` and the
  newest baseline versions are, and that each one loads (unpickles);
- each champion's day-ahead forecast of ``--day`` from an archive snapshot.

``check`` rebuilds all of it with the current code and compares exactly:
the superset frame and schema, the loaded versions, and every forecast
point. A digest of the raw store guards against comparing different inputs.
Nothing outside ``--out`` is written; nothing is logged to MLflow.

Exit code: 0 when everything matches, 1 on a mismatch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config.loader import load_config  # noqa: E402
from src.config.models import PipelineConfig  # noqa: E402

MODULE_LOGGER_NAME = "scripts.refactor_parity"
logger = logging.getLogger(MODULE_LOGGER_NAME)

#: Registered baseline models whose newest version must still load.
BASELINES = ("baseline_persistence", "baseline_seasonal_naive")

META_FILE = "meta.json"
SUPERSET_FILE = "superset.parquet"
SCHEMA_FILE = "schema.json"


def build_parser() -> argparse.ArgumentParser:
    """Command-line interface."""
    parser = argparse.ArgumentParser(
        prog="refactor_parity",
        description="Record or check superset, model loading and forecasts.",
    )
    parser.add_argument("mode", choices=["record", "check"])
    parser.add_argument(
        "--day", required=True, help="Delivery day of the archive forecasts."
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="Directory of the recorded state."
    )
    parser.add_argument("--config", default=None, help="Config (default params.yaml).")
    parser.add_argument(
        "--model-types",
        nargs="+",
        default=["xgboost", "lstm", "tft"],
        help="Champions to load and forecast with.",
    )
    return parser


# ---------------------------------------------------------------------------
# Comparison helpers (pure)
# ---------------------------------------------------------------------------


def inputs_digest(root: Path) -> str:
    """SHA-256 over every file under ``root`` (relative paths and contents).

    Args:
        root: Directory of the inputs (the raw store).

    Returns:
        The hex digest; it changes when any file is added, removed or edited.
    """
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def frame_differences(expected: pd.DataFrame, actual: pd.DataFrame) -> list[str]:
    """Exact differences between two frames, as readable lines.

    Args:
        expected: The recorded frame.
        actual: The rebuilt frame.

    Returns:
        One line per difference (columns, order, shape, dtypes, values); empty
        when the frames are identical.
    """
    problems: list[str] = []
    missing = [c for c in expected.columns if c not in actual.columns]
    extra = [c for c in actual.columns if c not in expected.columns]
    if missing:
        problems.append(f"missing columns {missing}")
    if extra:
        problems.append(f"extra columns {extra}")
    if missing or extra:
        return problems
    if list(expected.columns) != list(actual.columns):
        problems.append("column order differs")
    if len(expected) != len(actual):
        return [*problems, f"rows: expected {len(expected)}, got {len(actual)}"]
    for column in expected.columns:
        old, new = expected[column], actual[column].reset_index(drop=True)
        old = old.reset_index(drop=True)
        if old.dtype != new.dtype:
            problems.append(f"{column}: dtype {old.dtype} -> {new.dtype}")
            continue
        same = (old == new) | (old.isna() & new.isna())
        if bool(same.all()):
            continue
        n_diff = int((~same).sum())
        if pd.api.types.is_numeric_dtype(old) and not pd.api.types.is_bool_dtype(old):
            delta = np.abs(
                old.to_numpy(dtype=float, na_value=np.nan)
                - new.to_numpy(dtype=float, na_value=np.nan)
            )
            problems.append(
                f"{column}: {n_diff} values differ (max abs {np.nanmax(delta):.3g})"
            )
        else:
            problems.append(f"{column}: {n_diff} values differ")
    return problems


def mapping_differences(
    expected: dict[str, Any], actual: dict[str, Any], label: str
) -> list[str]:
    """Key-by-key differences between two JSON-like mappings."""
    return [
        f"{label} {key}: expected {expected.get(key)!r}, got {actual.get(key)!r}"
        for key in sorted(set(expected) | set(actual))
        if expected.get(key) != actual.get(key)
    ]


# ---------------------------------------------------------------------------
# State capture
# ---------------------------------------------------------------------------


def build_superset(cfg: PipelineConfig) -> tuple[pd.DataFrame, dict[str, Any]]:
    """The superset frame and schema as featurise builds them (not written)."""
    from src.common.clock import market_tz
    from src.features.build import build_features
    from src.features.raw import load_raw_data
    from src.ingestion.forecasts.cache import load_forecast_inputs
    from src.ingestion.weather import load_weather_cache

    raw_dir = cfg.data.raw_path
    df = load_raw_data(str(Path(raw_dir) / "entsoe_prices.csv"))
    start, end = df["timestamp"].min(), df["timestamp"].max()
    weather = None
    if cfg.features.weather.acquired:
        weather = {
            location: load_weather_cache(
                raw_dir,
                location,
                start,
                end,
                cfg.features.weather.variables,
                allow_synthetic=cfg.features.weather.allow_synthetic,
            )
            for location in cfg.features.weather.locations
        }
    forecasts = (
        load_forecast_inputs(cfg, raw_dir, start, end)
        if cfg.features.forecast.enabled
        else None
    )
    frame, schema = build_features(
        df,
        cfg.features,
        cfg.data.target_col,
        temporal=cfg.temporal,
        weather=weather,
        drop_na=False,
        tz=market_tz(cfg.data.entsoe.bidding_zone),
        forecasts=forecasts,
    )
    return frame, json.loads(schema.model_dump_json())


def _class_path(model: Any) -> str:
    kind = type(model)
    return f"{kind.__module__}.{kind.__qualname__}"


def load_models(cfg: PipelineConfig, model_types: Iterable[str]) -> dict[str, Any]:
    """Load each champion and the newest baseline versions.

    Returns:
        ``{"champions": {type: served model}, "versions": {name: "v<n> run <id>"},
        "classes": {name: class path}}``.
    """
    import mlflow

    from src.serving.registry import load_served_model
    from src.tracking.runs import load_model_from_registry

    champions = {}
    versions: dict[str, str] = {}
    classes: dict[str, str] = {}
    for model_type in model_types:
        served = load_served_model(cfg, model_type)
        champions[model_type] = served
        versions[model_type] = f"v{served.version} run {served.run_id}"
        classes[model_type] = _class_path(served.model)
    client = mlflow.MlflowClient()
    for name in BASELINES:
        found = client.search_model_versions(f"name='{name}'")
        if not found:
            versions[name] = "none registered"
            continue
        newest = max(found, key=lambda version: int(version.version))
        model = load_model_from_registry(cfg, run_id=str(newest.run_id))
        versions[name] = f"v{newest.version} run {newest.run_id}"
        classes[name] = _class_path(model)
    return {"champions": champions, "versions": versions, "classes": classes}


def forecast_points(
    cfg: PipelineConfig, served: Any, day: pd.Timestamp, work_dir: Path
) -> pd.DataFrame:
    """The archive forecast of ``day``; its snapshot and log go to ``work_dir``."""
    from src.serving.forecast import run_forecast

    forecast_cfg = cfg.serving.forecast.model_copy(
        update={
            "inputs_dir": str(work_dir / "inputs"),
            "log_dir": str(work_dir / "forecasts"),
        }
    )
    run_cfg = cfg.model_copy(
        update={"serving": cfg.serving.model_copy(update={"forecast": forecast_cfg})}
    )
    result = run_forecast(run_cfg, served, day, inputs="archive", fetch=False)
    return result.points.reset_index(drop=True)


def capture(
    cfg: PipelineConfig, day: pd.Timestamp, model_types: Sequence[str], work_dir: Path
) -> dict[str, Any]:
    """Everything ``record`` stores and ``check`` compares."""
    logger.info("hashing the raw store %s", cfg.data.raw_path)
    digest = inputs_digest(Path(cfg.data.raw_path))
    logger.info("rebuilding the superset")
    frame, schema = build_superset(cfg)
    logger.info("superset: %d rows x %d columns", len(frame), frame.shape[1])
    models = load_models(cfg, model_types)
    forecasts = {}
    for model_type, served in models["champions"].items():
        logger.info("archive forecast of %s by %s", day.date(), model_type)
        forecasts[model_type] = forecast_points(cfg, served, day, work_dir)
    return {
        "inputs_digest": digest,
        "frame": frame,
        "schema": schema,
        "versions": models["versions"],
        "classes": models["classes"],
        "forecasts": forecasts,
    }


# ---------------------------------------------------------------------------
# Record / check
# ---------------------------------------------------------------------------


def _forecast_file(model_type: str) -> str:
    return f"forecast_{model_type}.parquet"


def record(state: dict[str, Any], out: Path, day: pd.Timestamp) -> None:
    """Write the captured state under ``out``."""
    out.mkdir(parents=True, exist_ok=True)
    state["frame"].to_parquet(out / SUPERSET_FILE, index=False)
    (out / SCHEMA_FILE).write_text(json.dumps(state["schema"], indent=2), "utf-8")
    for model_type, points in state["forecasts"].items():
        points.to_parquet(out / _forecast_file(model_type), index=False)
    meta = {
        "day": day.date().isoformat(),
        "inputs_digest": state["inputs_digest"],
        "versions": state["versions"],
        "classes": state["classes"],
        "model_types": sorted(state["forecasts"]),
    }
    (out / META_FILE).write_text(json.dumps(meta, indent=2), "utf-8")
    logger.info("recorded the state in %s", out)


def check(state: dict[str, Any], out: Path, day: pd.Timestamp) -> list[str]:
    """Compare the captured state with the one recorded under ``out``.

    Returns:
        The differences (empty when everything matches). Changed class paths
        are reported as information only: a moved class still unpickles.
    """
    meta = json.loads((out / META_FILE).read_text("utf-8"))
    if meta["day"] != day.date().isoformat():
        return [f"recorded for {meta['day']}, checked for {day.date()}"]
    if meta["inputs_digest"] != state["inputs_digest"]:
        return ["the raw store changed since the record; record again"]
    problems = mapping_differences(meta["versions"], state["versions"], "version")
    for name in sorted(set(meta["classes"]) & set(state["classes"])):
        if meta["classes"][name] != state["classes"][name]:
            logger.info(
                "class of %s moved: %s -> %s",
                name,
                meta["classes"][name],
                state["classes"][name],
            )
    recorded = pd.read_parquet(out / SUPERSET_FILE)
    problems += [
        f"superset {line}" for line in frame_differences(recorded, state["frame"])
    ]
    schema = json.loads((out / SCHEMA_FILE).read_text("utf-8"))
    problems += mapping_differences(
        schema.get("columns", {}), state["schema"].get("columns", {}), "schema column"
    )
    for model_type in meta["model_types"]:
        points = state["forecasts"].get(model_type)
        if points is None:
            problems.append(f"forecast {model_type}: not produced")
            continue
        expected = pd.read_parquet(out / _forecast_file(model_type))
        problems += [
            f"forecast {model_type} {line}"
            for line in frame_differences(expected, points)
        ]
    return problems


def main(argv: Sequence[str] | None = None) -> int:
    """Record the state, or check the current code against the record."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    cfg = load_config(args.config)
    day = pd.Timestamp(args.day).normalize()
    work_dir = args.out / ("record_work" if args.mode == "record" else "check_work")
    state = capture(cfg, day, args.model_types, work_dir)
    if args.mode == "record":
        record(state, args.out, day)
        return 0
    problems = check(state, args.out, day)
    if problems:
        sys.stdout.write("PARITY FAILED\n" + "\n".join(problems) + "\n")
        return 1
    sys.stdout.write("parity OK: superset, schema, models and forecasts match\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
