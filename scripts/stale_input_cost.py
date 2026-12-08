r"""scripts/stale_input_cost.py — what stale ENTSO-E inputs cost a trained model.

Usage (from the repository root, venv active, MLflow up)::

    python scripts/stale_input_cost.py \
        --base configs/series_f/exp_029_z_and_residual_relative.yaml \
        --stale configs/series_g/exp_030_lag2.yaml configs/series_g/exp_031_lag3.yaml \
        --run-id 5e88c592b2484b3984dfe284d73a4206

Scores one trained run (``--run-id``, default: the base config's champion)
on its own test window several times: once on the superset of ``--base``
(the features it was trained on) and once per ``--stale`` config, whose
superset was featurised with longer ``availability_lag_hours`` on the ENTSO-E
actuals. The model is never retrained, so the difference is the cost of
serving it inputs that end ``k`` hours earlier than in training: the
bounded stale shift of the day-ahead ``/forecast`` endpoint.

Every config must share the feature names of the base (only lags differ) and
point at its own materialised superset. The run is scored with
``evaluation.main.score_run_predictions``; nothing is logged to MLflow and
nothing is written unless ``--out`` is given. All rows are compared on the
(origin, step) keys every superset can score, and each stale variant is
DM-tested against the base (trajectory mode, absolute loss).
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config.loader import CONFIG_ENV_VAR, load_config  # noqa: E402

MODULE_LOGGER_NAME = "scripts.stale_input_cost"
logger = logging.getLogger(MODULE_LOGGER_NAME)

#: Keys of one forecast in the long multi-step predictions frame.
_KEYS = ["origin_timestamp", "horizon_step"]


def build_parser() -> argparse.ArgumentParser:
    """Command-line interface."""
    parser = argparse.ArgumentParser(
        prog="stale_input_cost",
        description="Score one run on supersets with longer ENTSO-E lags.",
    )
    parser.add_argument("--base", type=Path, required=True, help="Training config.")
    parser.add_argument(
        "--stale", type=Path, nargs="+", required=True, help="Longer-lag configs."
    )
    parser.add_argument("--run-id", default=None, help="Run to score.")
    parser.add_argument(
        "--from-date",
        default=None,
        help="Only compare origins on or after this delivery date (YYYY-MM-DD).",
    )
    parser.add_argument("--out", type=Path, default=None, help="Optional CSV.")
    return parser


def external_lag(config_path: Path) -> int:
    """The ENTSO-E actuals' lag of a config (the load leaf's, checked equal)."""
    cfg = load_config(str(config_path))
    ext = cfg.features.external
    lags = {
        ext.load.availability_lag_hours,
        ext.generation.availability_lag_hours,
        ext.cross_border.availability_lag_hours,
    }
    if len(lags) != 1:
        raise ValueError(f"{config_path}: external leaves have different lags {lags}")
    return lags.pop()


def score(config_path: Path, run_id: str | None) -> tuple[str, pd.DataFrame]:
    """Test predictions of ``run_id`` on the superset of ``config_path``."""
    from src.common.selection import open_superset
    from src.evaluation.main import score_run_predictions
    from src.evaluation.reporting import get_model_run_id, get_run_split

    os.environ[CONFIG_ENV_VAR] = str(config_path)
    cfg = load_config(str(config_path))
    run_id = run_id or get_model_run_id(cfg)
    if run_id is None:
        raise ValueError("no --run-id and no champion to score")
    frame, schema = open_superset(cfg)
    data = get_run_split(cfg, run_id, frame)
    scored = score_run_predictions(
        cfg.model_copy(update={"data": data}), frame, schema, run_id
    )
    if not set(_KEYS) <= set(scored.columns):
        raise ValueError("only multi-step runs are supported")
    return run_id, scored


def main(argv: Sequence[str] | None = None) -> int:
    """Score the run on every superset and print the cost table."""
    from src.training.comparison import compare_frames

    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    configs = [args.base, *args.stale]
    lags = [external_lag(path) for path in configs]
    run_id = args.run_id
    frames: list[pd.DataFrame] = []
    for path in configs:
        run_id, scored = score(path, run_id)
        frames.append(scored.set_index(_KEYS).sort_index())
        logger.info("scored %s on %s (%d rows)", run_id, path, len(scored))

    common = frames[0].index
    for frame in frames[1:]:
        common = common.intersection(frame.index)
    if args.from_date is not None:
        # The origin is 12:00 local on D-1: D >= from_date <=> origin >= from_date - 1d.
        first_origin = pd.Timestamp(args.from_date, tz="UTC") - pd.Timedelta(days=1)
        origins = pd.DatetimeIndex(common.get_level_values("origin_timestamp"))
        common = common[origins >= first_origin]
    base = frames[0].loc[common].reset_index()
    base_mae = float(np.mean(np.abs(base["y_pred"] - base["y_true"])))
    rows = []
    for path, lag, frame in zip(configs, lags, frames, strict=True):
        part = frame.loc[common].reset_index()
        abs_err = np.abs(part["y_pred"] - part["y_true"])
        row = {
            "config": str(path),
            "lag_h": lag,
            "stale_h": lag - lags[0],
            "n_scored": len(frame),
            "mae": float(abs_err.mean()),
            "delta_mae": float(abs_err.mean()) - base_mae,
            "mean_abs_pred_change": float(
                np.mean(np.abs(part["y_pred"] - base["y_pred"]))
            ),
            "dm_p": np.nan,
        }
        if path != args.base:
            comparison = compare_frames(part, base, loss="abs", mode="trajectory")
            row["dm_stat"] = comparison.result.statistic
            row["dm_p"] = comparison.result.p_value
        rows.append(row)
    table = pd.DataFrame(rows)
    n_days = base["origin_timestamp"].nunique()
    sys.stdout.write(
        f"\nRun {run_id}: {len(common)} common forecasts ({n_days} origins)\n\n"
        + table.drop(columns=["config"]).to_string(index=False, float_format="%.4g")
        + "\n"
    )
    if args.out is not None:
        table.to_csv(args.out, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
