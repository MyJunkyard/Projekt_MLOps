r"""scripts/forecast_feature_value.py — value of a perfect or noisy forecast feature.

Usage (from the repository root, venv active; no MLflow needed)::

    python scripts/forecast_feature_value.py \
        --config configs/series_f/exp_029_z_and_residual_relative.yaml \
        --out data/experiments/series_h.csv

Upper bound of what a day-ahead *forecast* feature could add to a trained
model (plan ``docs/stage5_ws4_forecast_endpoint_plan.md`` §11.4 step 1):
the config's ``shared`` model is retrained with one extra **target-aligned**
column — the value of a series at the target hour of each step, as an official
day-ahead forecast would give it — and scored on the test split against the
same model retrained without it.

Arms (``--arms``, default all):

- ``base``: the config's features (should reproduce the config's own run).
- ``load``: + the *actual* load at the target hour (a perfect load forecast).
- ``load_n{p}``: + the actual load with relative AR(1) noise whose mean absolute
  percentage error is ``p`` % (``--noise``, default 1, 2, 4): how fast the
  value decays with forecast error. AR(1) with ``phi = --phi`` per hour gives
  errors that persist over hours, as real forecast errors do; real errors are
  also biased and regime-dependent, so this is a sensitivity sweep, not a
  forecast model.
- ``residual``: + the actual residual load (load − wind − solar) at the target
  hour: the upper bound of load plus wind/solar forecasts.
- ``res_share``: + (wind + solar) / load at the target hour (scale-free).
- ``residual_dev``: + the residual load at the target hour minus its mean over
  the 168 hours ending 48 hours before it (known at the origin), so the level
  drift of the residual load (solar build-out) does not shift the feature.
- ``load_dev``: the same deviation for the load.
- ``residual_dev_n{mw}``: ``residual_dev`` with AR(1) noise of mean absolute
  error ``mw`` MW (``--residual-noise``, default 250, 500, 1000) on the
  target-hour residual: how good a load + wind/solar forecast must be.

Every arm trains in-process with the config's model, target transform and
early stopping (``training.fitting.fit_model``), logs nothing to MLflow and
writes nothing unless ``--out`` is given. Arms are compared on the
(origin, step) keys all of them can score; each arm is DM-tested against
``base`` (trajectory mode, absolute loss).

The oracle columns come from the training raw store (``data/raw``), normalised
to the superset's 24 slots per day (``common.clock.slot_frame``). Their family
is registered for this process only (``experiment.forecast``, availability
``forecastable``); the registry in ``common/families.py`` is not changed.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.common import families  # noqa: E402
from src.common.clock import (  # noqa: E402
    DELIVERY_DATE_COL,
    SLOT_COL,
    market_tz,
    slot_frame,
)
from src.common.schema import ColumnRole, ColumnSpec, FeatureSchema  # noqa: E402
from src.common.selection import open_superset, resolve_selection  # noqa: E402
from src.config.loader import load_config  # noqa: E402
from src.config.models import PipelineConfig  # noqa: E402
from src.features.main import load_raw_data  # noqa: E402
from src.training.comparison import compare_frames  # noqa: E402
from src.training.fitting import fit_model  # noqa: E402
from src.training.horizon import (  # noqa: E402
    HORIZON_STEP_COL,
    long_predictions,
    stack_shared,
    stack_shared_features,
    unstack_shared,
)
from src.training.loader import build_horizon_bundle, load_model  # noqa: E402
from src.training.main import _fit_inputs, _wrap_transformed  # noqa: E402
from src.training.target_transform import build_price_scaler  # noqa: E402

MODULE_LOGGER_NAME = "scripts.forecast_feature_value"
logger = logging.getLogger(MODULE_LOGGER_NAME)

#: Process-local family of the oracle columns.
FAMILY = "experiment.forecast"
#: Keys of one forecast in the long multi-step predictions frame.
_KEYS = ["origin_timestamp", "horizon_step"]
_LOAD = "load_mw"
_RESIDUAL = "residual_load_mw"
_SHARE = "res_share"
#: Trailing window and gap (hours) of ``residual_dev``'s reference mean.
_DEV_WINDOW = 168
_DEV_GAP = 48


def build_parser() -> argparse.ArgumentParser:
    """Command-line interface."""
    parser = argparse.ArgumentParser(
        prog="forecast_feature_value",
        description="Retrain a shared model with a perfect/noisy forecast feature.",
    )
    parser.add_argument("--config", type=Path, required=True, help="Base config.")
    parser.add_argument(
        "--arms", nargs="+", default=None, help="Arms to run (default: all)."
    )
    parser.add_argument(
        "--noise",
        type=float,
        nargs="+",
        default=[1.0, 2.0, 4.0],
        help="MAPE levels (%%) of the noisy load arms.",
    )
    parser.add_argument(
        "--residual-noise",
        type=float,
        nargs="+",
        default=[250.0, 500.0, 1000.0],
        help="Mean absolute errors (MW) of the noisy residual_dev arms.",
    )
    parser.add_argument(
        "--phi", type=float, default=0.95, help="Hourly AR(1) coefficient."
    )
    parser.add_argument("--seed", type=int, default=0, help="Noise seed.")
    parser.add_argument("--out", type=Path, default=None, help="Optional CSV.")
    return parser


def ar1_noise(n: int, mean_abs: float, phi: float, seed: int) -> np.ndarray:
    """Stationary AR(1) Gaussian noise with mean absolute value ``mean_abs``.

    Args:
        n: Length.
        mean_abs: Target mean absolute error.
        phi: AR coefficient (``0 <= phi < 1``).
        seed: RNG seed.

    Returns:
        ``(n,)`` errors.
    """
    rng = np.random.default_rng(seed)
    sigma = mean_abs / np.sqrt(2 / np.pi)  # E|N(0, s)| = s * sqrt(2/pi)
    shocks = rng.normal(0.0, sigma * np.sqrt(1 - phi**2), size=n)
    errors = np.empty(n)
    errors[0] = rng.normal(0.0, sigma)
    for t in range(1, n):
        errors[t] = phi * errors[t - 1] + shocks[t]
    return errors


def oracle_frame(cfg: PipelineConfig) -> pd.DataFrame:
    """Actual load and residual load per (delivery_date, slot)."""
    raw = load_raw_data(str(Path(cfg.data.raw_path) / "entsoe_prices.csv"))
    raw[_RESIDUAL] = raw[_LOAD] - raw["wind_mw"] - raw["solar_mw"]
    raw[_SHARE] = (raw["wind_mw"] + raw["solar_mw"]) / raw[_LOAD]
    slots = slot_frame(
        raw[["timestamp", _LOAD, _RESIDUAL, _SHARE]],
        market_tz(cfg.data.entsoe.bidding_zone),
    )
    return slots[[DELIVERY_DATE_COL, SLOT_COL, _LOAD, _RESIDUAL, _SHARE]]


def _deviation(series: pd.Series) -> pd.Series:
    """``series`` minus its trailing mean, known 48 hours before each hour."""
    reference = series.rolling(_DEV_WINDOW, min_periods=_DEV_WINDOW // 2).mean()
    return series - reference.shift(_DEV_GAP)


def arm_columns(
    oracle: pd.DataFrame,
    noise: Sequence[float],
    residual_noise: Sequence[float],
    phi: float,
    seed: int,
) -> dict[str, pd.Series]:
    """``{arm: oracle column}`` aligned with ``oracle``'s rows (24 slots a day)."""
    n = len(oracle)
    columns = {
        "load": oracle[_LOAD],
        "residual": oracle[_RESIDUAL],
        "res_share": oracle[_SHARE],
        "residual_dev": _deviation(oracle[_RESIDUAL]),
        "load_dev": _deviation(oracle[_LOAD]),
    }
    for k, mape in enumerate(noise):
        errors = ar1_noise(n, mape / 100, phi, seed + k)
        columns[f"load_n{mape:g}"] = oracle[_LOAD] * (1 + errors)
    for k, mw in enumerate(residual_noise):
        errors = ar1_noise(n, mw, phi, seed + 100 + k)
        # The reference mean is from the past (actuals): only the target hour
        # carries the forecast error.
        columns[f"residual_dev_n{mw:g}"] = columns["residual_dev"] + errors
    return columns


def _spec(name: str, source: str) -> ColumnSpec:
    return ColumnSpec(
        name=name,
        role=ColumnRole.FEATURE,
        family=FAMILY,
        alignment="target",
        derived_from=[source],
        description=f"experiment: {source} at the target hour",
    )


def train_and_score(
    cfg: PipelineConfig,
    frame: pd.DataFrame,
    feature_cols: list[str],
    schema: FeatureSchema,
) -> tuple[pd.DataFrame, int]:
    """Train the config's shared model on ``feature_cols``; test predictions.

    Returns:
        The long test predictions and the best iteration.
    """
    bundle = build_horizon_bundle(frame, feature_cols, schema, cfg)
    train, val, test = bundle.parts
    X_tr, y_tr = stack_shared(train.X_steps, train.Y)
    X_va, y_va = stack_shared(val.X_steps, val.Y)
    names = [*bundle.feature_cols, HORIZON_STEP_COL]
    model, fit_options = load_model(cfg.model)
    scaler = build_price_scaler(cfg, names, bundle.subset_schema)
    fit = fit_model(
        model,
        *_fit_inputs(scaler, X_tr, y_tr, X_va, y_va),
        fit_options,
        feature_names=names,
    )
    model = _wrap_transformed(model, scaler)
    X_te = stack_shared_features(test.X_steps)
    Y_pred = unstack_shared(model.predict(X_te[names]), len(test), bundle.horizon)
    return long_predictions(test, bundle.layout, Y_pred), int(fit.best_iteration or 0)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the arms and print the comparison table."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    cfg = load_config(str(args.config))
    if cfg.temporal.strategy != "shared":
        raise SystemExit(f"needs a shared config, got {cfg.temporal.strategy!r}")
    families.FAMILIES[FAMILY] = families.FamilySpec(
        "forecastable", "experiment: an oracle day-ahead forecast"
    )

    frame, full_schema = open_superset(cfg)
    base_cols = resolve_selection(full_schema, cfg.features.select)
    base_schema = full_schema.subset(base_cols)
    oracle = oracle_frame(cfg)
    extra = arm_columns(oracle, args.noise, args.residual_noise, args.phi, args.seed)
    arms = args.arms or ["base", *extra]
    unknown = sorted(set(arms) - {"base", *extra})
    if unknown:
        raise SystemExit(f"unknown arms {unknown}; known: base, {sorted(extra)}")

    keyed = oracle[[DELIVERY_DATE_COL, SLOT_COL]].copy()
    for arm in arms:
        if arm != "base":
            keyed[f"oracle_{arm}"] = extra[arm].to_numpy()
    frame = frame.merge(keyed, on=[DELIVERY_DATE_COL, SLOT_COL], how="left")
    for column in keyed.columns.drop([DELIVERY_DATE_COL, SLOT_COL]):
        missing = 100 * frame[column].isna().mean()
        logger.info("%s: %.2f %% of superset rows missing", column, missing)

    results: dict[str, pd.DataFrame] = {}
    best: dict[str, int] = {}
    for arm in arms:
        started = time.monotonic()
        if arm == "base":
            cols, schema = base_cols, base_schema
        else:
            name = f"oracle_{arm}"
            source = _LOAD if arm.startswith("load") else _RESIDUAL
            cols = [*base_cols, name]
            schema = FeatureSchema(
                columns={**base_schema.columns, name: _spec(name, source)}
            )
        predictions, best[arm] = train_and_score(cfg, frame, cols, schema)
        results[arm] = predictions.set_index(_KEYS).sort_index()
        logger.info(
            "arm %s: %d test forecasts, MAE %.4f (%.0f s)",
            arm,
            len(predictions),
            float(np.mean(np.abs(predictions["y_pred"] - predictions["y_true"]))),
            time.monotonic() - started,
        )

    common = None
    for scored in results.values():
        common = scored.index if common is None else common.intersection(scored.index)
    assert common is not None
    reference = results.get("base")
    rows = []
    for arm, scored in results.items():
        part = scored.loc[common].reset_index()
        row = {
            "arm": arm,
            "n_scored": len(scored),
            "mae": float(np.mean(np.abs(part["y_pred"] - part["y_true"]))),
            "best_iteration": best[arm],
        }
        if reference is not None and arm != "base":
            base_part = reference.loc[common].reset_index()
            base_mae = float(np.mean(np.abs(base_part["y_pred"] - base_part["y_true"])))
            row["delta_mae"] = row["mae"] - base_mae
            row["delta_pct"] = 100 * row["delta_mae"] / base_mae
            comparison = compare_frames(part, base_part, loss="abs", mode="trajectory")
            row["dm_stat"] = comparison.result.statistic
            row["dm_p"] = comparison.result.p_value
        rows.append(row)
    table = pd.DataFrame(rows)
    n_days = common.get_level_values("origin_timestamp").nunique()
    sys.stdout.write(
        f"\n{args.config}: {len(common)} common test forecasts ({n_days} origins)\n\n"
        + table.to_string(index=False, float_format="%.4g")
        + "\n"
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.out, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
