r"""scripts/forecast_feature_value.py — value of day-ahead forecast features.

Usage (from the repository root, venv active; no MLflow needed)::

    python scripts/forecast_feature_value.py \
        --config configs/series_f/exp_029_z_and_residual_relative.yaml \
        --out data/experiments/series_h.csv

What a day-ahead *forecast* feature adds to a trained model (plan
``docs/stage5_ws4_forecast_endpoint_plan.md`` §11): the config's ``shared``
model is retrained with extra **target-aligned** columns — values for the
target hour of each step, as a day-ahead forecast gives them — and scored on
the test split against the same model retrained without them.

Arms (``--arms``, default all):

- ``base``: the config's features.

Oracles (actuals at the target hour: upper bounds):

- ``load``: the *actual* load (a perfect load forecast).
- ``load_n{p}``: the actual load with relative AR(1) noise whose mean absolute
  percentage error is ``p`` % (``--noise``, default 1, 2, 4): how fast the
  value decays with forecast error. AR(1) with ``phi = --phi`` per hour gives
  errors that persist over hours, as real forecast errors do; real errors are
  also biased and regime-dependent, so this is a sensitivity sweep, not a
  forecast model.
- ``residual``: the actual residual load (load − wind − solar).
- ``res_share``: (wind + solar) / load (scale-free).
- ``residual_dev``: the residual load minus its mean over the 168 hours ending
  48 hours before it (known at the origin), so the level drift of the
  residual load (solar build-out) does not shift the feature.
- ``load_dev``: the same deviation for the load.
- ``residual_dev_n{mw}``: ``residual_dev`` with AR(1) noise of mean absolute
  error ``mw`` MW (``--residual-noise``, default 250, 500, 1000).
- ``weather_oracle``: the *observed* weather (archive cache) at the target
  hour, averaged over the locations: 100 m wind, its cube, shortwave
  radiation, temperature. Perfect weather.

Real forecasts (Open-Meteo Previous Runs, model ``jma_gsm`` pinned,
``{variable}_previous_day2`` = the value predicted 48 h before the hour, so
every hour of the delivery day was forecast before the 12:00 D−1 origin; JMA
is the one model archived back to 2016):

- ``jma``: per location temperature, cloud cover, precipitation, 10 m wind,
  its cube, and a solar proxy (clear-sky irradiance from the sun position ×
  a cloud-cover factor, Haurwitz × Kasten–Czeplak).
- ``jma_agg``: location means of 10 m wind, its cube, the solar proxy and the
  temperature.
- ``jma_implied``: ``jma_agg`` plus an implied generation forecast: the mean
  wind cube and solar proxy times a trailing **capacity factor** (observed
  wind / solar MW over the same JMA proxy, summed over the 672 hours ending
  48 hours before the target hour, so known at the origin; using past
  *forecasts* in the denominator also absorbs JMA's bias). Columns: implied
  wind and solar MW, both capacity factors, and an implied residual-load
  deviation (the load one week earlier minus the implied wind and solar,
  minus the residual load's trailing mean as in ``residual_dev``).
- ``jma_all_implied``: ``jma`` plus the implied columns.
- ``jma_all_pc``: as ``jma_all_implied``, but the implied wind is a generic
  turbine power curve (10 m wind in km/h → m/s, × (100/10)^0.2 shear to hub
  height; cut-in 3, rated 12, cut-out 25 m/s), location mean, × its trailing
  capacity factor.
- ``jma_all_nnls``: the implied wind is a non-negative least-squares fit of
  national wind MW on the four locations' power-curve outputs, refitted per
  delivery day D over the 672 hours ending at the start of D−2 (known at the
  origin): where the fleet is, learnt from the data.

ENTSO-E day-ahead total load forecast (6.1.B), backfilled from the
Transparency Platform archive (cached under ``--load-forecast-cache``; the
archive keeps the latest version, assumed known by the ~10:00 D−1 deadline):

- ``load_fc``: the forecast at the target hour, raw and as a deviation from
  the actual load's trailing mean (as ``load_dev``).
- ``jma_all_lf``: ``jma_all_implied`` + ``load_fc``'s columns, and the
  implied residual uses the load forecast instead of last week's load.
- ``jma_all_best``: ``jma_all_lf`` with the ``jma_all_nnls`` wind.

The JMA download is cached under ``--jma-cache``; short gaps (≤ 6 h) are
interpolated, longer ones stay NaN (an origin with a NaN feature is not
scored).

Every arm trains in-process with the config's model, target transform and
early stopping (``training.fitting.fit_model``), logs nothing to MLflow and
writes nothing but the JMA cache and ``--out``. Arms are compared on the
(origin, step) keys all of them can score; each arm is DM-tested against
``--reference`` (default ``base``; trajectory mode, absolute loss).

The formulas (clear-sky irradiance, solar proxy, capacity factor) are the
pipeline's (``src.features.forecast``); the ``forecast.*`` leaves reproduce the
``jma_all_lf`` arm exactly (EXP-033).

Columns are normalised to the superset's 24 slots per day
(``common.clock.slot_frame``). Their family is registered for this process
only (``experiment.forecast``, availability ``forecastable``); the registry
in ``common/families.py`` is not changed.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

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
from src.features.forecast import (  # noqa: E402
    capacity_factor as _capacity_factor,
)
from src.features.forecast import (  # noqa: E402
    solar_proxy,
)
from src.features.main import load_raw_data  # noqa: E402
from src.ingestion.weather.cache import load_weather_cache  # noqa: E402
from src.ingestion.weather.locations import LOCATION_COORDS  # noqa: E402
from src.ingestion.weather.openmeteo import (  # noqa: E402
    get_json_with_retries,
    parse_hourly_response,
)
from src.modeling.bundle import build_horizon_bundle  # noqa: E402
from src.modeling.comparison import compare_frames  # noqa: E402
from src.modeling.horizon import (  # noqa: E402
    HORIZON_STEP_COL,
    long_predictions,
    stack_shared,
    stack_shared_features,
    unstack_shared,
)
from src.training.fitting import fit_model  # noqa: E402
from src.training.loader import load_model  # noqa: E402
from src.training.main import fit_inputs, wrap_transformed  # noqa: E402
from src.training.target_transform import build_price_scaler  # noqa: E402

MODULE_LOGGER_NAME = "scripts.forecast_feature_value"
logger = logging.getLogger(MODULE_LOGGER_NAME)

#: Process-local family of the experiment columns.
FAMILY = "experiment.forecast"
#: Keys of one forecast in the long multi-step predictions frame.
_KEYS = ["origin_timestamp", "horizon_step"]
_SLOT_KEYS = [DELIVERY_DATE_COL, SLOT_COL]
_LOAD = "load_mw"
_RESIDUAL = "residual_load_mw"
_SHARE = "res_share"
#: Trailing window and gap (hours) of the ``*_dev`` reference mean.
_DEV_WINDOW = 168
_DEV_GAP = 48

PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
JMA_MODEL = "jma_gsm"
#: Lead of the Previous Runs values: every hour of D was forecast before 12:00 D−1.
JMA_LEAD_DAYS = 2
JMA_VARIABLES = ["temperature_2m", "cloud_cover", "precipitation", "wind_speed_10m"]
#: Longest gap (hours) of a JMA series filled by interpolation.
_MAX_FILL_HOURS = 6
#: Trailing window (hours) of the implied-generation capacity factors.
_CF_WINDOW = 672
#: Hours between a target hour and the end of the capacity-factor window.
_CF_GAP = 48
#: Generic turbine power curve (m/s) and the 10 m → hub-height shear factor.
_CUT_IN, _RATED, _CUT_OUT = 3.0, 12.0, 25.0
_SHEAR = (100 / 10) ** 0.2
_KMH_PER_MS = 3.6
_LOAD_FC = "load_forecast_mw"

#: ``{arm: {column: values}}``; every Series is aligned with the key frame.
ArmColumns = dict[str, dict[str, pd.Series]]


def build_parser() -> argparse.ArgumentParser:
    """Command-line interface."""
    parser = argparse.ArgumentParser(
        prog="forecast_feature_value",
        description="Retrain a shared model with day-ahead forecast features.",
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
    parser.add_argument(
        "--jma-cache",
        type=Path,
        default=Path("data/experiments/jma_gsm_previous_day2.parquet"),
        help="Cache of the JMA Previous Runs download.",
    )
    parser.add_argument(
        "--load-forecast-cache",
        type=Path,
        default=Path("data/experiments/entsoe_load_forecast.parquet"),
        help="Cache of the ENTSO-E day-ahead load forecast backfill.",
    )
    parser.add_argument(
        "--reference",
        default="base",
        help="Arm the others are compared with (default: base).",
    )
    parser.add_argument("--out", type=Path, default=None, help="Optional CSV.")
    return parser


# ---------------------------------------------------------------------------
# Oracles
# ---------------------------------------------------------------------------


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
    """Actual load, residual load and renewable share per (delivery_date, slot)."""
    raw = load_raw_data(str(Path(cfg.data.raw_path) / "entsoe_prices.csv"))
    raw[_RESIDUAL] = raw[_LOAD] - raw["wind_mw"] - raw["solar_mw"]
    raw[_SHARE] = (raw["wind_mw"] + raw["solar_mw"]) / raw[_LOAD]
    columns = [_LOAD, _RESIDUAL, _SHARE, "wind_mw", "solar_mw"]
    slots = slot_frame(
        raw[["timestamp", *columns]], market_tz(cfg.data.entsoe.bidding_zone)
    )
    return slots[[*_SLOT_KEYS, *columns]].reset_index(drop=True)


def _deviation(series: pd.Series) -> pd.Series:
    """``series`` minus its trailing mean, known 48 hours before each hour."""
    reference = series.rolling(_DEV_WINDOW, min_periods=_DEV_WINDOW // 2).mean()
    return series - reference.shift(_DEV_GAP)


def oracle_arms(
    oracle: pd.DataFrame,
    noise: Sequence[float],
    residual_noise: Sequence[float],
    phi: float,
    seed: int,
) -> ArmColumns:
    """The single-column oracle arms, aligned with ``oracle``'s rows."""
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
    return {arm: {f"oracle_{arm}": values} for arm, values in columns.items()}


# ---------------------------------------------------------------------------
# Weather
# ---------------------------------------------------------------------------


def download_jma(
    locations: Sequence[str], start: pd.Timestamp, end: pd.Timestamp, cache: Path
) -> pd.DataFrame:
    """JMA GSM ``previous_day2`` forecasts per location (cached).

    Returns:
        ``timestamp`` (UTC) + ``{location}__{variable}`` columns, short gaps
        interpolated.
    """
    if cache.exists():
        frame = pd.read_parquet(cache)
        logger.info("JMA forecasts from cache %s (%d rows)", cache, len(frame))
        return frame
    suffix = f"_previous_day{JMA_LEAD_DAYS}"
    requested = [f"{v}{suffix}" for v in JMA_VARIABLES]
    per_location = []
    for location in locations:
        lat, lon = LOCATION_COORDS[location]
        chunks = []
        for year in range(start.year, end.year + 1):
            chunk_start = max(start, pd.Timestamp(f"{year}-01-01"))
            chunk_end = min(end, pd.Timestamp(f"{year}-12-31"))
            payload = get_json_with_retries(
                PREVIOUS_RUNS_URL,
                {
                    "latitude": lat,
                    "longitude": lon,
                    "hourly": ",".join(requested),
                    "models": JMA_MODEL,
                    "start_date": chunk_start.date().isoformat(),
                    "end_date": chunk_end.date().isoformat(),
                    "timezone": "UTC",
                },
                location,
            )
            chunks.append(parse_hourly_response(payload, location, requested))
        data = pd.concat(chunks, ignore_index=True).set_index("timestamp")
        data.columns = [f"{location}__{c.removesuffix(suffix)}" for c in data.columns]
        per_location.append(data)
        logger.info("JMA %s: %d hours", location, len(data))
    frame = pd.concat(per_location, axis=1).sort_index()
    frame = frame.interpolate(limit=_MAX_FILL_HOURS, limit_area="inside")
    frame = frame.reset_index()
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache, index=False)
    return frame


def _aligned(keys: pd.DataFrame, hourly: pd.DataFrame, tz: str) -> pd.DataFrame:
    """An hourly UTC frame normalised to slots and aligned with ``keys``."""
    slots = slot_frame(hourly, tz).drop(columns=["timestamp", "is_dst_filled"])
    return keys.merge(slots, on=_SLOT_KEYS, how="left")


def power_curve(wind_kmh: pd.Series) -> pd.Series:
    """Normalised output (0…1) of a generic turbine for a 10 m wind in km/h."""
    v = wind_kmh / _KMH_PER_MS * _SHEAR
    ramp = (v**3 - _CUT_IN**3) / (_RATED**3 - _CUT_IN**3)
    out = ramp.clip(0, 1).where(v < _CUT_OUT, 0.0)
    return out.where(wind_kmh.notna())


def nnls_wind(observed: pd.Series, outputs: pd.DataFrame) -> pd.Series:
    """National wind MW from per-location outputs, weights refitted per day.

    The weights of delivery day ``d`` (rows ``24 d … 24 d + 23``) are fitted
    on the :data:`_CF_WINDOW` rows ending at the start of day ``d − 2``.
    """
    from scipy.optimize import nnls

    values = outputs.to_numpy(dtype=float)
    target = observed.to_numpy(dtype=float)
    fitted = np.full(len(target), np.nan)
    for day in range(len(target) // 24):
        end = 24 * (day - 2)
        start = end - _CF_WINDOW
        if start < 0:
            continue
        A, y = values[start:end], target[start:end]
        ok = np.isfinite(A).all(axis=1) & np.isfinite(y)
        if ok.sum() < _CF_WINDOW // 2:
            continue
        weights, _ = nnls(A[ok], y[ok])
        rows = slice(24 * day, 24 * day + 24)
        fitted[rows] = values[rows] @ weights
    return pd.Series(fitted, index=observed.index)


def capacity_factor(observed: pd.Series, proxy: pd.Series) -> pd.Series:
    """The pipeline's capacity factor with this script's window and gap."""
    return _capacity_factor(observed, proxy, _CF_WINDOW, _CF_GAP)


def implied_columns(
    oracle: pd.DataFrame,
    wind_proxy: pd.Series,
    solar: pd.Series,
    *,
    wind_mw: pd.Series | None = None,
    load_forecast: pd.Series | None = None,
) -> dict[str, pd.Series]:
    """Implied wind/solar MW, their capacity factors and the residual deviation.

    Args:
        oracle: :func:`oracle_frame` (actual load, wind, solar), row-aligned.
        wind_proxy: Forecast wind proxy (mean cube or power curve), row-aligned.
        solar: Forecast mean solar proxy, row-aligned.
        wind_mw: An implied wind MW to use instead of proxy × capacity factor.
        load_forecast: The day-ahead load forecast; default the load one week
            earlier (known at the origin).
    """
    cf_wind = capacity_factor(oracle["wind_mw"], wind_proxy)
    cf_solar = capacity_factor(oracle["solar_mw"], solar)
    if wind_mw is None:
        wind_mw = wind_proxy * cf_wind
    solar_mw = solar * cf_solar
    load = oracle[_LOAD].shift(168) if load_forecast is None else load_forecast
    residual = load - wind_mw - solar_mw
    reference = (
        oracle[_RESIDUAL].rolling(_DEV_WINDOW, min_periods=_DEV_WINDOW // 2).mean()
    )
    return {
        "implied__wind_mw": wind_mw,
        "implied__solar_mw": solar_mw,
        "implied__cf_wind": cf_wind,
        "implied__cf_solar": cf_solar,
        "implied__residual_dev": residual - reference.shift(_DEV_GAP),
    }


def jma_arms(
    keys: pd.DataFrame,
    jma: pd.DataFrame,
    locations: Sequence[str],
    tz: str,
    oracle: pd.DataFrame,
    load_forecast: pd.Series | None = None,
) -> ArmColumns:
    """The JMA arms (``jma*``), and those with the load forecast when given."""
    timestamps = pd.DatetimeIndex(jma["timestamp"])
    hourly = pd.DataFrame({"timestamp": timestamps})
    for location in locations:
        lat, lon = LOCATION_COORDS[location]
        for variable in JMA_VARIABLES:
            hourly[f"jma_{location}__{variable}"] = jma[f"{location}__{variable}"]
        wind = jma[f"{location}__wind_speed_10m"]
        hourly[f"jma_{location}__wind_cube"] = wind**3
        hourly[f"jma_{location}__solar_proxy"] = solar_proxy(
            timestamps, jma[f"{location}__cloud_cover"], lat, lon
        )
    aligned = _aligned(keys, hourly, tz)
    per_location = [c for c in aligned.columns if c.startswith("jma_")]

    def mean_of(kind: str) -> pd.Series:
        return aligned[[f"jma_{loc}__{kind}" for loc in locations]].mean(axis=1)

    full = {c: aligned[c] for c in per_location}
    compact = {
        "jma_mean__wind_speed_10m": mean_of("wind_speed_10m"),
        "jma_mean__wind_cube": mean_of("wind_cube"),
        "jma_mean__solar_proxy": mean_of("solar_proxy"),
        "jma_mean__temperature_2m": mean_of("temperature_2m"),
    }
    wind_cube = compact["jma_mean__wind_cube"]
    solar = compact["jma_mean__solar_proxy"]
    outputs = pd.DataFrame(
        {loc: power_curve(aligned[f"jma_{loc}__wind_speed_10m"]) for loc in locations}
    )
    pc_mean = outputs.mean(axis=1)
    nnls_mw = nnls_wind(oracle["wind_mw"], outputs)
    implied = implied_columns(oracle, wind_cube, solar)
    arms: ArmColumns = {
        "jma": full,
        "jma_agg": compact,
        "jma_implied": {**compact, **implied},
        "jma_all_implied": {**full, **implied},
        "jma_all_pc": {**full, **implied_columns(oracle, pc_mean, solar)},
        "jma_all_nnls": {
            **full,
            **implied_columns(oracle, pc_mean, solar, wind_mw=nnls_mw),
        },
    }
    if load_forecast is not None:
        lf = load_forecast_columns(oracle, load_forecast)
        arms["jma_all_lf"] = {
            **full,
            **implied_columns(oracle, wind_cube, solar, load_forecast=load_forecast),
            **lf,
        }
        arms["jma_all_best"] = {
            **full,
            **implied_columns(
                oracle, pc_mean, solar, wind_mw=nnls_mw, load_forecast=load_forecast
            ),
            **lf,
        }
    return arms


def load_forecast_columns(
    oracle: pd.DataFrame, load_forecast: pd.Series
) -> dict[str, pd.Series]:
    """The load forecast at the target hour, raw and as a trailing deviation."""
    reference = oracle[_LOAD].rolling(_DEV_WINDOW, min_periods=_DEV_WINDOW // 2).mean()
    return {
        "lf__load_mw": load_forecast,
        "lf__load_dev": load_forecast - reference.shift(_DEV_GAP),
    }


def download_load_forecast_history(
    cfg: PipelineConfig, start: pd.Timestamp, end: pd.Timestamp, cache: Path
) -> pd.DataFrame:
    """The ENTSO-E day-ahead load forecast, hourly (complete hours), cached."""
    if cache.exists():
        frame = pd.read_parquet(cache)
        logger.info("Load forecast from cache %s (%d rows)", cache, len(frame))
        return frame
    from src.ingestion.entsoe import download_load_forecast

    chunks = []
    for year in range(start.year, end.year + 1):
        chunk_start = max(start, pd.Timestamp(f"{year}-01-01", tz="UTC"))
        chunk_end = min(end, pd.Timestamp(f"{year}-12-31 23:00", tz="UTC"))
        for attempt in range(1, 6):
            try:
                chunks.append(
                    download_load_forecast(cfg.data.entsoe, chunk_start, chunk_end)
                )
                break
            except ValueError as exc:  # ENTSO-E answers transient 599s
                if attempt == 5:
                    raise
                logger.warning("load forecast %d attempt %d: %s", year, attempt, exc)
                time.sleep(20)
    raw = pd.concat(chunks).sort_index()
    raw = raw[~raw.index.duplicated(keep="last")]
    # Plain hourly means: the series turned quarter-hourly in 2024, and
    # ``store.fetch.complete_hours`` infers one step per series (the median),
    # which would drop every older hourly value. The archive is complete
    # history, so completeness checks add nothing here.
    hourly = raw[_LOAD].groupby(raw.index.floor("h")).mean().rename(_LOAD_FC).to_frame()
    hourly.index.name = "timestamp"
    frame = hourly.reset_index()
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache, index=False)
    logger.info("Load forecast backfill: %d hours", len(frame))
    return frame


def weather_oracle_arm(
    cfg: PipelineConfig,
    keys: pd.DataFrame,
    locations: Sequence[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
    tz: str,
) -> ArmColumns:
    """The ``weather_oracle`` arm: observed weather at the target hour."""
    variables = ["wind_speed_100m", "shortwave_radiation", "temperature_2m"]
    frames = []
    for location in locations:
        frame = load_weather_cache(cfg.data.raw_path, location, start, end, variables)
        frames.append(frame.set_index("timestamp").add_prefix(f"{location}__"))
    observed = pd.concat(frames, axis=1)
    hourly = pd.DataFrame({"timestamp": observed.index})
    for variable in variables:
        columns = [f"{loc}__{variable}" for loc in locations]
        hourly[f"obs_mean__{variable}"] = observed[columns].mean(axis=1).to_numpy()
    wind = observed[[f"{loc}__wind_speed_100m" for loc in locations]]
    hourly["obs_mean__wind_cube"] = (wind**3).mean(axis=1).to_numpy()
    aligned = _aligned(keys, hourly, tz)
    return {
        "weather_oracle": {
            c: aligned[c] for c in aligned.columns if c.startswith("obs_mean__")
        }
    }


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def _spec(name: str) -> ColumnSpec:
    return ColumnSpec(
        name=name,
        role=ColumnRole.FEATURE,
        family=FAMILY,
        alignment="target",
        description="experiment: a value for the target hour",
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
        *fit_inputs(scaler, X_tr, y_tr, X_va, y_va),
        fit_options,
        feature_names=names,
    )
    model = wrap_transformed(model, scaler)
    X_te = stack_shared_features(test.X_steps)
    Y_pred = unstack_shared(model.predict(X_te[names]), len(test), bundle.horizon)
    return long_predictions(test, bundle.layout, Y_pred), int(fit.best_iteration or 0)


def comparison_table(
    results: dict[str, pd.DataFrame], best: dict[str, int], reference_arm: str
):
    """MAE per arm on the common keys, Δ and DM test vs ``reference_arm``."""
    common = None
    for scored in results.values():
        common = scored.index if common is None else common.intersection(scored.index)
    assert common is not None
    reference = results.get(reference_arm)
    rows = []
    for arm, scored in results.items():
        part = scored.loc[common].reset_index()
        row: dict[str, Any] = {
            "arm": arm,
            "n_scored": len(scored),
            "mae": float(np.mean(np.abs(part["y_pred"] - part["y_true"]))),
            "best_iteration": best[arm],
        }
        if reference is not None and arm != reference_arm:
            base_part = reference.loc[common].reset_index()
            base_mae = float(np.mean(np.abs(base_part["y_pred"] - base_part["y_true"])))
            row["delta_mae"] = row["mae"] - base_mae
            row["delta_pct"] = 100 * row["delta_mae"] / base_mae
            comparison = compare_frames(part, base_part, loss="abs", mode="trajectory")
            row["dm_stat"] = comparison.result.statistic
            row["dm_p"] = comparison.result.p_value
        rows.append(row)
    return pd.DataFrame(rows), common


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
        "forecastable", "experiment: a day-ahead forecast for the target hour"
    )
    tz = market_tz(cfg.data.entsoe.bidding_zone)
    locations = list(cfg.features.weather.locations)

    frame, full_schema = open_superset(cfg)
    base_cols = resolve_selection(full_schema, cfg.features.select)
    base_schema = full_schema.subset(base_cols)
    oracle = oracle_frame(cfg)
    keys = oracle[_SLOT_KEYS]
    extra = oracle_arms(oracle, args.noise, args.residual_noise, args.phi, args.seed)
    jma_names = {
        "jma",
        "jma_agg",
        "jma_implied",
        "jma_all_implied",
        "jma_all_pc",
        "jma_all_nnls",
    }
    lf_names = {"load_fc", "jma_all_lf", "jma_all_best"}
    weather_arms = {*jma_names, *lf_names, "weather_oracle"}
    known = ["base", *extra, *sorted(weather_arms)]
    arms = args.arms or known
    unknown = sorted(set(arms) - set(known))
    if unknown:
        raise SystemExit(f"unknown arms {unknown}; known: {known}")

    start = pd.Timestamp(frame["timestamp"].min()).tz_convert("UTC")
    end = pd.Timestamp(frame["timestamp"].max()).tz_convert("UTC")
    load_forecast = None
    if lf_names & set(arms):
        history = download_load_forecast_history(
            cfg, start, end, args.load_forecast_cache
        )
        lf_aligned = _aligned(keys, history[["timestamp", _LOAD_FC]], tz)
        load_forecast = lf_aligned[_LOAD_FC]
        extra["load_fc"] = load_forecast_columns(oracle, load_forecast)
        both = pd.DataFrame({"fc": load_forecast, "actual": oracle[_LOAD]}).dropna()
        logger.info(
            "Load forecast vs actual: MAPE %.2f %%, bias %.0f MW, %d hours",
            100 * float(((both["fc"] - both["actual"]).abs() / both["actual"]).mean()),
            float((both["fc"] - both["actual"]).mean()),
            len(both),
        )
    if (jma_names | lf_names - {"load_fc"}) & set(arms):
        jma = download_jma(
            locations,
            start.tz_localize(None).normalize(),
            end.tz_localize(None).normalize(),
            args.jma_cache,
        )
        extra.update(jma_arms(keys, jma, locations, tz, oracle, load_forecast))
    if "weather_oracle" in arms:
        extra.update(weather_oracle_arm(cfg, keys, locations, start, end, tz))

    keyed = keys.copy()
    for arm in arms:
        for column, values in extra.get(arm, {}).items():
            # Arms share column names with different values (e.g. the implied
            # wind of each mapping): one frame column per arm and name.
            keyed[f"{arm}__{column}"] = values.to_numpy()
    frame = frame.merge(keyed, on=_SLOT_KEYS, how="left")
    for column in keyed.columns.drop(_SLOT_KEYS):
        missing = 100 * frame[column].isna().mean()
        logger.info("%s: %.2f %% of superset rows missing", column, missing)

    results: dict[str, pd.DataFrame] = {}
    best: dict[str, int] = {}
    for arm in arms:
        started = time.monotonic()
        added = [f"{arm}__{column}" for column in extra.get(arm, {})]
        cols = [*base_cols, *added]
        schema = FeatureSchema(
            columns={**base_schema.columns, **{c: _spec(c) for c in added}}
        )
        predictions, best[arm] = train_and_score(cfg, frame, cols, schema)
        results[arm] = predictions.set_index(_KEYS).sort_index()
        logger.info(
            "arm %s (+%d columns): %d test forecasts, MAE %.4f (%.0f s)",
            arm,
            len(added),
            len(predictions),
            float(np.mean(np.abs(predictions["y_pred"] - predictions["y_true"]))),
            time.monotonic() - started,
        )

    table, common = comparison_table(results, best, args.reference)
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
