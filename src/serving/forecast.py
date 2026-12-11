"""serving/forecast.py — The day-ahead forecast of one delivery day.

``python -m src forecast --date D`` runs one forecast end to end; the API's
``POST /forecast`` runs steps 2–6 on a saved snapshot
(:func:`forecast_snapshot`):

1. **Inputs** — a live snapshot from the information store (after a fresh
   ``store fetch``) or an archive snapshot from the training raw store
   (``serving.inputs``), saved under ``serving.forecast.inputs_dir``.
2. **Coverage** — every raw series the model's features read is checked
   against its cutoff. A late observed leaf (an ENTSO-E actual, or the
   weather, which before the 12:00 origin always is) within
   ``serving.forecast.max_stale_hours`` is featurised with a lag raised by
   its delay (the bounded stale shift: the features are computed at its last
   known hour, nothing is invented); anything later raises
   ``MissingInputsError``.
3. **Features** — :func:`forecast_day` appends the (unknown) hours of ``D``
   and rebuilds the features with ``features.main.build_features`` and the
   **run's logged config**, then assembles the single origin ``D`` with
   ``training.horizon.assemble_grid``: the same code that built the training
   and evaluation data.
4. **Model** — ``training.horizon.predict_origins`` (``shared``, ``direct``)
   or a row-wise ``predict`` (``single_step``). Target transforms are inside
   the logged model.
5. **Market hours** — the pipeline's 24 normalised slots per day become the
   day's real hours: 23 on the spring DST day (the interpolated slot is
   dropped), 25 in autumn (the slot-2 value for both 02:00 hours, the
   mean-of-two-hours target the model was trained on).
6. **Log** — the points with their provenance are written to
   ``serving.forecast.log_dir/{D}.parquet`` (idempotent per model version and
   input builder).

Served: hourly resolution, strategies ``single_step``, ``shared`` and
``direct``. TODO: Stage 5 - sequence models (``native``: LSTM/TFT) and the
daily/weekly resolutions.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from src.common.clock import (
    DELIVERY_DATE_COL,
    SLOT_COL,
    SLOTS_PER_DAY,
    day_start_utc,
    delivery_dates,
    market_tz,
    origin_utc,
    slots,
)
from src.common.logsetup import setup_logging
from src.config import load_config
from src.config.models import PipelineConfig, SplitConfig
from src.features.main import build_features
from src.serving.inputs import (
    WEATHER_LEAF,
    Coverage,
    InputSnapshot,
    MissingInputsError,
    build_archive_snapshot,
    build_live_snapshot,
    check_coverage,
    required_series,
    save_snapshot,
)
from src.serving.registry import ServedModel, load_served_model
from src.store import InformationStore
from src.store.fetch import fetch_groups, run_fetch
from src.training.horizon import StepLayout, assemble_grid, predict_origins, step_layout

MODULE_LOGGER_NAME = "src.serving.forecast"
logger = logging.getLogger(MODULE_LOGGER_NAME)

InputsKind = Literal["live", "archive"]

#: Strategies the day-ahead forecast serves.
SERVED_STRATEGIES = ("single_step", "shared", "direct")

_ONE_HOUR = pd.Timedelta(hours=1)
_ONE_DAY = pd.Timedelta(days=1)

#: Columns of the forecast points (and of the forecast log).
POINT_COLUMNS = ["timestamp_utc", DELIVERY_DATE_COL, SLOT_COL, "price_eur_mwh"]


class UnservableModelError(ValueError):
    """The model cannot make a day-ahead forecast (strategy or resolution)."""


@dataclass(frozen=True)
class ForecastResult:
    """One served forecast.

    Attributes:
        delivery_date: The forecast's first delivery day ``D``.
        origin_utc: 12:00 local of ``D - 1``, in UTC.
        model_type: Registered-model name.
        model_version: Registered version (``None`` when loaded by run id).
        run_id: The training run.
        strategy: The run's strategy.
        builder: ``live`` or ``archive`` (the input snapshot).
        weather_source: Where the weather came from.
        decision_time: When the live inputs were taken (``None`` for archive).
        stale_hours: ``{leaf: hours}`` of the stale shift applied.
        points: :data:`POINT_COLUMNS`, one row per market hour.
    """

    delivery_date: pd.Timestamp
    origin_utc: pd.Timestamp
    model_type: str
    model_version: str | None
    run_id: str
    strategy: str
    builder: str
    weather_source: str
    decision_time: str | None
    stale_hours: dict[str, int] = field(default_factory=dict)
    points: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(columns=POINT_COLUMNS)
    )


def check_servable(served: ServedModel) -> None:
    """Refuse a model the day-ahead path cannot serve.

    Raises:
        UnservableModelError: For a non-hourly run or a strategy outside
            :data:`SERVED_STRATEGIES` (sequence models: WS5).
    """
    resolution = served.run_cfg.temporal.resolution
    if resolution != "hourly":
        raise UnservableModelError(
            f"{served.model_type} is a {resolution} model; the day-ahead forecast "
            "serves hourly models only"
        )
    if served.strategy not in SERVED_STRATEGIES:
        raise UnservableModelError(
            f"{served.model_type} uses strategy {served.strategy!r}; sequence models "
            "are not served yet (Stage 5 WS5)"
        )


def stale_config(
    run_cfg: PipelineConfig, stale_hours: dict[str, int]
) -> PipelineConfig:
    """The run config with each stale leaf's publication lag raised by its delay.

    Feature names do not carry the lag, so the columns stay the model's; their
    values are computed at the series' last known hour.

    Args:
        run_cfg: The run's config.
        stale_hours: ``{leaf: hours}`` (``serving.inputs.Coverage``): external
            leaves by name, the weather as ``serving.inputs.WEATHER_LEAF``.

    Returns:
        The adjusted config (unchanged without stale leaves).
    """
    if not stale_hours:
        return run_cfg
    features = run_cfg.features
    external = features.external
    leaves = {}
    for name, hours in stale_hours.items():
        if name == WEATHER_LEAF:
            continue
        leaf = getattr(external, name)
        leaves[name] = leaf.model_copy(
            update={"availability_lag_hours": leaf.availability_lag_hours + hours}
        )
    update: dict[str, object] = {"external": external.model_copy(update=leaves)}
    if WEATHER_LEAF in stale_hours:
        weather = features.weather
        update["weather"] = weather.model_copy(
            update={
                "availability_lag_hours": weather.availability_lag_hours
                + stale_hours[WEATHER_LEAF]
            }
        )
    return run_cfg.model_copy(update={"features": features.model_copy(update=update)})


def forecast_layout(served: ServedModel) -> StepLayout:
    """The steps of one origin: H steps (multi-step) or the 24 slots of D."""
    if served.strategy == "single_step":
        return StepLayout(
            "hourly",
            np.zeros(SLOTS_PER_DAY, dtype=np.int64),
            np.arange(SLOTS_PER_DAY, dtype=np.int64),
        )
    return step_layout("hourly", served.horizon)


def _with_placeholders(
    snapshot: InputSnapshot, tz: str, last_day: pd.Timestamp
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """The snapshot's frames extended by the unknown hours of ``D`` … ``last_day``."""
    bounds = day_start_utc(
        pd.DatetimeIndex([snapshot.delivery_date, last_day + _ONE_DAY]), tz
    )
    hours = pd.date_range(
        bounds[0],
        bounds[1] - _ONE_HOUR,
        freq="h",
        tz="UTC",
        unit="ns",
        name="timestamp",
    )
    blank = pd.DataFrame({"timestamp": hours})

    def extend(frame: pd.DataFrame) -> pd.DataFrame:
        later = blank.loc[blank["timestamp"] > frame["timestamp"].max()]
        return pd.concat([frame, later], ignore_index=True)

    return extend(snapshot.raw), {
        location: extend(frame) for location, frame in snapshot.weather.items()
    }


def _scoring_split(run_cfg: PipelineConfig, delivery_date: pd.Timestamp):
    """A resolved split that puts ``D`` and later in one split (grid validity only)."""
    day = pd.Timestamp(delivery_date).date()
    return run_cfg.data.model_copy(
        update={
            "split": SplitConfig(mode="fixed"),
            "train_end": day - timedelta(days=2),
            "val_end": day - timedelta(days=1),
            "test_end": None,
        }
    )


def _missing_features(served: ServedModel, frame: pd.DataFrame) -> None:
    """Raise when a model input is NaN (a gap inside the history).

    Raises:
        MissingInputsError: Naming the raw series behind the NaN columns.
    """
    nan_cols = [c for c in frame.columns if frame[c].isna().any()]
    if not nan_cols:
        return
    missing = {
        series: f"feature(s) {sorted(nan_cols)[:5]} have no value (gap in the history)"
        for series in required_series(served.schema, nan_cols)
    } or dict.fromkeys(nan_cols, "no value")
    raise MissingInputsError(missing)


def predict_day(
    served: ServedModel, frame: pd.DataFrame, delivery_date: pd.Timestamp
) -> np.ndarray:
    """Forecast every step of origin ``D`` from a featurised frame.

    Args:
        served: The model.
        frame: ``build_features`` output covering ``D`` (and its lead days).
        delivery_date: ``D``.

    Returns:
        ``(H,)`` forecasts in :func:`forecast_layout` order.

    Raises:
        MissingInputsError: If a model input of ``D`` is NaN.
    """
    day = pd.Timestamp(delivery_date).normalize()
    if served.strategy == "single_step":
        rows = frame[frame[DELIVERY_DATE_COL] == day].sort_values(SLOT_COL)
        X = rows[served.feature_cols]
        _missing_features(served, X)
        return np.asarray(served.model.predict(X), dtype=float)
    target_col = served.run_cfg.data.target_col
    grid = assemble_grid(
        frame,
        served.base_cols,
        served.schema,
        target_col,
        forecast_layout(served),
        _scoring_split(served.run_cfg, day),
    )
    position = grid.origin_dates.get_loc(day)
    X_steps = [X.iloc[[position]].reset_index(drop=True) for X in grid.X_steps]
    for X in X_steps:
        _missing_features(served, X)
    forecast = predict_origins(
        served.model, served.strategy, X_steps, served.feature_cols
    )
    return forecast[0]


def to_market_hours(
    delivery_date: pd.Timestamp, layout: StepLayout, values: np.ndarray, tz: str
) -> pd.DataFrame:
    """Map the forecast slots to the real hours of each delivery day.

    Args:
        delivery_date: ``D`` (step leads count from it).
        layout: Lead and slot of every step.
        values: ``(H,)`` forecasts.
        tz: Market timezone.

    Returns:
        :data:`POINT_COLUMNS`, one row per local hour: 23 on the spring DST
        day, 25 on the autumn one, 24 otherwise.
    """
    day = pd.Timestamp(delivery_date).normalize()
    by_slot = pd.DataFrame(
        {
            DELIVERY_DATE_COL: day + pd.to_timedelta(layout.lead, unit="D"),
            SLOT_COL: layout.slot.astype(np.int64),
            "price_eur_mwh": np.asarray(values, dtype=float),
        }
    )
    frames = []
    for target in pd.DatetimeIndex(by_slot[DELIVERY_DATE_COL].unique()):
        bounds = day_start_utc(pd.DatetimeIndex([target, target + _ONE_DAY]), tz)
        hours = pd.date_range(bounds[0], bounds[1] - _ONE_HOUR, freq="h", tz="UTC")
        frames.append(
            pd.DataFrame(
                {
                    "timestamp_utc": hours,
                    DELIVERY_DATE_COL: delivery_dates(hours, tz),
                    SLOT_COL: slots(hours, tz),
                }
            )
        )
    hours_frame = pd.concat(frames, ignore_index=True)
    points = hours_frame.merge(by_slot, on=[DELIVERY_DATE_COL, SLOT_COL], how="inner")
    return points[POINT_COLUMNS].sort_values("timestamp_utc").reset_index(drop=True)


def forecast_day(
    served: ServedModel, snapshot: InputSnapshot, coverage: Coverage
) -> ForecastResult:
    """The forecast of ``snapshot.delivery_date`` by ``served``.

    Args:
        served: The model with its run config and schema.
        snapshot: The input snapshot (coverage already checked).
        coverage: Its coverage (the stale shift to apply).

    Returns:
        The :class:`ForecastResult`.

    Raises:
        UnservableModelError: For a model outside the served scope.
        MissingInputsError: If a model input of ``D`` is NaN.
    """
    check_servable(served)
    run_cfg = stale_config(served.run_cfg, coverage.stale_hours)
    tz = market_tz(run_cfg.data.entsoe.bidding_zone)
    layout = forecast_layout(served)
    day = snapshot.delivery_date
    last_day = day + int(layout.lead.max()) * _ONE_DAY
    raw, weather = _with_placeholders(snapshot, tz, last_day)
    frame, _ = build_features(
        raw,
        run_cfg.features,
        run_cfg.data.target_col,
        temporal=run_cfg.temporal,
        weather=weather or None,
        drop_na=False,
        tz=tz,
        forecasts=snapshot.forecasts if run_cfg.features.forecast.enabled else None,
    )
    values = predict_day(served, frame, day)
    points = to_market_hours(day, layout, values, tz)
    logger.info(
        "Forecast %s by %s v%s (%s, %s inputs%s): %d hours, mean %.2f EUR/MWh",
        day.date(),
        served.model_type,
        served.version,
        served.strategy,
        snapshot.builder,
        f", stale {coverage.stale_hours}" if coverage.stale_hours else "",
        len(points),
        float(points["price_eur_mwh"].mean()),
    )
    return ForecastResult(
        delivery_date=day,
        origin_utc=origin_utc(pd.DatetimeIndex([day]), tz)[0],
        model_type=served.model_type,
        model_version=served.version,
        run_id=served.run_id,
        strategy=served.strategy,
        builder=snapshot.builder,
        weather_source=str(snapshot.meta.get("weather_source", "")),
        decision_time=snapshot.meta.get("decision_time"),
        stale_hours=dict(coverage.stale_hours),
        points=points,
    )


# ---------------------------------------------------------------------------
# Log
# ---------------------------------------------------------------------------

#: Key of one served forecast in the log (a re-run replaces it).
_LOG_KEY = ["model_type", "model_version", "run_id", "builder"]


def append_log(result: ForecastResult, log_dir: str | Path) -> Path:
    """Write the forecast to ``{log_dir}/{D}.parquet``.

    One row per point plus its provenance. A forecast with the same model
    version, run and input builder replaces the earlier one.

    Returns:
        The log file.
    """
    path = Path(log_dir) / f"{result.delivery_date.date().isoformat()}.parquet"
    rows = result.points.copy()
    rows["forecast_date"] = result.delivery_date
    rows["origin_utc"] = result.origin_utc
    rows["model_type"] = result.model_type
    rows["model_version"] = result.model_version or ""
    rows["run_id"] = result.run_id
    rows["strategy"] = result.strategy
    rows["builder"] = result.builder
    rows["weather_source"] = result.weather_source
    rows["decision_time"] = result.decision_time or ""
    rows["stale_hours"] = json.dumps(result.stale_hours, sort_keys=True)
    rows["created_at"] = pd.Timestamp.now(tz="UTC")
    if path.exists():
        old = pd.read_parquet(path)
        same = (old[_LOG_KEY] == rows[_LOG_KEY].iloc[0]).all(axis=1)
        rows = pd.concat([old.loc[~same], rows], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows.to_parquet(path, index=False)
    logger.info("Forecast log: %s", path)
    return path


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def run_forecast(
    cfg: PipelineConfig,
    served: ServedModel,
    delivery_date: pd.Timestamp,
    *,
    inputs: InputsKind = "live",
    fetch: bool = True,
    decision_time: pd.Timestamp | None = None,
    store: InformationStore | None = None,
) -> ForecastResult:
    """Inputs → coverage → forecast → log, for one delivery day.

    Args:
        cfg: Server config (paths, ``serving.forecast``).
        served: The model.
        delivery_date: ``D``.
        inputs: ``live`` (information store) or ``archive`` (training raw
            store).
        fetch: With live inputs, fetch the model's inputs into the store
            first (a failing request group is logged; coverage then decides).
        decision_time: Live inputs as of this time (default now, capped at
            ``D``'s origin).
        store: The information store (default ``serving.forecast.store_dir``).

    Returns:
        The :class:`ForecastResult` (also written to the log).

    Raises:
        UnservableModelError: For a model outside the served scope.
        MissingInputsError: If the inputs do not cover the model's needs.
    """
    check_servable(served)
    forecast = cfg.serving.forecast
    day = pd.Timestamp(delivery_date).normalize()
    if inputs == "live":
        store = store or InformationStore(forecast.store_dir)
        if fetch:
            # What the served model reads: its own feature tree (lookback,
            # leaves, forecast inputs), without the forecast collection.
            fetch_cfg = cfg.model_copy(
                update={
                    "features": served.run_cfg.features,
                    "temporal": served.run_cfg.temporal,
                }
            )
            summary = run_fetch(
                fetch_cfg, store, fetch_groups(fetch_cfg, collect=False)
            )
            if summary.failed:
                logger.warning(
                    "store fetch had failed groups: %s",
                    summary.log.loc[summary.log["status"] != "ok", "group"].tolist(),
                )
        snapshot = build_live_snapshot(cfg, served.run_cfg, day, decision_time, store)
    else:
        snapshot = build_archive_snapshot(cfg, served.run_cfg, day)
    save_snapshot(snapshot, forecast.inputs_dir, served.model_type)
    return forecast_snapshot(cfg, served, snapshot)


def forecast_snapshot(
    cfg: PipelineConfig, served: ServedModel, snapshot: InputSnapshot
) -> ForecastResult:
    """Coverage → forecast → log, on an input snapshot.

    Args:
        cfg: Server config (``serving.forecast``).
        served: The model.
        snapshot: The inputs of ``snapshot.delivery_date``.

    Returns:
        The :class:`ForecastResult` (also written to the log).

    Raises:
        UnservableModelError: For a model outside the served scope.
        MissingInputsError: If the inputs do not cover the model's needs.
    """
    check_servable(served)
    forecast = cfg.serving.forecast
    coverage = check_coverage(
        snapshot,
        served.run_cfg,
        required_series(served.schema, served.base_cols),
        forecast.max_stale_hours,
    )
    result = forecast_day(served, snapshot, coverage)
    append_log(result, forecast.log_dir)
    return result


def tomorrow(cfg: PipelineConfig, now: pd.Timestamp | None = None) -> pd.Timestamp:
    """The next delivery day in the market's local time."""
    tz = market_tz(cfg.data.entsoe.bidding_zone)
    current = pd.Timestamp.now(tz="UTC") if now is None else now
    return delivery_dates(pd.DatetimeIndex([current]), tz)[0] + _ONE_DAY


def main(
    delivery_date: str | None = None,
    model_type: str | None = None,
    inputs: InputsKind = "live",
    fetch: bool = True,
) -> ForecastResult:
    """``python -m src forecast``: forecast one delivery day with the champion.

    Args:
        delivery_date: ``YYYY-MM-DD`` (default: tomorrow, local).
        model_type: Registered model (default ``serving.default_model_type``).
        inputs: ``live`` or ``archive``.
        fetch: Fetch into the store before a live forecast.

    Returns:
        The :class:`ForecastResult`.
    """
    cfg = load_config()
    for package in ("src.serving", "src.store", "src.ingestion"):
        setup_logging(cfg.logging, logger_name=package)
    logger.info("Stage: forecast")
    day = pd.Timestamp(delivery_date) if delivery_date else tomorrow(cfg)
    served = load_served_model(cfg, model_type)
    result = run_forecast(cfg, served, day, inputs=inputs, fetch=fetch)
    logger.info(
        "Forecast complete: %s, %d hours, %.2f .. %.2f EUR/MWh",
        result.delivery_date.date(),
        len(result.points),
        float(result.points["price_eur_mwh"].min()),
        float(result.points["price_eur_mwh"].max()),
    )
    return result
