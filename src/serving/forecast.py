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
   ``MissingInputsError``. A sequence model also needs a snapshot window that
   reaches back over its encoder (``serving.coverage.snapshot_start``).
3. **Features** — :func:`forecast_day` appends the (unknown) hours of ``D``
   and rebuilds the features with ``features.build.build_features`` and the
   **run's logged config**, then assembles the single origin ``D`` with
   ``modeling.horizon.assemble_grid``: the same code that built the training
   and evaluation data. For a sequence model the stale shift applies to the
   rows of ``D`` only; the encoder rows before ``D`` keep the nominal lags,
   since each was known at its own, earlier origin.
4. **Model** — ``modeling.horizon.predict_origins`` (``shared``, ``direct``),
   a row-wise ``predict`` (``single_step``) or, for ``native`` sequence
   models, one sample from ``modeling.sequence.origin_samples``. The encoder
   is checked first (:func:`check_encoder`). Target transforms are inside the
   logged model.
5. **Market hours** — the pipeline's 24 normalised slots per day become the
   day's real hours: 23 on the spring DST day (the interpolated slot is
   dropped), 25 in autumn (the slot-2 value for both 02:00 hours, the
   mean-of-two-hours target the model was trained on).
6. **Log** — the points with their provenance are written as a new file under
   ``serving.forecast.log_dir/{D}/{model_type}/`` (append-only;
   :func:`read_forecast_log` keeps the newest per model version and input
   builder).

Served: hourly resolution, strategies ``single_step``, ``shared``, ``direct``
and ``native``. TODO: Stage 5 - the daily/weekly resolutions.
"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from src.common.atomic import write_parquet_atomic
from src.common.clock import (
    ONE_DAY,
    ONE_HOUR,
    SLOTS_PER_DAY,
    day_start_utc,
    delivery_dates,
    market_tz,
    origin_utc,
    slots,
)
from src.common.columns import DELIVERY_DATE_COL, SLOT_COL, TIMESTAMP_COL
from src.common.logsetup import setup_logging
from src.config import load_config
from src.config.models import PipelineConfig, SplitConfig
from src.features.build import build_features
from src.modeling.bundle import target_publication_lag
from src.modeling.horizon import StepLayout, assemble_grid, predict_origins, step_layout
from src.modeling.sequence import origin_samples
from src.serving.coverage import (
    WEATHER_LEAF,
    Coverage,
    MissingInputsError,
    check_coverage,
    required_series,
    snapshot_start,
)
from src.serving.inputs import build_archive_snapshot, build_live_snapshot
from src.serving.registry import ServedModel, load_served_model
from src.serving.snapshots import InputSnapshot, save_snapshot
from src.store import InformationStore
from src.store.fetch import fetch_groups, run_fetch

MODULE_LOGGER_NAME = "src.serving.forecast"
logger = logging.getLogger(MODULE_LOGGER_NAME)

InputsKind = Literal["live", "archive"]

#: Strategies the day-ahead forecast serves.
SERVED_STRATEGIES = ("single_step", "shared", "direct", "native")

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
        encoder_filled: ``{series: [UTC hours]}`` of encoder rows whose
            features were filled (sequence models; empty otherwise).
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
    encoder_filled: dict[str, list[str]] = field(default_factory=dict)
    points: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(columns=POINT_COLUMNS)
    )


def check_servable(served: ServedModel) -> None:
    """Refuse a model the day-ahead path cannot serve.

    Raises:
        UnservableModelError: For a non-hourly run or a strategy outside
            :data:`SERVED_STRATEGIES`.
    """
    resolution = served.run_cfg.temporal.resolution
    if resolution != "hourly":
        raise UnservableModelError(
            f"{served.model_type} is a {resolution} model; the day-ahead forecast "
            "serves hourly models only"
        )
    if served.strategy not in SERVED_STRATEGIES:
        raise UnservableModelError(
            f"{served.model_type} uses strategy {served.strategy!r}; the day-ahead "
            f"forecast serves {', '.join(SERVED_STRATEGIES)}"
        )


def stale_config(
    run_cfg: PipelineConfig, stale_hours: dict[str, int]
) -> PipelineConfig:
    """The run config with each stale leaf's publication lag raised by its delay.

    Feature names do not carry the lag, so the columns stay the model's; their
    values are computed at the series' last known hour.

    Args:
        run_cfg: The run's config.
        stale_hours: ``{leaf: hours}`` (``serving.coverage.Coverage``): external
            leaves by name, the weather as ``serving.coverage.WEATHER_LEAF``.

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
        pd.DatetimeIndex([snapshot.delivery_date, last_day + ONE_DAY]), tz
    )
    hours = pd.date_range(
        bounds[0],
        bounds[1] - ONE_HOUR,
        freq="h",
        tz="UTC",
        unit="ns",
        name=TIMESTAMP_COL,
    )
    blank = pd.DataFrame({TIMESTAMP_COL: hours})

    def extend(frame: pd.DataFrame) -> pd.DataFrame:
        later = blank.loc[blank[TIMESTAMP_COL] > frame[TIMESTAMP_COL].max()]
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


def check_window(
    served: ServedModel, snapshot: InputSnapshot, max_stale_hours: int
) -> None:
    """Refuse a snapshot that does not reach back over a sequence model's encoder.

    Without the encoder days' own lookback the first encoder rows would be
    NaN and then filled, giving a different forecast without an error.

    Args:
        served: The model (tabular models pass unchecked).
        snapshot: The input snapshot.
        max_stale_hours: The stale-shift bound the snapshot was built with.

    Raises:
        MissingInputsError: If the snapshot window starts too late.
    """
    if served.context_hours == 0:
        return
    needed = snapshot_start(
        served.run_cfg, snapshot.delivery_date, max_stale_hours, served.context_hours
    )
    start = snapshot.meta.get("window_start")
    if start is not None and pd.Timestamp(start) <= needed:
        return
    raise MissingInputsError(
        {
            "history": (
                f"the snapshot starts at {start}, {served.model_type} needs {needed} "
                f"(its {served.encoder_length} h encoder) — rebuild it with "
                f"`python -m src forecast --model-type {served.model_type}`"
            )
        }
    )


def check_encoder(
    served: ServedModel, frame: pd.DataFrame, delivery_date: pd.Timestamp
) -> dict[str, list[str]]:
    """Check the encoder rows of a sequence model before ``D``.

    Every encoder row must be in ``frame`` and carry its price. A gap in an
    encoder feature is filled as in training (forward, then backward within
    the sample) and reported; a feature with no value in the whole encoder is
    refused.

    Args:
        served: The sequence model.
        frame: ``build_features`` output covering the encoder and ``D``.
        delivery_date: ``D``.

    Returns:
        ``{series: [UTC hours]}``: the raw series behind the filled features
        and the encoder hours they were filled at (empty when complete).

    Raises:
        MissingInputsError: For a missing encoder row or price, or a feature
            without any value in the encoder.
    """
    day = pd.Timestamp(delivery_date).normalize()
    length = served.encoder_length
    days = -(-length // SLOTS_PER_DAY)
    dates = pd.date_range(day - days * ONE_DAY, day - ONE_DAY, freq="D")
    keys = pd.MultiIndex.from_product([dates, range(SLOTS_PER_DAY)])[-length:]
    rows = frame.set_index([DELIVERY_DATE_COL, SLOT_COL]).sort_index().reindex(keys)
    absent = int(rows[TIMESTAMP_COL].isna().sum())
    if absent:
        raise MissingInputsError(
            {
                "history": f"{absent} of the {length} encoder hours before "
                f"{day.date()} are not in the snapshot"
            }
        )
    stamps = pd.DatetimeIndex(rows[TIMESTAMP_COL])
    target_col = served.run_cfg.data.target_col
    no_price = rows[target_col].isna().to_numpy()
    if no_price.any():
        first = [ts.isoformat() for ts in stamps[no_price][:5]]
        raise MissingInputsError(
            {
                target_col: f"{int(no_price.sum())} encoder price(s) missing, "
                f"e.g. {first}"
            }
        )
    features = rows[served.base_cols]
    gaps = features.isna()
    empty = [c for c in features.columns if gaps[c].all()]
    if empty:
        why = f"feature(s) {empty[:5]} have no value in the encoder"
        raise MissingInputsError(
            dict.fromkeys(required_series(served.schema, empty), why)
            or dict.fromkeys(empty, why)
        )
    filled: dict[str, set[str]] = {}
    for column in gaps.columns[gaps.any().to_numpy()]:
        hours = {ts.isoformat() for ts in stamps[gaps[column].to_numpy()]}
        for series in required_series(served.schema, [column]) or [column]:
            filled.setdefault(series, set()).update(hours)
    report = {series: sorted(found) for series, found in sorted(filled.items())}
    if report:
        logger.warning(
            "Encoder of %s has gaps, filled as in training (series: hours): %s",
            day.date(),
            {series: len(found) for series, found in report.items()},
        )
    return report


def predict_day(
    served: ServedModel, frame: pd.DataFrame, delivery_date: pd.Timestamp
) -> tuple[np.ndarray, dict[str, list[str]]]:
    """Forecast every step of origin ``D`` from a featurised frame.

    Args:
        served: The model.
        frame: ``build_features`` output covering ``D`` (and its lead days;
            for a sequence model also the encoder rows before ``D``).
        delivery_date: ``D``.

    Returns:
        ``(H,)`` forecasts in :func:`forecast_layout` order, and the filled
        encoder hours (:func:`check_encoder`; empty for tabular models).

    Raises:
        MissingInputsError: If a model input of ``D`` is NaN, or the encoder
            is incomplete (:func:`check_encoder`).
    """
    day = pd.Timestamp(delivery_date).normalize()
    if served.strategy == "single_step":
        rows = frame[frame[DELIVERY_DATE_COL] == day].sort_values(SLOT_COL)
        X = rows[served.feature_cols]
        _missing_features(served, X)
        return np.asarray(served.model.predict(X), dtype=float), {}
    target_col = served.run_cfg.data.target_col
    layout = forecast_layout(served)
    grid = assemble_grid(
        frame,
        served.base_cols,
        served.schema,
        target_col,
        layout,
        _scoring_split(served.run_cfg, day),
    )
    position = grid.origin_dates.get_loc(day)
    X_steps = [X.iloc[[position]].reset_index(drop=True) for X in grid.X_steps]
    for X in X_steps:
        _missing_features(served, X)
    if served.strategy != "native":
        forecast = predict_origins(
            served.model, served.strategy, X_steps, served.feature_cols
        )
        return forecast[0], {}
    filled = check_encoder(served, frame, day)
    samples = origin_samples(
        frame,
        layout,
        served.base_cols,
        target_col,
        target_publication_lag(served.run_cfg),
        pd.DatetimeIndex([day]),
        X_steps,
        np.full((1, layout.horizon), np.nan),
        served.encoder_length,
    )
    with served.predict_lock:
        values = np.asarray(served.model.predict(samples), dtype=float)
    return values[0], filled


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
        bounds = day_start_utc(pd.DatetimeIndex([target, target + ONE_DAY]), tz)
        hours = pd.date_range(bounds[0], bounds[1] - ONE_HOUR, freq="h", tz="UTC")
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


def _featurise(
    run_cfg: PipelineConfig,
    raw: pd.DataFrame,
    weather: dict[str, pd.DataFrame],
    snapshot: InputSnapshot,
    tz: str,
) -> pd.DataFrame:
    """``build_features`` on the snapshot's frames with ``run_cfg``'s feature tree."""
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
    return frame


def forecast_day(
    served: ServedModel, snapshot: InputSnapshot, coverage: Coverage
) -> ForecastResult:
    """The forecast of ``snapshot.delivery_date`` by ``served``.

    The stale shift (:func:`stale_config`) gives the features of ``D``. A
    sequence model reads the rows before ``D`` too; those are built with the
    nominal lags, as evaluate saw them.

    Args:
        served: The model with its run config and schema.
        snapshot: The input snapshot (coverage already checked).
        coverage: Its coverage (the stale shift to apply).

    Returns:
        The :class:`ForecastResult`.

    Raises:
        UnservableModelError: For a model outside the served scope.
        MissingInputsError: If a model input of ``D`` is NaN, or a sequence
            model's encoder is incomplete.
    """
    check_servable(served)
    run_cfg = stale_config(served.run_cfg, coverage.stale_hours)
    tz = market_tz(run_cfg.data.entsoe.bidding_zone)
    layout = forecast_layout(served)
    day = snapshot.delivery_date
    last_day = day + int(layout.lead.max()) * ONE_DAY
    raw, weather = _with_placeholders(snapshot, tz, last_day)
    frame = _featurise(run_cfg, raw, weather, snapshot, tz)
    if served.strategy == "native" and run_cfg is not served.run_cfg:
        nominal = _featurise(served.run_cfg, raw, weather, snapshot, tz)
        frame = pd.concat(
            [
                nominal.loc[nominal[DELIVERY_DATE_COL] < day],
                frame.loc[frame[DELIVERY_DATE_COL] >= day],
            ],
            ignore_index=True,
        )
    values, encoder_filled = predict_day(served, frame, day)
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
        encoder_filled=encoder_filled,
        points=points,
    )


# ---------------------------------------------------------------------------
# Log
# ---------------------------------------------------------------------------

#: Key of one served forecast in the log (a newer one with the same key wins).
LOG_KEY = ["model_type", "model_version", "run_id", "builder"]


def append_log(result: ForecastResult, log_dir: str | Path) -> Path:
    """Write the forecast as a new file under ``{log_dir}/{D}/{model_type}/``.

    One row per point plus its provenance. The log is append-only: every call
    writes its own file (unique name, atomic rename), so concurrent forecasts
    of one day — the daily run's model types in parallel, API requests —
    never overwrite each other. :func:`read_forecast_log` returns the newest
    forecast per :data:`LOG_KEY`, so a re-run still replaces the earlier
    forecast of the same model version and input builder.

    Returns:
        The file written.
    """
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
    rows["encoder_filled"] = json.dumps(result.encoder_filled, sort_keys=True)
    created = pd.Timestamp.now(tz="UTC")
    rows["created_at"] = created
    day = result.delivery_date.date().isoformat()
    name = f"{created:%Y%m%dT%H%M%S%f}-{uuid.uuid4().hex[:8]}.parquet"
    path = write_parquet_atomic(
        rows, Path(log_dir) / day / result.model_type / name, index=False
    )
    logger.info("Forecast log: %s", path)
    return path


def read_forecast_log(log_dir: str | Path, delivery_date: pd.Timestamp) -> pd.DataFrame:
    """The logged forecasts of one delivery day, newest per :data:`LOG_KEY`.

    Reads every file :func:`append_log` wrote for the day, and the single
    ``{log_dir}/{D}.parquet`` file older versions wrote.

    Args:
        log_dir: ``serving.forecast.log_dir``.
        delivery_date: ``D``.

    Returns:
        One row per point of each kept forecast, sorted by model type and
        time; empty (no columns) when nothing was logged for ``D``.
    """
    day = pd.Timestamp(delivery_date).date().isoformat()
    root = Path(log_dir)
    files = sorted((root / day).glob("*/*.parquet"))
    legacy = root / f"{day}.parquet"
    if legacy.exists():
        files.append(legacy)
    if not files:
        return pd.DataFrame()
    frame = pd.concat([pd.read_parquet(path) for path in files], ignore_index=True)
    newest = frame.groupby(LOG_KEY, dropna=False)["created_at"].transform("max")
    kept = frame.loc[frame["created_at"] == newest]
    return kept.sort_values(["model_type", "timestamp_utc"]).reset_index(drop=True)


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
                fetch_cfg,
                store,
                fetch_groups(fetch_cfg, collect=False),
                context_hours=served.context_hours,
            )
            if summary.failed:
                logger.warning(
                    "store fetch had failed groups: %s",
                    summary.log.loc[summary.log["status"] != "ok", "group"].tolist(),
                )
        snapshot = build_live_snapshot(
            cfg, served.run_cfg, day, decision_time, store, served.context_hours
        )
    else:
        snapshot = build_archive_snapshot(
            cfg, served.run_cfg, day, served.context_hours
        )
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
    check_window(served, snapshot, forecast.max_stale_hours)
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
    return delivery_dates(pd.DatetimeIndex([current]), tz)[0] + ONE_DAY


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
    # The whole ``src`` logger tree: every package this stage calls logs
    # with the same handlers and level.
    setup_logging(cfg.logging)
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
