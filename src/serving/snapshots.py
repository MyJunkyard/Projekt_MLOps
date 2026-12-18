"""serving/snapshots.py — The input snapshot of one forecast and its files.

An :class:`InputSnapshot` holds every raw value the features of delivery day
``D`` may read: the hourly price, load, generation and flow series and the
weather per location, from ``D``'s feature lookback up to each series'
nominal cutoff (``serving.coverage``), plus the forecasts *for* ``D`` of the
``features.forecast`` leaves. The builders are in ``serving.inputs``.

Snapshots are written to
``serving.forecast.inputs_dir/{builder}/{model_type}/{D}.parquet`` (series as
columns, weather as ``{location}__{variable}``): one per model type, because
the window and the cutoffs follow the model's own run config. The forecasts go to
``{D}.forecasts.parquet`` (``forecast:{location}__{variable}``,
``forecast:load_mw``), plus ``{D}.json`` (the metadata): the record of what
each forecast was made from.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from src.common.atomic import write_parquet_atomic, write_text_atomic
from src.common.columns import TIMESTAMP_COL
from src.common.forecast_inputs import ForecastInputs
from src.common.weather_names import parse_weather_feature_name, weather_feature_name
from src.config.models import LOAD_COLUMN
from src.features.forecast import FORECAST_SERIES_PREFIX, forecast_series

MODULE_LOGGER_NAME = "src.serving.snapshots"
logger = logging.getLogger(MODULE_LOGGER_NAME)

Builder = Literal["live", "archive"]


@dataclass
class InputSnapshot:
    """The raw inputs of one forecast.

    Attributes:
        delivery_date: Delivery day ``D`` (tz-naive midnight).
        builder: ``live`` or ``archive``.
        raw: Hourly frame on a complete UTC grid from the window start to
            23:00 local of ``D - 1``: ``timestamp``, the price and the raw
            external columns (NaN after each cutoff and where unknown).
        weather: Per location, ``timestamp`` + the weather variables.
        meta: Decision time, sources, window and cutoffs (JSON-serialisable).
        forecasts: The forecasts for ``D`` of the ``forecast.*`` leaves (from
            the window start to the end of ``D``).
    """

    delivery_date: pd.Timestamp
    builder: Builder
    raw: pd.DataFrame
    weather: dict[str, pd.DataFrame] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)
    forecasts: ForecastInputs = field(default_factory=ForecastInputs)

    def series(self, name: str) -> pd.Series:
        """One raw, weather or forecast (``forecast:…``) series by UTC hour."""
        if name.startswith(FORECAST_SERIES_PREFIX):
            return _forecast_series(self.forecasts, name)
        if name in self.raw.columns:
            return self.raw.set_index(TIMESTAMP_COL)[name]
        location, variable = parse_weather_feature_name(name)
        frame = self.weather.get(location)
        if frame is None or variable not in frame.columns:
            return pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))
        return frame.set_index(TIMESTAMP_COL)[variable]


_EMPTY = pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))


def _forecast_series(forecasts: ForecastInputs, name: str) -> pd.Series:
    """A ``forecast:…`` series of the snapshot's forecasts by UTC hour."""
    bare = name.removeprefix(FORECAST_SERIES_PREFIX)
    if bare == LOAD_COLUMN:
        load = forecasts.load
        return _EMPTY if load is None else load.set_index(TIMESTAMP_COL)[LOAD_COLUMN]
    location, variable = parse_weather_feature_name(bare)
    frame = forecasts.weather.get(location)
    if frame is None or variable not in frame.columns:
        return _EMPTY
    return frame.set_index(TIMESTAMP_COL)[variable]


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def snapshot_paths(
    inputs_dir: str | Path,
    builder: str,
    model_type: str,
    delivery_date: pd.Timestamp,
) -> tuple[Path, Path]:
    """``(parquet, json)`` paths of a model type's snapshot."""
    stem = pd.Timestamp(delivery_date).date().isoformat()
    directory = Path(inputs_dir) / builder / model_type
    return directory / f"{stem}.parquet", directory / f"{stem}.json"


def _forecasts_path(parquet: Path) -> Path:
    """The forecasts' parquet next to a snapshot's parquet."""
    return parquet.with_suffix(".forecasts.parquet")


def _forecasts_frame(forecasts: ForecastInputs) -> pd.DataFrame | None:
    """The forecasts as one wide frame (``forecast:…`` columns), or ``None``."""
    parts = []
    for location, frame in forecasts.weather.items():
        parts.append(
            frame.set_index(TIMESTAMP_COL).rename(
                columns=lambda c, loc=location: forecast_series(
                    weather_feature_name(c, loc)
                )
            )
        )
    if forecasts.load is not None:
        parts.append(
            forecasts.load.set_index(TIMESTAMP_COL).rename(
                columns={LOAD_COLUMN: forecast_series(LOAD_COLUMN)}
            )
        )
    if not parts:
        return None
    return pd.concat(parts, axis=1).sort_index().reset_index()


def _read_forecasts(path: Path) -> ForecastInputs:
    """Inverse of :func:`_forecasts_frame`."""
    if not path.exists():
        return ForecastInputs()
    frame = pd.read_parquet(path)
    stamps = pd.to_datetime(frame[TIMESTAMP_COL], utc=True)
    frame[TIMESTAMP_COL] = stamps.dt.as_unit("ns")
    weather: dict[str, list[str]] = {}
    load = None
    for column in frame.columns.drop(TIMESTAMP_COL):
        bare = column.removeprefix(FORECAST_SERIES_PREFIX)
        if bare == LOAD_COLUMN:
            load = frame[[TIMESTAMP_COL, column]].rename(columns={column: LOAD_COLUMN})
        else:
            weather.setdefault(parse_weather_feature_name(bare)[0], []).append(column)
    return ForecastInputs(
        weather={
            location: frame[[TIMESTAMP_COL, *columns]].rename(
                columns=lambda c: (
                    c
                    if c == TIMESTAMP_COL
                    else parse_weather_feature_name(
                        c.removeprefix(FORECAST_SERIES_PREFIX)
                    )[1]
                )
            )
            for location, columns in weather.items()
        },
        load=load,
    )


def save_snapshot(
    snapshot: InputSnapshot, inputs_dir: str | Path, model_type: str
) -> Path:
    """Write the snapshot (parquet + JSON metadata), replacing an older one.

    Args:
        snapshot: The snapshot.
        inputs_dir: ``serving.forecast.inputs_dir``.
        model_type: The registered model it was built for.

    Returns:
        The parquet path.
    """
    parquet, meta = snapshot_paths(
        inputs_dir, snapshot.builder, model_type, snapshot.delivery_date
    )
    parquet.parent.mkdir(parents=True, exist_ok=True)
    frame = snapshot.raw.set_index(TIMESTAMP_COL)
    for location, weather in snapshot.weather.items():
        renamed = weather.set_index(TIMESTAMP_COL).rename(
            columns=lambda c, loc=location: weather_feature_name(c, loc)
        )
        frame = frame.join(renamed, how="outer")
    write_parquet_atomic(frame.reset_index(), parquet, index=False)
    forecasts = _forecasts_frame(snapshot.forecasts)
    forecasts_path = _forecasts_path(parquet)
    if forecasts is not None:
        write_parquet_atomic(forecasts, forecasts_path, index=False)
    elif forecasts_path.exists():
        forecasts_path.unlink()
    write_text_atomic(json.dumps(snapshot.meta, indent=2), meta)
    logger.info("Saved %s input snapshot: %s", snapshot.builder, parquet)
    return parquet


def load_snapshot(
    inputs_dir: str | Path,
    builder: str,
    model_type: str,
    delivery_date: pd.Timestamp,
) -> InputSnapshot:
    """Read a snapshot written by :func:`save_snapshot`.

    Args:
        inputs_dir: ``serving.forecast.inputs_dir``.
        builder: ``live`` or ``archive``.
        model_type: The registered model it was built for.
        delivery_date: Delivery day ``D``.

    Returns:
        The snapshot.

    Raises:
        FileNotFoundError: If the snapshot does not exist.
    """
    parquet, meta = snapshot_paths(inputs_dir, builder, model_type, delivery_date)
    if not parquet.exists():
        day = pd.Timestamp(delivery_date).date()
        raise FileNotFoundError(
            f"no {builder} input snapshot of {model_type} for {day} ({parquet}) — "
            f"build it with `python -m src forecast --date {day} "
            f"--model-type {model_type}`"
        )
    frame = pd.read_parquet(parquet)
    stamps = pd.to_datetime(frame[TIMESTAMP_COL], utc=True)
    frame[TIMESTAMP_COL] = stamps.dt.as_unit("ns")
    weather_cols: dict[str, list[str]] = {}
    raw_cols = [TIMESTAMP_COL]
    for column in frame.columns.drop(TIMESTAMP_COL):
        try:
            location, _ = parse_weather_feature_name(column)
        except ValueError:
            raw_cols.append(column)
        else:
            weather_cols.setdefault(location, []).append(column)
    weather = {
        location: frame[[TIMESTAMP_COL, *columns]].rename(
            columns=lambda c: (
                c if c == TIMESTAMP_COL else parse_weather_feature_name(c)[1]
            )
        )
        for location, columns in weather_cols.items()
    }
    return InputSnapshot(
        delivery_date=pd.Timestamp(delivery_date).normalize(),
        builder=builder,  # type: ignore[arg-type]
        raw=frame[raw_cols],
        weather=weather,
        meta=json.loads(meta.read_text(encoding="utf-8")),
        forecasts=_read_forecasts(_forecasts_path(parquet)),
    )
