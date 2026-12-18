"""features/build.py — the raw hourly frame → the feature superset frame.

**Day-ahead information set.** Every superset row is one target period of
``temporal.resolution`` — an hour ``(delivery_date, slot)``, a delivery day,
or a delivery week (``features.resample.period_frame``) — and every feature of
it is computed from what is known at the period's forecast origin, 12:00
local on the day before its first delivery day (``common.clock``):

- prices up to 23:00 local of the day before (all published at the origin);
- actual load, generation, flows and weather observations up to the leaf's
  publication cutoff (``availability_lag_hours`` after the hour ends);
- the calendar of the target period itself.

Each observed series yields origin-relative features (recent values,
rolling statistics, derivatives at its last known hour) and target-relative
same-slot values of earlier periods (``features.asof``). Each feature column
records its ``alignment`` — how it moves when a later period is forecast from
an earlier origin (``modeling.horizon``). The raw external and weather
columns never reach the superset.

The feature config mirrors the feature families: each
``features.<area>.<leaf>`` declares exactly the family ``<area>.<leaf>``.

Every leaf runner reads the period frame and returns its new columns as a
:data:`ColumnBlock`; :func:`build_features` joins all blocks to the period
frame once, in run order.
"""

import logging
from typing import Any

import numpy as np
import pandas as pd

from src.common.clock import ONE_HOUR, cutoff_utc, day_start_utc
from src.common.columns import (
    DELIVERY_DATE_COL,
    DST_FILLED_COL,
    IS_IMPUTED_COL,
    SLOT_COL,
    TIMESTAMP_COL,
)
from src.common.forecast_inputs import ForecastInputs
from src.common.schema import ColumnRole, ColumnSpec, FeatureSchema
from src.common.weather_names import weather_feature_name
from src.config.models import (
    LOAD_COLUMN,
    RES_SHARE_COLUMN,
    RESIDUAL_LOAD_COLUMN,
    ExternalConfig,
    FeaturesConfig,
    TemporalConfig,
)
from src.features.asof import (
    FeatureColumns,
    derivative_features,
    hourly_series,
    normalise_columns,
    recent_features,
    relative_features,
    robust_scale_features,
    rolling_features,
    seasonal_features,
)
from src.features.calendar import (
    add_calendar_features,
    add_holiday_proximity_features,
    add_long_weekend_feature,
    holiday_dates,
)
from src.features.forecast import forecast_blocks
from src.features.naming import make_rolling_name
from src.features.resample import period_frame

MODULE_LOGGER_NAME = "src.features.build"
logger = logging.getLogger(MODULE_LOGGER_NAME)

#: New columns of one or more feature leaves: ``{name: (values, spec)}``.
#: Values are aligned with the period rows; the spec's ``dtype`` is set when
#: the block is joined to the frame.
ColumnBlock = dict[str, tuple[Any, ColumnSpec]]

#: Wall-clock column the calendar functions read.
_LOCAL_TIME_COL = "_local_time"

#: Period keys: what a runner's own working frame starts from.
_KEYS = [DELIVERY_DATE_COL, SLOT_COL]


# ---------------------------------------------------------------------------
# Column declaration
# ---------------------------------------------------------------------------


def _possible_raw_externals(external: ExternalConfig) -> set[str]:
    """Every raw external column any external leaf could produce."""
    return {
        col
        for leaf in external.leaves().values()
        for col in leaf.possible_raw_columns()
    }


def _base_specs(
    df: pd.DataFrame, target_col: str, external: ExternalConfig
) -> dict[str, ColumnSpec]:
    """Declare the non-engineered columns of the superset.

    Raw external columns are left undeclared: they only feed the external
    leaves and never reach the superset.

    Args:
        df: The raw hourly frame (before any feature block ran).
        target_col: Name of the target column.
        external: The external feature area (defines the raw vocabulary).

    Returns:
        The initial name→spec registry: ``timestamp``, ``delivery_date`` and
        ``slot`` (identifiers), the target, ``is_imputed`` (meta, when
        present) and ``is_dst_filled`` (meta).

    Raises:
        ValueError: If the frame has a column that is neither a base column
            nor a known raw external column — an ingest-contract violation
            that would otherwise reach the superset undeclared.
    """
    if TIMESTAMP_COL not in df.columns:
        raise ValueError("Raw data has no 'timestamp' column — fix the ingest output.")
    raw_externals = _possible_raw_externals(external)
    unknown = sorted(
        c
        for c in df.columns
        if c not in (TIMESTAMP_COL, target_col, IS_IMPUTED_COL)
        and c not in raw_externals
    )
    if unknown:
        raise ValueError(
            f"Raw data has unknown column(s) {unknown} — expected only "
            f"timestamp, {target_col}, is_imputed and the raw external columns "
            f"{sorted(raw_externals)}. Fix the ingest output."
        )
    declared: dict[str, ColumnSpec] = {
        TIMESTAMP_COL: ColumnSpec(
            name=TIMESTAMP_COL,
            role=ColumnRole.IDENTIFIER,
            dtype="datetime64[ns, UTC]",
            description="UTC start of the target period",
        ),
        DELIVERY_DATE_COL: ColumnSpec(
            name=DELIVERY_DATE_COL,
            role=ColumnRole.IDENTIFIER,
            dtype="datetime64[ns]",
            description="first local delivery date of the target period",
        ),
        SLOT_COL: ColumnSpec(
            name=SLOT_COL,
            role=ColumnRole.IDENTIFIER,
            dtype="int64",
            description="local hour of the target period (0 above hourly)",
        ),
        target_col: ColumnSpec(
            name=target_col, role=ColumnRole.TARGET, family="target"
        ),
    }
    if IS_IMPUTED_COL in df.columns:
        declared[IS_IMPUTED_COL] = ColumnSpec(
            name=IS_IMPUTED_COL, role=ColumnRole.META, family="meta", dtype="bool"
        )
    declared[DST_FILLED_COL] = ColumnSpec(
        name=DST_FILLED_COL,
        role=ColumnRole.META,
        family="meta",
        dtype="bool",
        description="slot interpolated on the spring DST day",
    )
    return declared


def _extend(block: ColumnBlock, new: ColumnBlock) -> None:
    """Add ``new`` to ``block``, refusing a name produced twice.

    Raises:
        ValueError: If a column of ``new`` is already in ``block``.
    """
    for name, column in new.items():
        if name in block:
            raise ValueError(f"feature column {name!r} is produced twice")
        block[name] = column


def _feature_block(
    columns: FeatureColumns,
    family: str,
    description: str,
    *,
    derived_from: list[str],
    availability_lag_hours: int = 0,
) -> ColumnBlock:
    """Declare feature columns of ``features.asof`` under ``family``.

    Args:
        columns: ``{name: (values, alignment)}``.
        family: Registered feature family of the columns.
        description: Human-readable description.
        derived_from: Source columns of the features.
        availability_lag_hours: Publication delay of the source series.

    Returns:
        The columns with their specs.
    """
    if columns:
        logger.debug("%s: added %s", family, sorted(columns))
    return {
        name: (
            values,
            ColumnSpec(
                name=name,
                role=ColumnRole.FEATURE,
                family=family,
                alignment=alignment,  # type: ignore[arg-type]
                availability_lag_hours=availability_lag_hours,
                derived_from=derived_from,
                description=description,
            ),
        )
        for name, (values, alignment) in columns.items()
    }


# ---------------------------------------------------------------------------
# Leaf runners (one per feature area, in build_features run order)
# ---------------------------------------------------------------------------


def _run_external(
    rows: pd.DataFrame,
    raw: pd.DataFrame,
    external: ExternalConfig,
    resolution: str,
    tz: str,
) -> ColumnBlock:
    """External leaves (families ``external.load|generation|cross_border``,
    ``external.residual`` and ``external.relative``).

    Every configured raw column of an enabled acquisition leaf yields recent
    values and rolling means at the leaf's publication cutoff, and its
    same-slot lags. The residual series (load − wind − solar, wind + solar
    share) get the same features at the later of the load and generation
    cutoffs. ``external.relative`` adds the deviation and z-score of every
    one of these series against its rolling window, each at its own cutoff.

    Raises:
        ValueError: If an enabled leaf's configured raw column is missing
            from the raw data (the ingest did not acquire it).
    """
    out: ColumnBlock = {}
    relative_sources: list[tuple[str, pd.Series, int]] = []
    for name, leaf in external.leaves().items():
        if not leaf.enabled:
            continue
        family = f"external.{name}"
        missing = sorted(set(leaf.raw_columns()) - set(raw.columns))
        if missing:
            raise ValueError(
                f"features.{family} is enabled but the raw data has no "
                f"{missing} — re-run `make ingest` with this leaf enabled."
            )
        lag = leaf.availability_lag_hours
        cutoffs = cutoff_utc(rows[DELIVERY_DATE_COL], tz, lag)
        logger.info("Adding %s (cutoff: %dh publication delay)", family, lag)
        for col in leaf.raw_columns():
            series = hourly_series(raw, col)
            columns: FeatureColumns = {}
            columns.update(recent_features(col, series, cutoffs, leaf.recent_hours))
            columns.update(rolling_features(col, series, cutoffs, leaf.rolling_windows))
            columns.update(
                seasonal_features(col, rows, col, leaf.seasonal, resolution, lag)
            )
            _extend(
                out,
                _feature_block(
                    columns,
                    family,
                    f"{col} as known at the origin",
                    derived_from=[col],
                    availability_lag_hours=lag,
                ),
            )
            relative_sources.append((col, series, lag))
    if external.residual.enabled:
        residual, sources = _run_residual(rows, raw, external, resolution, tz)
        _extend(out, residual)
        relative_sources.extend(sources)
    if external.relative.enabled:
        windows = external.relative.windows
        logger.info("Adding external.relative (windows %s h)", windows)
        for col, series, lag in relative_sources:
            cutoffs = cutoff_utc(rows[DELIVERY_DATE_COL], tz, lag)
            _extend(
                out,
                _feature_block(
                    relative_features(col, series, cutoffs, windows),
                    "external.relative",
                    f"{col} relative to its rolling window at the cutoff",
                    derived_from=[col],
                    availability_lag_hours=lag,
                ),
            )
    return out


#: Raw generation columns the residual series subtract from the load.
_RES_COLUMNS = ("wind_mw", "solar_mw")

#: Raw series each derived residual series is computed from.
DERIVED_SERIES_SOURCES: dict[str, tuple[str, ...]] = {
    RESIDUAL_LOAD_COLUMN: (LOAD_COLUMN, *_RES_COLUMNS),
    RES_SHARE_COLUMN: (LOAD_COLUMN, *_RES_COLUMNS),
}

#: Lower bound of the rolling MAD of each residual series
#: (``external.residual_relative``): 1 MW, and 0.1 percentage point of share.
_RESIDUAL_SCALE_FLOORS = {RESIDUAL_LOAD_COLUMN: 1.0, RES_SHARE_COLUMN: 1e-3}


def residual_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Residual load and RES share from load, wind and solar columns.

    Args:
        frame: Frame with ``load_mw``, ``wind_mw`` and ``solar_mw``.

    Returns:
        Frame aligned with ``frame``: ``residual_load_mw`` (load − wind −
        solar) and ``res_share`` ((wind + solar) / load; NaN where the load is
        not positive).
    """
    load = frame[LOAD_COLUMN].to_numpy(dtype=float)
    res = sum(frame[col].to_numpy(dtype=float) for col in _RES_COLUMNS)
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.where(load > 0, res / load, np.nan)
    return pd.DataFrame(
        {RESIDUAL_LOAD_COLUMN: load - res, RES_SHARE_COLUMN: share},
        index=frame.index,
    )


def _run_residual(
    rows: pd.DataFrame,
    raw: pd.DataFrame,
    external: ExternalConfig,
    resolution: str,
    tz: str,
) -> tuple[ColumnBlock, list[tuple[str, pd.Series, int]]]:
    """Leaves ``external.residual`` and ``external.residual_relative``.

    Residual load and RES share as known at the origin. The hourly series
    come from the raw frame; the same-slot lags read the period values of a
    keyed working frame. With ``residual_relative`` enabled, every residual
    column is also added in units of its series' rolling median and
    (floored) MAD at the cutoff.

    Returns:
        The columns, and ``(column, hourly series, publication lag)`` per
        residual series for ``external.relative``.
    """
    leaf = external.residual
    lag = external.residual_lag_hours
    cutoffs = cutoff_utc(rows[DELIVERY_DATE_COL], tz, lag)
    logger.info("Adding external.residual (cutoff: %dh publication delay)", lag)
    hourly = residual_frame(raw)
    hourly.insert(0, TIMESTAMP_COL, raw[TIMESTAMP_COL].to_numpy())
    periods = rows[_KEYS].join(residual_frame(rows))
    out: ColumnBlock = {}
    sources = []
    for col in (RESIDUAL_LOAD_COLUMN, RES_SHARE_COLUMN):
        series = hourly_series(hourly, col)
        columns: FeatureColumns = {}
        columns.update(recent_features(col, series, cutoffs, leaf.recent_hours))
        columns.update(rolling_features(col, series, cutoffs, leaf.rolling_windows))
        columns.update(
            seasonal_features(col, periods, col, leaf.seasonal, resolution, lag)
        )
        _extend(
            out,
            _feature_block(
                columns,
                "external.residual",
                f"{col} (load, wind, solar) as known at the origin",
                derived_from=[LOAD_COLUMN, *_RES_COLUMNS],
                availability_lag_hours=lag,
            ),
        )
        if external.residual_relative.enabled:
            window = external.residual_relative.window_hours
            stats = robust_scale_features(col, series, cutoffs, window)
            level = stats[make_rolling_name(col, "median", window)][0]
            scale = np.maximum(
                stats[make_rolling_name(col, "mad", window)][0],
                _RESIDUAL_SCALE_FLOORS[col],
            )
            _extend(
                out,
                _feature_block(
                    normalise_columns(columns, level, scale, window),
                    "external.residual_relative",
                    f"{col} feature in units of its {window} h rolling median/MAD",
                    derived_from=[LOAD_COLUMN, *_RES_COLUMNS],
                    availability_lag_hours=lag,
                ),
            )
        sources.append((col, series, lag))
    return out, sources


#: Calendar columns that carry no information at a given resolution (daily
#: periods have no hour; weekly periods all start on Monday, so day-of-week,
#: workday and the Monday's long-weekend flag say nothing about the week).
_CALENDAR_DROPPED_AT: dict[str, frozenset[str]] = {
    "hourly": frozenset(),
    "daily": frozenset({"hour"}),
    "weekly": frozenset({"hour", "day_of_week", "is_workday", "is_long_weekend"}),
}


def _run_calendar(
    rows: pd.DataFrame, features: FeaturesConfig, resolution: str
) -> ColumnBlock:
    """Calendar leaves ``calendar.basic`` and ``calendar.holiday_adjacent``.

    Computed on the local delivery date and slot of the target period (a
    property of the target: ``alignment="target"``). Columns that are
    constant at the resolution are dropped (``_CALENDAR_DROPPED_AT``).
    """
    calendar = features.calendar
    frame = rows[_KEYS].copy()
    frame[_LOCAL_TIME_COL] = pd.DatetimeIndex(
        frame[DELIVERY_DATE_COL]
    ) + pd.to_timedelta(frame[SLOT_COL], unit="h")
    holidays = holiday_dates(frame, time_col=_LOCAL_TIME_COL)
    leaves = []
    if calendar.basic.enabled:
        leaves.append(
            (
                "calendar.basic",
                "calendar/holiday feature of the target period",
                [lambda d: add_calendar_features(d, holidays, _LOCAL_TIME_COL)],
            )
        )
    if calendar.holiday_adjacent.enabled:
        leaves.append(
            (
                "calendar.holiday_adjacent",
                "holiday-adjacent feature of the target period",
                [
                    lambda d: add_holiday_proximity_features(
                        d, holidays, _LOCAL_TIME_COL
                    ),
                    lambda d: add_long_weekend_feature(d, holidays, _LOCAL_TIME_COL),
                ],
            )
        )
    out: ColumnBlock = {}
    dropped = _CALENDAR_DROPPED_AT[resolution]
    for family, description, steps in leaves:
        logger.info("Adding %s", family)
        before = set(frame.columns)
        for step in steps:
            frame = step(frame)
        new_cols = [c for c in frame.columns if c not in before]
        frame = frame.drop(columns=[c for c in new_cols if c in dropped])
        for col in new_cols:
            if col in dropped:
                continue
            out[col] = (
                frame[col],
                ColumnSpec(
                    name=col,
                    role=ColumnRole.FEATURE,
                    family=family,
                    alignment="target",
                    description=description,
                ),
            )
    return out


def _run_weather(
    rows: pd.DataFrame,
    features: FeaturesConfig,
    weather: dict[str, pd.DataFrame],
    resolution: str,
    tz: str,
) -> ColumnBlock:
    """Weather leaves ``weather.level`` and ``weather.derivative``.

    Observations up to the weather cutoff: recent values, rolling means and
    same-slot lags per variable and location (``weather.level``), and
    smoothed derivatives at the cutoff (``weather.derivative``).

    Raises:
        ValueError: If a configured location has no weather frame, or a
            configured variable is missing from it.
    """
    area = features.weather
    lag = area.availability_lag_hours
    cutoffs = cutoff_utc(rows[DELIVERY_DATE_COL], tz, lag)
    out: ColumnBlock = {}
    for location in area.locations:
        if location not in weather:
            raise ValueError(
                f"features.weather.locations includes {location!r} but "
                "no weather frame was supplied for it — check the "
                "cache load in features.main()."
            )
        frame = weather[location]
        missing = [v for v in area.variables if v not in frame.columns]
        if missing:
            raise ValueError(
                f"weather cache for {location!r} lacks variables {missing} — "
                "re-run `make ingest`."
            )
        renamed = frame[[TIMESTAMP_COL, *area.variables]].rename(
            columns={v: weather_feature_name(v, location) for v in area.variables}
        )
        sources = [weather_feature_name(v, location) for v in area.variables]
        # The period values of this location, keyed like the rows (left
        # merge: same row order), for the same-slot lags.
        periods = rows[_KEYS].merge(
            period_frame(renamed, resolution, tz)[[*_KEYS, *sources]],
            on=_KEYS,
            how="left",
        )
        logger.info("Adding weather.level for %s", location)
        for variable, source in zip(area.variables, sources, strict=True):
            series = hourly_series(renamed, source)
            columns: FeatureColumns = {}
            leaf = area.level
            columns.update(recent_features(source, series, cutoffs, leaf.recent_hours))
            columns.update(
                rolling_features(source, series, cutoffs, leaf.rolling_windows)
            )
            columns.update(
                seasonal_features(
                    source, periods, source, leaf.seasonal, resolution, lag
                )
            )
            _extend(
                out,
                _feature_block(
                    columns,
                    "weather.level",
                    f"{variable} at {location} as observed by the origin",
                    derived_from=[source],
                    availability_lag_hours=lag,
                ),
            )
            if area.derivative.enabled and variable in area.derivative.variables:
                _extend(
                    out,
                    _feature_block(
                        derivative_features(
                            source,
                            series,
                            cutoffs,
                            area.derivative.order,
                            area.derivative.smooth_windows,
                        ),
                        "weather.derivative",
                        f"smoothed derivative of {variable} at {location}",
                        derived_from=[source],
                        availability_lag_hours=lag,
                    ),
                )
    return out


def _run_forecast(
    rows: pd.DataFrame,
    features: FeaturesConfig,
    forecasts: ForecastInputs,
    tz: str,
) -> ColumnBlock:
    """Forecast leaves ``forecast.weather`` / ``forecast.load`` / ``forecast.implied``.

    Values for the target hour itself (``alignment="target"``; lead 0 only,
    see ``features.forecast``).
    """
    out: ColumnBlock = {}
    for block in forecast_blocks(rows, features, forecasts, tz):
        logger.info("Adding %s (%d columns)", block.family, len(block.columns))
        _extend(
            out,
            _feature_block(
                {name: (values, "target") for name, values in block.columns.items()},
                block.family,
                block.description,
                derived_from=block.derived_from,
            ),
        )
    return out


def _run_target(
    rows: pd.DataFrame,
    raw: pd.DataFrame,
    features: FeaturesConfig,
    target_col: str,
    resolution: str,
    tz: str,
    weight_lag_hours: int | None = None,
) -> ColumnBlock:
    """Price-history leaves ``target.recent|rolling|derivative|scale|seasonal``.

    Every price of the day before the first delivery day is known at the
    origin, so the anchor is 23:00 local of that day. Recent values, rolling
    statistics and derivatives read the hourly price series; seasonal lags
    read the period target (the aggregated price above hourly). A
    load-weighted period target is known only once its actual load is
    published, so its seasonal lags follow the load leaf's publication delay
    (``weight_lag_hours``).
    """
    target = features.target
    anchors = day_start_utc(rows[DELIVERY_DATE_COL], tz) - ONE_HOUR
    series = hourly_series(raw, target_col)
    blocks: list[tuple[str, FeatureColumns]] = []
    if target.recent.enabled:
        blocks.append(
            (
                "target.recent",
                recent_features(target_col, series, anchors, target.recent.hours),
            )
        )
    if target.rolling.enabled:
        blocks.append(
            (
                "target.rolling",
                rolling_features(
                    target_col,
                    series,
                    anchors,
                    target.rolling.windows,
                    stats=("mean", "std"),
                ),
            )
        )
    if target.derivative.enabled:
        blocks.append(
            (
                "target.derivative",
                derivative_features(
                    target_col,
                    series,
                    anchors,
                    target.derivative.order,
                    target.derivative.smooth_windows,
                ),
            )
        )
    if target.scale.enabled:
        blocks.append(
            (
                "target.scale",
                robust_scale_features(
                    target_col, series, anchors, target.scale.window_hours
                ),
            )
        )
    if target.seasonal.enabled:
        blocks.append(
            (
                "target.seasonal",
                seasonal_features(
                    target_col,
                    rows,
                    target_col,
                    target.seasonal,
                    resolution,
                    weight_lag_hours,
                ),
            )
        )
    out: ColumnBlock = {}
    for family, columns in blocks:
        logger.info("Adding %s", family)
        weight_lag = weight_lag_hours if family == "target.seasonal" else None
        _extend(
            out,
            _feature_block(
                columns,
                family,
                f"price history known at the origin ({family})",
                derived_from=(
                    [target_col] if weight_lag is None else [target_col, LOAD_COLUMN]
                ),
                availability_lag_hours=0 if weight_lag is None else weight_lag,
            ),
        )
    return out


def drop_nan_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows with any NaN (warm-up); fail on an empty result.

    Args:
        df: A featurised frame.

    Returns:
        The rows without NaN, re-indexed.

    Raises:
        ValueError: If every row is dropped (the configured windows and lags
            exceed the available history).
    """
    before = len(df)
    df = df.dropna().reset_index(drop=True)
    dropped = before - len(df)
    if dropped > 0:
        logger.info("Dropped %d rows with NaN (feature warm-up)", dropped)
    if df.empty:
        raise ValueError(
            "Feature engineering produced an empty DataFrame (dropped all "
            f"{before} rows as NaN) — the longest configured window or lag "
            "exceeds the available history; shorten it or provide more raw data."
        )
    return df


def _join(
    rows: pd.DataFrame, declared: dict[str, ColumnSpec], block: ColumnBlock
) -> pd.DataFrame:
    """The declared base columns of ``rows`` followed by ``block``.

    One ``concat`` for every feature column; each spec gets the dtype of its
    column. ``declared`` is extended in place.

    Raises:
        ValueError: If a feature column has the name of a base column.
    """
    clash = sorted(set(block) & set(declared))
    if clash:
        raise ValueError(f"feature column(s) {clash} are produced twice")
    base = rows[list(declared)]
    features = pd.DataFrame(
        {name: values for name, (values, _) in block.items()}, index=rows.index
    )
    for name, (_, spec) in block.items():
        declared[name] = spec.model_copy(update={"dtype": str(features[name].dtype)})
    return pd.concat([base, features], axis=1)


def build_features(
    df: pd.DataFrame,
    features: FeaturesConfig,
    target_col: str,
    temporal: TemporalConfig | None = None,
    weather: dict[str, pd.DataFrame] | None = None,
    drop_na: bool = True,
    *,
    tz: str,
    forecasts: ForecastInputs | None = None,
) -> tuple[pd.DataFrame, FeatureSchema]:
    """Build the period frame and every enabled feature leaf (pre-split).

    Pure transformation (no I/O). The caller splits the returned frame into
    train/val/test.

    Run order:

    1. **period frame**: one row per target period of ``temporal.resolution``
       (24 local slots per delivery day at hourly; delivery days or weeks
       above), with the load-weighted or mean target;
    2. external leaves (at each leaf's publication cutoff);
    3. calendar leaves (of the target period);
    4. weather leaves (at the weather cutoff);
    5. forecast leaves (forecasts for the target hour);
    6. price-history leaves (prices up to the end of the day before).

    The returned :class:`FeatureSchema` is the metadata counterpart of the
    frame (pinned equal to ``df.columns`` before return — drift fails fast).

    NaN policy is the caller's choice (``drop_na``). The superset path passes
    ``drop_na=False`` and keeps warm-up NaNs on purpose: which rows are
    usable depends on the *selected* features, and that is only known at
    train time (see ``common.selection.drop_selected_nan_rows``).

    Args:
        df: Raw hourly frame with ``timestamp`` (UTC), ``target_col``, raw
            external columns and optionally ``is_imputed``.
        features: ``FeaturesConfig``, the feature tree of leaves.
        target_col: Name of the target column.
        temporal: Optional ``TemporalConfig`` (resolution and target
            aggregation); hourly when ``None``.
        weather: Optional per-location weather frames (``timestamp`` +
            variable columns), keyed by location name. Required when
            ``features.weather.level`` is enabled; the caller loads them from
            the cache (never the network).
        drop_na: Drop rows with any NaN (``True``, default) or keep them for
            superset materialisation (``False``).
        tz: Market timezone of the bidding zone (``clock.market_tz(zone)``).
        forecasts: The forecast series of the ``forecast.*`` leaves
            (``ingestion.forecasts``); required when one is enabled.

    Returns:
        A ``(df, schema)`` tuple: the featurised period frame and the
        :class:`FeatureSchema` describing its columns.

    Raises:
        ValueError: If the raw data has unknown columns or lacks a column an
            enabled leaf needs, if weather is enabled but no weather data was
            supplied or a location is missing, if a feature column is
            produced twice, if the schema and the frame disagree on columns,
            or — only when ``drop_na`` is true — if every row is dropped as
            NaN.
    """
    raw = df.sort_values(TIMESTAMP_COL).reset_index(drop=True)
    # The output contract is ns; pandas infers us for frames built from strings.
    raw[TIMESTAMP_COL] = raw[TIMESTAMP_COL].dt.as_unit("ns")
    declared = _base_specs(raw, target_col, features.external)
    resolution = temporal.resolution if temporal is not None else "hourly"

    enabled_externals = [
        col
        for leaf in features.external.leaves().values()
        if leaf.enabled
        for col in leaf.raw_columns()
        if col in raw.columns
    ]
    weighted_target = None
    if (
        temporal is not None
        and resolution != "hourly"
        and temporal.effective_target_aggregation == "load_weighted"
    ):
        if LOAD_COLUMN not in raw.columns:
            raise ValueError(
                "temporal.target_aggregation is load_weighted but the raw data "
                f"has no {LOAD_COLUMN!r} column — re-run `make ingest` with "
                "features.external.load.enabled: true."
            )
        weighted_target = (target_col, LOAD_COLUMN)
    value_cols = [target_col, *enabled_externals]
    if weighted_target is not None and LOAD_COLUMN not in value_cols:
        value_cols.append(LOAD_COLUMN)
    if IS_IMPUTED_COL in raw.columns:
        value_cols.append(IS_IMPUTED_COL)
    logger.info("Building the %s period frame (market time %s)", resolution, tz)
    # The period frame: base columns plus the raw period values the leaves
    # read; only the declared base columns are kept.
    rows = period_frame(
        raw[[TIMESTAMP_COL, *value_cols]],
        resolution,
        tz,
        weighted_target=weighted_target,
    )

    block: ColumnBlock = {}
    _extend(block, _run_external(rows, raw, features.external, resolution, tz))

    calendar = features.calendar
    if calendar.basic.enabled or calendar.holiday_adjacent.enabled:
        _extend(block, _run_calendar(rows, features, resolution))

    if features.weather.level.enabled:
        if not weather:
            raise ValueError(
                "features.weather.level is enabled but no weather data was "
                "supplied — load the weather cache in features.main() and "
                "pass it as `weather`."
            )
        _extend(block, _run_weather(rows, features, weather, resolution, tz))

    if features.forecast.enabled:
        if forecasts is None:
            raise ValueError(
                "features.forecast.* is enabled but no forecast inputs were "
                "supplied — load them in features.main() and pass `forecasts`."
            )
        _extend(block, _run_forecast(rows, features, forecasts, tz))

    weight_lag_hours = (
        features.external.load.availability_lag_hours
        if weighted_target is not None
        else None
    )
    _extend(
        block,
        _run_target(rows, raw, features, target_col, resolution, tz, weight_lag_hours),
    )

    rows = _join(rows, declared, block)

    if drop_na:
        rows = drop_nan_rows(rows)
    elif rows.isna().any().any():
        nan_cols = [c for c in rows.columns if rows[c].isna().any()]
        logger.info(
            "Keeping %d rows with NaN in %d column(s) (superset materialisation)",
            int(rows.isna().any(axis=1).sum()),
            len(nan_cols),
        )
        logger.debug("Columns with NaN: %s", nan_cols)

    schema = FeatureSchema(columns=declared)
    schema.assert_matches_dataframe(rows)
    return rows, schema
