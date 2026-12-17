"""features/forecast.py — Day-ahead forecasts for the target hour (``forecast.*``).

The three ``forecastable`` families read a forecast *for* each target hour
(``alignment="target"``: a step reads its own target row):

- ``forecast.weather`` — per location the Previous Runs forecast variables
  (``ingestion.forecasts.previous_runs``), the cubed 10 m wind and a solar
  proxy: Haurwitz clear-sky irradiance from the sun position × the
  Kasten–Czeplak cloud factor ``1 − 0.75 (cloud cover)^3.4``;
- ``forecast.load`` — the ENTSO-E day-ahead load forecast and its deviation
  from the actual load's mean over a trailing window;
- ``forecast.implied`` — implied wind/solar MW = location-mean forecast proxy
  × a trailing **capacity factor** (observed MW ÷ the same forecast proxy,
  both summed over the window), both capacity factors, and the implied
  residual load (load forecast − implied wind − implied solar) as a
  deviation from the actual residual's trailing mean.

Every trailing window ends ``gap`` hours before the target hour; the
configs require at least 24 h, so it never reaches past the origin's cutoff.
Windows run on a complete ``(delivery_date, slot)`` grid, so missing days
do not stretch them. Only lead 0 is served (``config.models``).

Pure transformation; ``features.build.build_features`` declares the columns.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.common.clock import SLOTS_PER_DAY
from src.common.columns import DELIVERY_DATE_COL, SLOT_COL, TIMESTAMP_COL
from src.config.models import LOAD_COLUMN, FeaturesConfig
from src.features.resample import period_frame
from src.ingestion.forecasts import ForecastInputs
from src.ingestion.weather.locations import LOCATION_COORDS

#: Prefix of a forecast raw series in ``derived_from`` (kept apart from the
#: observed series of the same name).
FORECAST_SERIES_PREFIX = "forecast:"
WIND_COLUMN = "wind_mw"
SOLAR_COLUMN = "solar_mw"
#: Hours back of the naive load forecast (same hour one week earlier).
_WEEK_HOURS = 168
#: The Kasten–Czeplak cloud factor's coefficient and exponent.
_CLOUD_COEFFICIENT, _CLOUD_EXPONENT = 0.75, 3.4


def forecast_series(name: str) -> str:
    """The ``derived_from`` name of a forecast raw series (``forecast:load_mw``)."""
    return f"{FORECAST_SERIES_PREFIX}{name}"


def weather_column(location: str, kind: str) -> str:
    """A ``forecast.weather`` column name (``forecast_warsaw__wind_cube``)."""
    return f"forecast_{location}__{kind}"


@dataclass(frozen=True)
class ForecastBlock:
    """The columns of one forecast family.

    Attributes:
        family: ``forecast.weather`` / ``forecast.load`` / ``forecast.implied``.
        description: Human-readable description.
        columns: ``{name: values}`` aligned with the period rows.
        derived_from: Raw series the columns read (forecast series prefixed).
    """

    family: str
    description: str
    columns: dict[str, np.ndarray]
    derived_from: list[str]


# ---------------------------------------------------------------------------
# Formulas
# ---------------------------------------------------------------------------


def clear_sky_ghi(timestamps: pd.DatetimeIndex, lat: float, lon: float) -> np.ndarray:
    """Clear-sky global horizontal irradiance (W/m²) at the middle of each hour.

    NOAA solar-position approximation and the Haurwitz clear-sky model.

    Args:
        timestamps: UTC hour starts.
        lat: Latitude (degrees).
        lon: Longitude (degrees, east positive).

    Returns:
        ``(n,)`` irradiance, 0 with the sun below the horizon.
    """
    mid = pd.DatetimeIndex(timestamps).tz_convert("UTC") + pd.Timedelta(minutes=30)
    hour = np.asarray(mid.hour + mid.minute / 60, dtype=float)
    gamma = 2 * np.pi / 365 * (np.asarray(mid.dayofyear) - 1 + (hour - 12) / 24)
    eqtime = 229.18 * (
        0.000075
        + 0.001868 * np.cos(gamma)
        - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2 * gamma)
        - 0.040849 * np.sin(2 * gamma)
    )
    decl = (
        0.006918
        - 0.399912 * np.cos(gamma)
        + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2 * gamma)
        + 0.000907 * np.sin(2 * gamma)
        - 0.002697 * np.cos(3 * gamma)
        + 0.00148 * np.sin(3 * gamma)
    )
    hour_angle = np.radians((hour * 60 + eqtime + 4 * lon) / 4 - 180)
    phi = np.radians(lat)
    cos_zenith = np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(
        hour_angle
    )
    ghi = np.zeros_like(cos_zenith)
    up = cos_zenith > 0.01
    ghi[up] = 1098 * cos_zenith[up] * np.exp(-0.057 / cos_zenith[up])
    return ghi


def solar_proxy(
    timestamps: pd.DatetimeIndex, cloud_cover: pd.Series, lat: float, lon: float
) -> np.ndarray:
    """Clear-sky irradiance reduced by cloud cover (percent; Kasten–Czeplak)."""
    cloud = np.clip(cloud_cover.to_numpy(dtype=float) / 100, 0, 1)
    factor = 1 - _CLOUD_COEFFICIENT * cloud**_CLOUD_EXPONENT
    return clear_sky_ghi(timestamps, lat, lon) * factor


def trailing_mean(series: pd.Series, window: int, gap: int) -> pd.Series:
    """Mean over ``window`` rows ending ``gap`` rows earlier (half required)."""
    return series.rolling(window, min_periods=window // 2).mean().shift(gap)


def capacity_factor(
    observed: pd.Series, proxy: pd.Series, window: int, gap: int
) -> pd.Series:
    """Observed MW per unit of the forecast proxy, known ``gap`` rows earlier.

    Sums over ``window`` rows where both are present; NaN when the proxy sum
    is (near) zero or fewer than half the rows are present.
    """
    both = observed.notna() & proxy.notna()
    mw = observed.where(both).rolling(window, min_periods=window // 2).sum()
    units = proxy.where(both).rolling(window, min_periods=window // 2).sum()
    largest = units.abs().max()
    floor = 1e-9 * float(largest) if pd.notna(largest) else 0.0
    return (mw / units.where(units > floor)).shift(gap)


# ---------------------------------------------------------------------------
# The slot grid
# ---------------------------------------------------------------------------


class _SlotGrid:
    """A complete ``(delivery_date, slot)`` grid over the rows' delivery days."""

    def __init__(self, rows: pd.DataFrame) -> None:
        self._keys = pd.MultiIndex.from_frame(rows[[DELIVERY_DATE_COL, SLOT_COL]])
        dates = pd.date_range(
            rows[DELIVERY_DATE_COL].min(), rows[DELIVERY_DATE_COL].max(), freq="D"
        )
        self.index = pd.MultiIndex.from_product(
            [dates, range(SLOTS_PER_DAY)], names=[DELIVERY_DATE_COL, SLOT_COL]
        )

    def to_grid(self, values: np.ndarray | pd.Series) -> pd.Series:
        """Row-aligned values on the full grid (NaN for absent slots)."""
        series = pd.Series(np.asarray(values, dtype=float), index=self._keys)
        return series[~series.index.duplicated()].reindex(self.index)

    def to_rows(self, series: pd.Series) -> np.ndarray:
        """Grid values back in the rows' order."""
        return series.reindex(self._keys).to_numpy(dtype=float)


def _aligned(rows: pd.DataFrame, hourly: pd.DataFrame, tz: str) -> pd.DataFrame:
    """An hourly UTC frame normalised to slots, in the rows' order."""
    periods = period_frame(hourly, "hourly", tz)
    values = [c for c in hourly.columns if c != TIMESTAMP_COL]
    keys = rows[[DELIVERY_DATE_COL, SLOT_COL]]
    return keys.merge(
        periods[[DELIVERY_DATE_COL, SLOT_COL, *values]],
        on=[DELIVERY_DATE_COL, SLOT_COL],
        how="left",
    )


# ---------------------------------------------------------------------------
# Blocks
# ---------------------------------------------------------------------------


def _weather_block(
    rows: pd.DataFrame,
    features: FeaturesConfig,
    inputs: ForecastInputs,
    tz: str,
) -> tuple[ForecastBlock, dict[str, np.ndarray]]:
    """``forecast.weather`` and the location-mean proxies ``implied`` reads."""
    leaf = features.forecast.weather
    locations = features.weather.locations
    columns: dict[str, np.ndarray] = {}
    derived: list[str] = []
    cubes, solars = [], []
    for location in locations:
        if location not in inputs.weather:
            raise ValueError(
                f"features.forecast.weather: no forecast frame for {location!r} — "
                "check the Previous Runs cache (make ingest)"
            )
        frame = inputs.weather[location]
        missing = [v for v in leaf.variables if v not in frame.columns]
        if missing:
            raise ValueError(
                f"forecast weather for {location!r} lacks {missing} — re-run "
                "`make ingest`"
            )
        hourly = frame[[TIMESTAMP_COL, *leaf.variables]].copy()
        timestamps = pd.DatetimeIndex(hourly[TIMESTAMP_COL])
        lat, lon = LOCATION_COORDS[location]
        renamed = {v: weather_column(location, v) for v in leaf.variables}
        hourly = hourly.rename(columns=renamed)
        if leaf.wind_cube:
            hourly[weather_column(location, "wind_cube")] = (
                frame["wind_speed_10m"].to_numpy(dtype=float) ** 3
            )
        if leaf.solar_proxy:
            hourly[weather_column(location, "solar_proxy")] = solar_proxy(
                timestamps, frame["cloud_cover"], lat, lon
            )
        aligned = _aligned(rows, hourly, tz)
        for column in hourly.columns.drop(TIMESTAMP_COL):
            columns[column] = aligned[column].to_numpy(dtype=float)
        derived.extend(forecast_series(f"{location}__{v}") for v in leaf.variables)
        if leaf.wind_cube:
            cubes.append(columns[weather_column(location, "wind_cube")])
        if leaf.solar_proxy:
            solars.append(columns[weather_column(location, "solar_proxy")])
    means: dict[str, np.ndarray] = {}
    for kind, parts in (("wind_cube", cubes), ("solar_proxy", solars)):
        if parts:
            means[kind] = pd.DataFrame(np.column_stack(parts)).mean(axis=1).to_numpy()
    block = ForecastBlock(
        "forecast.weather",
        f"{leaf.model} forecasts {leaf.lead_days} days before the target hour",
        columns,
        derived,
    )
    return block, means


def _load_forecast(rows: pd.DataFrame, inputs: ForecastInputs, tz: str) -> np.ndarray:
    """The load forecast aligned with the rows."""
    if inputs.load is None:
        raise ValueError(
            "features.forecast.load: no load forecast frame — check the load "
            "forecast cache (make ingest)"
        )
    hourly = inputs.load[[TIMESTAMP_COL, LOAD_COLUMN]].rename(
        columns={LOAD_COLUMN: "forecast_load"}
    )
    return _aligned(rows, hourly, tz)["forecast_load"].to_numpy(dtype=float)


def forecast_blocks(
    rows: pd.DataFrame,
    features: FeaturesConfig,
    inputs: ForecastInputs,
    tz: str,
) -> list[ForecastBlock]:
    """The enabled ``forecast.*`` families' columns for the period rows.

    Args:
        rows: Hourly period frame (``timestamp``, ``delivery_date``, ``slot``
            and the raw actual columns of the enabled external leaves).
        features: The feature tree.
        inputs: The forecast series.
        tz: Market timezone.

    Returns:
        One :class:`ForecastBlock` per enabled family, in
        weather / load / implied order.

    Raises:
        ValueError: If an enabled family's input is missing.
    """
    forecast = features.forecast
    blocks: list[ForecastBlock] = []
    grid = _SlotGrid(rows)
    means: dict[str, np.ndarray] = {}
    if forecast.weather.enabled:
        block, means = _weather_block(rows, features, inputs, tz)
        blocks.append(block)

    load_fc = _load_forecast(rows, inputs, tz) if forecast.load.enabled else None
    load_leaf = forecast.load
    if load_fc is not None:
        actual_load = grid.to_grid(rows[LOAD_COLUMN])
        reference = trailing_mean(
            actual_load, load_leaf.dev_window_hours, load_leaf.dev_gap_hours
        )
        dev = grid.to_grid(load_fc) - reference
        blocks.append(
            ForecastBlock(
                "forecast.load",
                "ENTSO-E day-ahead load forecast for the target hour",
                {
                    "forecast_load_mw": load_fc,
                    "forecast_load_mw_dev": grid.to_rows(dev),
                },
                [forecast_series(LOAD_COLUMN), LOAD_COLUMN],
            )
        )

    if forecast.implied.enabled:
        blocks.append(_implied_block(rows, features, grid, means, load_fc))
    return blocks


def _implied_block(
    rows: pd.DataFrame,
    features: FeaturesConfig,
    grid: _SlotGrid,
    means: dict[str, np.ndarray],
    load_fc: np.ndarray | None,
) -> ForecastBlock:
    """``forecast.implied``: proxy × capacity factor and the residual deviation."""
    leaf = features.forecast.implied
    load_leaf = features.forecast.load
    wind_proxy = grid.to_grid(means["wind_cube"])
    solar = grid.to_grid(means["solar_proxy"])
    load = grid.to_grid(rows[LOAD_COLUMN])
    wind = grid.to_grid(rows[WIND_COLUMN])
    solar_mw = grid.to_grid(rows[SOLAR_COLUMN])
    cf_wind = capacity_factor(wind, wind_proxy, leaf.cf_window_hours, leaf.cf_gap_hours)
    cf_solar = capacity_factor(solar_mw, solar, leaf.cf_window_hours, leaf.cf_gap_hours)
    implied_wind = wind_proxy * cf_wind
    implied_solar = solar * cf_solar
    basis = grid.to_grid(load_fc) if load_fc is not None else load.shift(_WEEK_HOURS)
    residual = load - wind - solar_mw
    reference = trailing_mean(
        residual, load_leaf.dev_window_hours, load_leaf.dev_gap_hours
    )
    residual_dev = basis - implied_wind - implied_solar - reference
    locations = features.weather.locations
    derived = [
        *(forecast_series(f"{loc}__wind_speed_10m") for loc in locations),
        *(forecast_series(f"{loc}__cloud_cover") for loc in locations),
        LOAD_COLUMN,
        WIND_COLUMN,
        SOLAR_COLUMN,
    ]
    if load_fc is not None:
        derived.append(forecast_series(LOAD_COLUMN))
    return ForecastBlock(
        "forecast.implied",
        "implied wind/solar generation forecast and residual-load deviation",
        {
            "implied_wind_mw": grid.to_rows(implied_wind),
            "implied_solar_mw": grid.to_rows(implied_solar),
            "implied_cf_wind": grid.to_rows(cf_wind),
            "implied_cf_solar": grid.to_rows(cf_solar),
            "implied_residual_dev": grid.to_rows(residual_dev),
        },
        derived,
    )


def forecast_history_hours(features: FeaturesConfig) -> int:
    """Hours of past forecasts before 00:00 local of ``D`` the features read.

    The capacity factors divide by the forecast proxies of the window; the
    other forecast columns read only ``D`` itself.
    """
    implied = features.forecast.implied
    if not implied.enabled:
        return 0
    return implied.cf_window_hours + implied.cf_gap_hours


def observed_history_hours(features: FeaturesConfig) -> int:
    """Hours of observed load/wind/solar before 00:00 of ``D`` the windows read."""
    forecast = features.forecast
    reaches: Sequence[int] = []
    if forecast.load.enabled or forecast.implied.enabled:
        load = forecast.load
        reaches = [load.dev_window_hours + load.dev_gap_hours, _WEEK_HOURS]
    if forecast.implied.enabled:
        implied = forecast.implied
        reaches = [*reaches, implied.cf_window_hours + implied.cf_gap_hours]
    return max(reaches, default=0)
