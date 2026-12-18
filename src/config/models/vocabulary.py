"""config/models/vocabulary.py — names shared by the config and the pipeline.

Literals of the allowed values (metrics, weather variables, generation
sources, resolutions, ...). They are the contract the validators and the
pipeline code share; a parametrized test pins ``SupportedMetric`` to what
``common.metrics.compute_metrics`` implements.
"""

from __future__ import annotations

from typing import Literal, get_args

#: Metric names understood by ``common.metrics.compute_metrics`` (no
#: ``mape``; ``mase`` is opt-in; see ``docs/metrics_research.md``). Kept in
#: lock-step with what
#: ``common.metrics`` actually implements by the parametrized contract
#: test ``TestSupportedMetricContract``.
SupportedMetric = Literal["mae", "rmse", "smape", "rmae", "mase", "r2"]

SUPPORTED_METRICS: frozenset[str] = frozenset(get_args(SupportedMetric))

#: Open-Meteo hourly weather variables.
WeatherVariable = Literal[
    "temperature_2m",
    "wind_speed_100m",
    "shortwave_radiation",
    "cloud_cover",
    "precipitation",
]

#: Weather variables of the day-ahead forecast leaf (``features.forecast.weather``):
#: the ones JMA GSM archives in the Open-Meteo Previous Runs API since 2016.
ForecastWeatherVariable = Literal[
    "temperature_2m",
    "cloud_cover",
    "precipitation",
    "wind_speed_10m",
]

#: Weather models of the Previous Runs API the forecast leaf may pin.
ForecastWeatherModel = Literal["jma_gsm"]

#: ENTSO-E generation sources mapped to ``*_mw`` columns.
GenerationSource = Literal["wind", "solar", "coal", "gas", "nuclear", "hydro"]

#: ENTSO-E neighbour areas for cross-border physical flows (EXP-006).
#: Each zone ``Z`` yields a raw ``flow_{z.lower()}_mw`` column at
#: ingest and ``flow_{z.lower()}_mw_lag{L}h`` after availability alignment.
CrossBorderZone = Literal["DE_LU", "CZ", "SK", "LT", "SE_4"]

TemporalResolution = Literal["hourly", "daily", "weekly"]

#: Forecast-horizon training strategies (EXP-014/015).
#: ``single_step`` fits ``X_t -> y_t`` and ignores ``temporal.horizon``
#: for training; ``direct`` trains one
#: model per horizon step; ``shared`` uses ``horizon_step`` as a feature;
#: ``native`` is for models that decode all H steps themselves (the TFT,
#: EXP-021) — the pipeline scores every step.
ForecastStrategy = Literal["single_step", "direct", "shared", "native"]
TargetAggregation = Literal["mean", "load_weighted"]
#: Diebold–Mariano comparison mode (``modeling.comparison``).
DMMode = Literal["one_step", "trajectory"]

FillMethod = Literal["ffill", "interpolate"]

# How the train/val/test boundaries are set (``data.split.mode``): ``fixed``
# reads them from ``data.train_end`` / ``data.val_end``; ``rolling`` derives
# them from the newest complete delivery day of the data at run time.
SplitMode = Literal["fixed", "rolling"]

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]
