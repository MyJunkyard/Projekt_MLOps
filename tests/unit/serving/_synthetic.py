"""Synthetic day-ahead inputs and models shared by the serving tests.

A raw store of hourly prices and load plus one weather location, a config
whose enabled leaves read all three, and deterministic linear stand-in models
reading every feature (a sequence stand-in also reads the encoder), so the
input snapshot, the coverage check, the
forecast path and the API can be tested without the network, MLflow or the
real data.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.common.forecast_inputs import ForecastInputs
from src.common.schema import FeatureSchema
from src.config.models import PipelineConfig
from src.features.build import build_features
from src.ingestion.forecasts.cache import (
    _LOAD_KEY,
    load_forecast_cache,
    previous_runs_cache,
)
from src.ingestion.forecasts.previous_runs import SOURCE_PREVIOUS_RUNS
from src.ingestion.manifest import SOURCE_ENTSOE
from src.ingestion.weather.cache import _weather_cache
from src.ingestion.weather.openmeteo import SOURCE_OPEN_METEO
from src.modeling.horizon import HORIZON_STEP_COL
from src.serving.registry import ServedModel
from src.training.ensemble import DirectEnsemble

TZ = "Europe/Warsaw"
START = pd.Timestamp("2024-01-01 00:00", tz="UTC")
END = pd.Timestamp("2024-02-20 23:00", tz="UTC")
#: The delivery day most tests forecast (winter: local = UTC + 1).
D = pd.Timestamp("2024-02-15")
#: Raw series the synthetic config's leaves read.
NEEDED = ["load_mw", "price_eur_mwh", "warsaw__temperature_2m"]


#: Forecast-leaf settings of :func:`serving_config` with ``forecast=True``.
FORECAST_LEAVES = {
    "weather": {"enabled": True},
    "load": {"enabled": True},
    "implied": {"enabled": True, "cf_window_hours": 168, "cf_gap_hours": 48},
}
FORECAST_VARIABLES = [
    "cloud_cover",
    "precipitation",
    "temperature_2m",
    "wind_speed_10m",
]


def serving_config(
    tmp_path: Path, forecast: bool = False, **temporal
) -> PipelineConfig:
    """Prices, load (lag 1 h, relative), one weather location; paths in tmp_path.

    With ``forecast``, wind/solar generation and the three ``forecast.*``
    leaves are enabled too.
    """
    raw = _serving_raw(tmp_path, **temporal)
    if forecast:
        raw["features"]["external"]["generation"] = {
            "enabled": True,
            "sources": ["solar", "wind"],
            "rolling_windows": [24],
        }
        raw["features"]["forecast"] = FORECAST_LEAVES
    return PipelineConfig.model_validate(raw)


def _serving_raw(tmp_path: Path, **temporal) -> dict:
    """The raw config dict of :func:`serving_config` (no forecast leaves)."""
    return {
        "data": {
            "raw_path": str(tmp_path / "raw"),
            "target_col": "price_eur_mwh",
            "train_end": "2024-01-20",
            "val_end": "2024-02-01",
        },
        "temporal": {"resolution": "hourly", **temporal},
        "features": {
            "calendar": {"basic": {"enabled": True}},
            "target": {
                "recent": {"enabled": True, "hours": [0, 1, 23]},
                "rolling": {"enabled": True, "windows": [24, 168]},
                "seasonal": {"enabled": True, "weekly": True},
            },
            "external": {
                "load": {
                    "enabled": True,
                    "availability_lag_hours": 1,
                    "rolling_windows": [24],
                },
                "relative": {"enabled": True, "windows": [72]},
            },
            "weather": {
                "locations": ["warsaw"],
                "variables": ["temperature_2m"],
                "level": {"enabled": True, "rolling_windows": [24]},
            },
        },
        "model": {"type": "sklearn.dummy.DummyRegressor"},
        "serving": {
            "forecast": {
                "store_dir": str(tmp_path / "store"),
                "inputs_dir": str(tmp_path / "inputs"),
                "log_dir": str(tmp_path / "forecasts"),
                "max_stale_hours": 6,
            }
        },
    }


def hours() -> pd.DatetimeIndex:
    """Every UTC hour of the synthetic store."""
    return pd.date_range(START, END, freq="h", tz="UTC", unit="ns")


def raw_frame(generation: bool = False) -> pd.DataFrame:
    """Hourly prices and load (and wind/solar) with daily and weekly shapes."""
    index = hours()
    t = np.arange(len(index), dtype=float)
    frame = pd.DataFrame(
        {
            "timestamp": index,
            "price_eur_mwh": 80 + 20 * np.sin(t / 24 * 2 * np.pi) + t / 100,
            "load_mw": 15000 + 2000 * np.cos(t / 24 * 2 * np.pi) + (t % 7) * 10,
        }
    )
    if generation:
        frame["solar_mw"] = np.clip(3000 * np.sin((t % 24 - 5) / 14 * np.pi), 0, None)
        frame["wind_mw"] = 2500 + 1000 * np.sin(t / 40)
    return frame


def forecast_inputs() -> ForecastInputs:
    """Forecast weather for the location and a load forecast, every hour."""
    index = hours()
    t = np.arange(len(index), dtype=float)
    weather = pd.DataFrame(
        {
            "timestamp": index,
            "cloud_cover": 50 + 40 * np.sin(t / 30),
            "precipitation": np.where(t % 50 < 5, 1.0, 0.0),
            "temperature_2m": 2 + 5 * np.sin(t / 24 * 2 * np.pi + 0.3),
            "wind_speed_10m": 15 + 6 * np.sin(t / 40 + 0.2),
        }
    )
    load = pd.DataFrame(
        {
            "timestamp": index,
            "load_mw": 15050 + 2000 * np.cos(t / 24 * 2 * np.pi + 0.05),
        }
    )
    return ForecastInputs(weather={"warsaw": weather}, load=load)


def weather_frame() -> pd.DataFrame:
    """Hourly temperature at the one location."""
    index = hours()
    t = np.arange(len(index), dtype=float)
    return pd.DataFrame(
        {"timestamp": index, "temperature_2m": 2 + 5 * np.sin(t / 24 * 2 * np.pi)}
    )


def write_raw_store(raw_dir: Path, forecast: bool = False) -> Path:
    """Write the training raw store (prices CSV + weather cache) under ``raw_dir``.

    With ``forecast``, also wind/solar and the forecast caches.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_frame(generation=forecast).to_csv(raw_dir / "entsoe_prices.csv", index=False)
    if forecast:
        inputs = forecast_inputs()
        require = {"model": "jma_gsm", "lead_days": 2}
        previous_runs_cache(raw_dir, "jma_gsm", 2).write(
            "warsaw",
            inputs.weather["warsaw"],
            SOURCE_PREVIOUS_RUNS,
            FORECAST_VARIABLES,
            extra=require,
            window=(START, END),
        )
        load_forecast_cache(raw_dir).write(
            _LOAD_KEY,
            inputs.load,
            SOURCE_ENTSOE,
            ["load_mw"],
            extra={"bidding_zone": "PL"},
            window=(START, END),
        )
    _weather_cache(raw_dir).write(
        "warsaw",
        weather_frame(),
        SOURCE_OPEN_METEO,
        ["temperature_2m"],
        window=(START, END),
    )
    return raw_dir


class Linear:
    """A fixed linear model over named columns (plus an offset)."""

    def __init__(self, columns: list[str], offset: float = 0.0) -> None:
        self.columns = list(columns)
        self.weights = np.linspace(0.001, 0.01, len(self.columns))
        self.offset = offset

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        values = X[self.columns].to_numpy(dtype=float)
        return values @ self.weights + self.offset


class LinearSequence:
    """A torch-free sequence model: a fixed linear map of decoder and encoder.

    Every step reads its own decoder row plus every encoder row (features and
    price), so any encoder difference changes the forecast.
    """

    requires_context = True
    native_horizon = True

    def __init__(self, n_features: int, encoder_length: int = 168) -> None:
        self.encoder_length = encoder_length
        self.decoder_weights = np.linspace(0.001, 0.01, n_features)
        self.encoder_weights = np.linspace(0.01, 0.002, encoder_length)
        self.price_weights = np.linspace(0.0005, 0.002, encoder_length)

    def predict(self, samples) -> np.ndarray:
        decoder = samples.decoder @ self.decoder_weights
        encoder = np.einsum("nlf,l->n", samples.encoder, self.encoder_weights)
        prices = samples.encoder_y @ self.price_weights
        return decoder + 1e-3 * encoder[:, None] + prices[:, None]


def run_config(cfg: PipelineConfig, strategy: str, horizon: int) -> PipelineConfig:
    """``cfg`` trained with ``strategy`` and ``horizon``."""
    return cfg.model_copy(
        update={
            "temporal": cfg.temporal.model_copy(
                update={"strategy": strategy, "horizon": horizon}
            )
        }
    )


def full_features(run_cfg: PipelineConfig) -> tuple[pd.DataFrame, FeatureSchema]:
    """The features of the whole synthetic history (what evaluate reads)."""
    forecast = run_cfg.features.forecast.enabled
    return build_features(
        raw_frame(generation=forecast),
        run_cfg.features,
        run_cfg.data.target_col,
        temporal=run_cfg.temporal,
        weather={"warsaw": weather_frame()},
        drop_na=False,
        tz=TZ,
        forecasts=forecast_inputs() if forecast else None,
    )


def served_model(
    tmp_path: Path,
    strategy: str = "shared",
    horizon: int = 24,
    forecast: bool = False,
    encoder_length: int = 168,
) -> ServedModel:
    """A served linear model of ``strategy`` over the synthetic features.

    ``native`` gives a :class:`LinearSequence` registered as ``lstm``.
    """
    run_cfg = run_config(serving_config(tmp_path, forecast), strategy, horizon)
    _, schema = full_features(run_cfg)
    base = schema.feature_names()
    if strategy == "shared":
        feature_cols = [*base, HORIZON_STEP_COL]
        model = Linear(feature_cols)
    elif strategy == "direct":
        feature_cols = base
        model = DirectEnsemble([Linear(base, offset=h) for h in range(horizon)])
    elif strategy == "native":
        feature_cols = base
        model = LinearSequence(len(base), encoder_length)
    else:
        feature_cols = base
        model = Linear(base)
    return ServedModel(
        model_type="lstm" if strategy == "native" else "xgboost",
        version="7",
        run_id="run-1",
        model=model,
        run_cfg=run_cfg,
        schema=schema.subset(base),
        feature_cols=feature_cols,
    )
