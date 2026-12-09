"""Synthetic day-ahead inputs shared by the serving tests.

A raw store of hourly prices and load plus one weather location, and a
config whose enabled leaves read all three, so the input snapshot, the
coverage check and the forecast path can be tested without the network or
the real data.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.config.models import PipelineConfig
from src.ingestion.weather.cache import _weather_cache
from src.ingestion.weather.openmeteo import SOURCE_OPEN_METEO

TZ = "Europe/Warsaw"
START = pd.Timestamp("2024-01-01 00:00", tz="UTC")
END = pd.Timestamp("2024-02-20 23:00", tz="UTC")
#: The delivery day most tests forecast (winter: local = UTC + 1).
D = pd.Timestamp("2024-02-15")
#: Raw series the synthetic config's leaves read.
NEEDED = ["load_mw", "price_eur_mwh", "warsaw__temperature_2m"]


def serving_config(tmp_path: Path, **temporal) -> PipelineConfig:
    """Prices, load (lag 1 h, relative), one weather location; paths in tmp_path."""
    return PipelineConfig.model_validate(
        {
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
    )


def hours() -> pd.DatetimeIndex:
    """Every UTC hour of the synthetic store."""
    return pd.date_range(START, END, freq="h", tz="UTC", unit="ns")


def raw_frame() -> pd.DataFrame:
    """Hourly prices and load with daily and weekly shapes."""
    index = hours()
    t = np.arange(len(index), dtype=float)
    return pd.DataFrame(
        {
            "timestamp": index,
            "price_eur_mwh": 80 + 20 * np.sin(t / 24 * 2 * np.pi) + t / 100,
            "load_mw": 15000 + 2000 * np.cos(t / 24 * 2 * np.pi) + (t % 7) * 10,
        }
    )


def weather_frame() -> pd.DataFrame:
    """Hourly temperature at the one location."""
    index = hours()
    t = np.arange(len(index), dtype=float)
    return pd.DataFrame(
        {"timestamp": index, "temperature_2m": 2 + 5 * np.sin(t / 24 * 2 * np.pi)}
    )


def write_raw_store(raw_dir: Path) -> Path:
    """Write the training raw store (prices CSV + weather cache) under ``raw_dir``."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_frame().to_csv(raw_dir / "entsoe_prices.csv", index=False)
    _weather_cache(raw_dir).write(
        "warsaw",
        weather_frame(),
        SOURCE_OPEN_METEO,
        ["temperature_2m"],
        window=(START, END),
    )
    return raw_dir
