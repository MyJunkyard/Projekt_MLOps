r"""scripts/weather_source_gap.py — forecast-API "recent past" vs the archive.

Usage (from the repository root, venv active, network)::

    python scripts/weather_source_gap.py
    python scripts/weather_source_gap.py --config configs/production.yaml --past-days 92

Training features read Open-Meteo **archive** values (reanalysis) up to the
cutoff. A live day-ahead forecast cannot: the archive lags behind real time.
The serving stand-in is the **forecast** API with ``past_days`` (short-lead
model values for hours already past). This script measures both facts:

1. **Archive delay** — the newest hour the archive returns with values, per
   location, against the current hour.
2. **Source gap** — on the hours both sources cover, per location and
   variable: bias (forecast − archive), MAE, MAE relative to the archive's
   standard deviation, and correlation.

Locations and variables come from ``features.weather`` of ``--config``.
Nothing is written unless ``--out`` is given.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import requests  # noqa: E402

from src.config.loader import load_config  # noqa: E402
from src.ingestion.weather.locations import validate_location  # noqa: E402
from src.ingestion.weather.openmeteo import (  # noqa: E402
    REQUEST_TIMEOUT_SECONDS,
    download_weather,
    parse_hourly_response,
)

MODULE_LOGGER_NAME = "scripts.weather_source_gap"
logger = logging.getLogger(MODULE_LOGGER_NAME)

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"


def build_parser() -> argparse.ArgumentParser:
    """Command-line interface."""
    parser = argparse.ArgumentParser(
        prog="weather_source_gap",
        description="Compare Open-Meteo forecast-API past hours with the archive.",
    )
    parser.add_argument("--config", default=None, help="Config (default params.yaml).")
    parser.add_argument("--past-days", type=int, default=92, help="1..92.")
    parser.add_argument("--out", type=Path, default=None, help="Optional CSV.")
    return parser


def download_forecast_past(
    location: str, variables: Sequence[str], past_days: int
) -> pd.DataFrame:
    """Hourly forecast-API values for the last ``past_days`` days (UTC)."""
    latitude, longitude = validate_location(location)
    params: dict[str, str | int | float] = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": ",".join(variables),
        "past_days": past_days,
        "forecast_days": 1,
        "timezone": "UTC",
    }
    response = requests.get(
        FORECAST_URL,
        params=params,
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    return parse_hourly_response(response.json(), location, variables)


def main(argv: Sequence[str] | None = None) -> int:
    """Download both sources per location and print the delay and gap tables."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    cfg = load_config(args.config)
    weather = cfg.features.weather
    now = pd.Timestamp.now(tz="UTC").floor("h")
    delays, rows = [], []
    for location in weather.locations:
        forecast = download_forecast_past(location, weather.variables, args.past_days)
        forecast = forecast[forecast["timestamp"] <= now]
        start = forecast["timestamp"].min()
        archive = download_weather(location, weather.variables, start, now)
        filled = archive.dropna(subset=list(weather.variables), how="all")
        last = filled["timestamp"].max()
        delays.append(
            {
                "location": location,
                "archive_last_hour": last,
                "delay_h": (now - last) / pd.Timedelta(hours=1),
            }
        )
        both = forecast.merge(archive, on="timestamp", suffixes=("_fc", "_ar"))
        for variable in weather.variables:
            pair = both[[f"{variable}_fc", f"{variable}_ar"]].dropna()
            fc = pair[f"{variable}_fc"].to_numpy()
            ar = pair[f"{variable}_ar"].to_numpy()
            diff = fc - ar
            std = float(np.std(ar))
            rows.append(
                {
                    "location": location,
                    "variable": variable,
                    "n_hours": len(pair),
                    "bias": float(diff.mean()),
                    "mae": float(np.abs(diff).mean()),
                    "mae_over_std": float(np.abs(diff).mean() / std) if std else np.nan,
                    "corr": float(np.corrcoef(fc, ar)[0, 1]) if std else np.nan,
                }
            )
    gap = pd.DataFrame(rows)
    by_variable = gap.groupby("variable")[
        ["bias", "mae", "mae_over_std", "corr"]
    ].mean()
    sys.stdout.write(
        f"\nNow: {now}\n\nArchive delay\n"
        + pd.DataFrame(delays).to_string(index=False)
        + "\n\nForecast API (past hours) - archive, per location\n"
        + gap.to_string(index=False, float_format="%.3g")
        + "\n\nMean over locations\n"
        + by_variable.to_string(float_format="%.3g")
        + "\n"
    )
    if args.out is not None:
        gap.to_csv(args.out, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
