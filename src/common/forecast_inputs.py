"""common/forecast_inputs.py — the forecast series a feature build reads.

Ingest fills it from the forecast caches (``ingestion.forecasts``), serving
from the information store; ``features.forecast`` reads it.
"""

from dataclasses import dataclass, field

import pandas as pd


@dataclass(frozen=True)
class ForecastInputs:
    """The forecast series a feature build reads.

    Attributes:
        weather: Location → hourly frame (``timestamp`` + one column per
            forecast variable); empty without ``forecast.weather``.
        load: Hourly frame (``timestamp``, ``load_mw``) of the day-ahead load
            forecast; ``None`` without ``forecast.load``.
    """

    weather: dict[str, pd.DataFrame] = field(default_factory=dict)
    load: pd.DataFrame | None = None
