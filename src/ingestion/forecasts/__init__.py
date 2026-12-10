"""ingestion/forecasts — training history of the day-ahead forecast features.

The ``features.forecast.*`` leaves read forecasts *for* the target hour:

- Open-Meteo Previous Runs weather (:mod:`.previous_runs`), the value of the
  pinned model predicted ``lead_days`` × 24 h before the hour;
- the ENTSO-E day-ahead total load forecast (:mod:`.load_forecast`).

Ingest downloads them into caches under ``<raw_dir>/forecasts/``
(:mod:`.cache`); featurise reads the caches strictly offline. The live
serving path fetches the same series into the information store.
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
