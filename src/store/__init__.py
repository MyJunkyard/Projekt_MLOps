"""store/ — The information store: everything the server learns, and when.

Every value is one row of a long table keyed by the hour it describes
(``valid_time``) and the time the server learned it (``knowledge_time``), so
the store answers "what was known at time t" for actuals (prices, load,
generation, flows) and for forecast vintages (weather) alike. See
``docs/stage5_ws4_forecast_endpoint_plan.md`` §2.

Submodules:

- ``model`` — the column contract and the wide → long conversion.
- ``io`` — :class:`~src.store.io.InformationStore`: append-only writes,
  as-of reads, first-seen times and the fetch log.
- ``fetch`` — the network side: ENTSO-E actuals and Open-Meteo forecast
  vintages for the feature lookback (``python -m src store fetch``).
"""

from src.store.io import InformationStore
from src.store.model import (
    KIND_ACTUAL,
    KIND_FORECAST,
    STORE_COLUMNS,
    to_records,
    validate_records,
)

__all__ = [
    "KIND_ACTUAL",
    "KIND_FORECAST",
    "STORE_COLUMNS",
    "InformationStore",
    "to_records",
    "validate_records",
]
