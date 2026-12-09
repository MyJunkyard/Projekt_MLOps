"""store/main.py — ``python -m src store fetch`` entry point."""

from __future__ import annotations

import logging

from src.common.logsetup import setup_logging
from src.config import load_config
from src.store.fetch import FetchSummary, fetch_groups, run_fetch
from src.store.io import InformationStore

MODULE_LOGGER_NAME = "src.store.main"
logger = logging.getLogger(MODULE_LOGGER_NAME)


def fetch_main(
    actuals: bool = True,
    weather: bool = True,
    forecasts: bool = True,
    days: int | None = None,
) -> FetchSummary:
    """Fetch the configured inputs into ``serving.forecast.store_dir``.

    Args:
        actuals: Fetch the ENTSO-E actuals.
        weather: Fetch the Open-Meteo forecast-API vintages.
        forecasts: Fetch the ENTSO-E day-ahead forecasts (when
            ``serving.forecast.collect_entsoe_forecasts``).
        days: Fetch only the last ``days`` days (the availability probe)
            instead of the feature lookback.

    Returns:
        The run's :class:`~src.store.fetch.FetchSummary`.
    """
    cfg = load_config()
    # Package loggers by explicit name; the downloaders log under
    # src.ingestion.
    setup_logging(cfg.logging, logger_name="src.store")
    setup_logging(cfg.logging, logger_name="src.ingestion")
    logger.info("Stage: store fetch")
    store = InformationStore(cfg.serving.forecast.store_dir)
    groups = fetch_groups(cfg, actuals=actuals, weather=weather, forecasts=forecasts)
    summary = run_fetch(cfg, store, groups, days=days)
    failed = summary.log.loc[summary.log["status"] != "ok", "group"].tolist()
    if failed:
        logger.error("Store fetch finished with failed groups: %s", failed)
    else:
        logger.info(
            "Store fetch complete: %d groups, %d new values",
            len(summary.log),
            int(summary.log["rows_written"].sum()),
        )
    return summary
