"""Availability probe: when do the ENTSO-E actuals and forecasts arrive?

Every 15 minutes from 09:00 to 12:45 the last two days of ENTSO-E actuals and
day-ahead forecasts are fetched into the store, whose fetch log records what
was available at each time (``scripts/availability_report.py``).
"""

from datetime import timedelta

from _cli import DAG_DEFAULTS, STORE_WRITER_POOL, cli_task
from airflow.sdk import DAG

with DAG(
    dag_id="energy_forecast_store_probe",
    schedule="*/15 9-12 * * *",
    doc_md=__doc__,
    **DAG_DEFAULTS,
) as dag:
    # No retry: the next probe follows in 15 minutes.
    cli_task(
        "store_fetch_probe",
        "store",
        "fetch",
        "--actuals",
        "--forecasts",
        "--days",
        "2",
        pool=STORE_WRITER_POOL,
        retries=0,
        execution_timeout=timedelta(minutes=12),
    )
