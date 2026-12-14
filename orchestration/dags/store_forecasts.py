"""Evening collection of the ENTSO-E day-ahead forecasts into the store.

The load and wind/solar forecasts of the next day are published in the
afternoon; collected at 19:00 they are in the store long before the next
morning's forecast run.
"""

from datetime import timedelta

from _cli import DAG_DEFAULTS, STORE_WRITER_POOL, cli_task
from airflow.sdk import DAG

with DAG(
    dag_id="energy_forecast_store_forecasts",
    schedule="0 19 * * *",
    doc_md=__doc__,
    **DAG_DEFAULTS,
) as dag:
    cli_task(
        "store_fetch_forecasts",
        "store",
        "fetch",
        "--forecasts",
        pool=STORE_WRITER_POOL,
        retries=2,
        retry_delay=timedelta(minutes=10),
        execution_timeout=timedelta(minutes=15),
    )
