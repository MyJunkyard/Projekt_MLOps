"""Daily day-ahead forecasts of tomorrow by the three champions.

Runs before the 12:00 gate closure. ``forecast_xgboost`` fetches the inputs
into the information store first (pool ``store_writer``) and is retried while
they are incomplete; ``forecast_lstm`` and ``forecast_tft`` then use the store
as it is (``--no-fetch``). Each writes its snapshot and forecast log under
``data/serving/``, which the API serves.
"""

from datetime import timedelta

from _cli import CONFIGS, DAG_DEFAULTS, STORE_WRITER_POOL, cli_task
from airflow.sdk import DAG

#: Each forecast try, including its store fetch.
FORECAST_TIMEOUT = timedelta(minutes=20)

with DAG(
    dag_id="energy_forecast_daily",
    schedule="45 10 * * *",
    doc_md=__doc__,
    **DAG_DEFAULTS,
) as dag:
    # Three tries, 10 minutes after each failure: with ~9-minute tries the
    # last one ends before ~11:45.
    forecast_xgboost = cli_task(
        "forecast_xgboost",
        "forecast",
        "--model-type",
        "xgboost",
        config=CONFIGS["xgboost"],
        pool=STORE_WRITER_POOL,
        retries=2,
        retry_delay=timedelta(minutes=10),
        execution_timeout=FORECAST_TIMEOUT,
    )
    for model_type in ("lstm", "tft"):
        forecast_xgboost >> cli_task(
            f"forecast_{model_type}",
            "forecast",
            "--model-type",
            model_type,
            "--no-fetch",
            config=CONFIGS[model_type],
            retries=1,
            retry_delay=timedelta(minutes=5),
            execution_timeout=FORECAST_TIMEOUT,
        )
