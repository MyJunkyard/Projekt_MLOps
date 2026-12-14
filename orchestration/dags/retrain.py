"""Weekly retrain of the three production model types.

``ingest`` extends the raw data, ``featurise`` rebuilds the superset (shared by
all three configs). Then, per model type (xgboost, lstm, tft): ``train``
registers a challenger, ``evaluate --challenger`` scores it on the test split,
``promote`` moves the champion alias if the challenger passes the gate. The
model tasks share the ``training`` pool, so one model is in memory at a time.

``monitor`` reports the input drift of the serving default champion in its own
branch: it never blocks or gates a promotion, and a drift only marks the run
failed. ``reload_api`` runs after the three promotions whatever their outcome,
so the API never keeps a stale champion of another type.

Param ``dry_run``: the promotions only print their decision (rehearsals).
"""

import json
import logging
import urllib.request
from datetime import timedelta

from _cli import CONFIGS, DAG_DEFAULTS, MODEL_TYPES, TRAINING_POOL, cli_task
from airflow.sdk import DAG, Param, TriggerRule, task

logger = logging.getLogger(__name__)

#: The API's reload endpoint on the compose network.
API_RELOAD_URL = "http://api:8000/admin/reload"

with DAG(
    dag_id="energy_forecast_retrain",
    schedule="0 3 * * 1",
    doc_md=__doc__,
    params={
        "dry_run": Param(
            False,
            type="boolean",
            description="Promote tasks only print the decision; no alias moves.",
        )
    },
    **DAG_DEFAULTS,
) as dag:
    ingest = cli_task(
        "ingest",
        "ingest",
        execution_timeout=timedelta(hours=2),
        retries=2,
        retry_delay=timedelta(minutes=15),
    )
    featurise = cli_task(
        "featurise", "featurise", execution_timeout=timedelta(minutes=30)
    )
    monitor = cli_task("monitor", "monitor", execution_timeout=timedelta(minutes=30))
    ingest >> featurise >> monitor

    promotions = []
    for rank, model_type in enumerate(MODEL_TYPES):
        # Earlier types first when tasks wait for the training slot.
        priority = len(MODEL_TYPES) - rank
        model_task = {
            "config": CONFIGS[model_type],
            "pool": TRAINING_POOL,
            "priority_weight": priority,
        }
        train = cli_task(
            f"train_{model_type}",
            "train",
            execution_timeout=timedelta(minutes=90),
            **model_task,
        )
        evaluate = cli_task(
            f"evaluate_{model_type}",
            "evaluate",
            "--challenger",
            execution_timeout=timedelta(minutes=30),
            **model_task,
        )
        promote = cli_task(
            f"promote_{model_type}",
            "promote",
            "--model-type",
            model_type,
            "{{ '--dry-run' if params.dry_run else '' }}",
            execution_timeout=timedelta(minutes=30),
            **model_task,
        )
        featurise >> train >> evaluate >> promote
        promotions.append(promote)

    @task(
        trigger_rule=TriggerRule.ALL_DONE,
        retries=2,
        retry_delay=timedelta(minutes=1),
        execution_timeout=timedelta(minutes=10),
    )
    def reload_api() -> None:
        """Make the API load the current champions (``POST /admin/reload``)."""
        request = urllib.request.Request(API_RELOAD_URL, method="POST")
        with urllib.request.urlopen(request, timeout=300) as response:
            health = json.load(response)
        logger.info("API reloaded: %s", json.dumps(health))

    promotions >> reload_api()
