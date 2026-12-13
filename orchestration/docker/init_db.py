"""Create the Airflow metadata database on the compose postgres if it is missing.

Postgres runs its init scripts only on an empty data volume, and the stack's
``pgdata`` volume already holds the MLflow database, so the ``airflow-init``
service creates the database itself. Idempotent: an existing database is left
untouched.
"""

import logging
import os
import sys

import psycopg2
from psycopg2 import sql

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sql_conn import database_url  # noqa: E402

logger = logging.getLogger("airflow-init")

AIRFLOW_DATABASE = "airflow"


def main() -> None:
    """Connect to the server's default database and create ``airflow``."""
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    server_url = database_url(os.environ["POSTGRES_DB"]).replace(
        "postgresql+psycopg2://", "postgresql://"
    )
    connection = psycopg2.connect(server_url)
    connection.autocommit = True  # CREATE DATABASE cannot run in a transaction
    try:
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT 1 FROM pg_database WHERE datname = %s", (AIRFLOW_DATABASE,)
            )
            if cursor.fetchone():
                logger.info("database %s exists", AIRFLOW_DATABASE)
                return
            cursor.execute(
                sql.SQL("CREATE DATABASE {}").format(sql.Identifier(AIRFLOW_DATABASE))
            )
            logger.info("database %s created", AIRFLOW_DATABASE)
    finally:
        connection.close()


if __name__ == "__main__":
    main()
