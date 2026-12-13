"""Print the Airflow metadata-database URL for ``..._SQL_ALCHEMY_CONN_CMD``.

The password is read from the compose secret file, so it never appears in the
container environment or in ``docker inspect``. Usage::

    python sql_conn.py [DATABASE]   # default: airflow
"""

import os
import sys
from urllib.parse import quote

PASSWORD_FILE = "/run/secrets/postgres_password"
HOST = "postgres:5432"


def database_url(database: str) -> str:
    """The psycopg2 URL of ``database`` on the compose postgres service.

    Args:
        database: Database name.

    Returns:
        ``postgresql+psycopg2://USER:PASSWORD@postgres:5432/DATABASE`` with the
        user and password URL-quoted.
    """
    user = os.environ["POSTGRES_USER"]
    with open(PASSWORD_FILE, encoding="utf-8") as handle:
        password = handle.read().strip()
    return (
        f"postgresql+psycopg2://{quote(user, safe='')}:{quote(password, safe='')}"
        f"@{HOST}/{database}"
    )


if __name__ == "__main__":
    sys.stdout.write(database_url(sys.argv[1] if len(sys.argv) > 1 else "airflow"))
