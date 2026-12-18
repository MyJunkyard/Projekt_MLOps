"""features/raw.py — read the raw hourly CSV written by ingest."""

import pandas as pd

from src.common.columns import TIMESTAMP_COL


def load_raw_data(path: str) -> pd.DataFrame:
    """Load raw CSV and parse the timestamp column.

    Input contract: the CSV must contain a ``timestamp`` column
    (produced by the ingest stage, alongside ``price_eur_mwh`` and
    optionally ``load_mw`` / ``is_imputed``).

    Args:
        path: Path to the raw CSV file.

    Returns:
        A DataFrame with ``timestamp`` parsed as tz-aware UTC datetime
        (explicitly normalized via ``pd.to_datetime(..., utc=True)``, ns resolution) and
        the remaining columns as written by ingest.
    """
    df = pd.read_csv(path)
    df[TIMESTAMP_COL] = pd.to_datetime(df[TIMESTAMP_COL], utc=True).dt.as_unit("ns")
    return df
