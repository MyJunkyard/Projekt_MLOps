"""store/model.py — The information store's column contract.

One row per learned value:

========================  ====================================================
``series``                the value's name, using the pipeline's raw column
                          names (``price_eur_mwh``, ``load_mw``, ``wind_mw``,
                          ``flow_de_lu_mw``, ``warsaw__temperature_2m``)
``kind``                  ``actual`` (one true value per hour, possibly
                          revised) or ``forecast`` (one value per issue)
``source``                where it came from (``entsoe``, ``openmeteo_forecast``)
``valid_time``            UTC start of the hour the value describes
``knowledge_time``        UTC time the server received it
``issue_time``            the source's own issue/run time, when it gives one
``value``                 the value (never NaN: a missing value is no row)
========================  ====================================================

A forecast is never stored as an actual, even for hours already past: the
``kind`` says what the value is, and readers ask for the kind they need.
"""

from __future__ import annotations

import pandas as pd

from src.common.columns import TIMESTAMP_COL

KIND_ACTUAL = "actual"
KIND_FORECAST = "forecast"
KINDS = (KIND_ACTUAL, KIND_FORECAST)

#: Store columns, in order.
STORE_COLUMNS = [
    "series",
    "kind",
    "source",
    "valid_time",
    "knowledge_time",
    "issue_time",
    "value",
]

#: Key of one stored version of a value.
VERSION_KEY = ["series", "kind", "source", "valid_time", "knowledge_time"]

_TIME_COLUMNS = ("valid_time", "knowledge_time", "issue_time")


def as_utc(stamp: pd.Timestamp | str) -> pd.Timestamp:
    """A tz-aware UTC timestamp (naive values are taken as UTC)."""
    value = pd.Timestamp(stamp)
    return value.tz_localize("UTC") if value.tzinfo is None else value.tz_convert("UTC")


def to_records(
    frame: pd.DataFrame,
    kind: str,
    source: str,
    knowledge_time: pd.Timestamp,
    issue_time: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Turn a wide hourly frame into store records.

    Args:
        frame: ``timestamp`` (tz-aware UTC hour starts) plus one column per
            series.
        kind: ``actual`` or ``forecast``.
        source: Source name.
        knowledge_time: When the values were received.
        issue_time: The source's issue time, if known.

    Returns:
        Validated records; NaN values are dropped.

    Raises:
        ValueError: If ``frame`` has no ``timestamp`` or the records break the
            contract (:func:`validate_records`).
    """
    if TIMESTAMP_COL not in frame.columns:
        raise ValueError("to_records needs a 'timestamp' column")
    long = frame.melt(id_vars=TIMESTAMP_COL, var_name="series", value_name="value")
    long = long.dropna(subset=["value"])
    records = pd.DataFrame(
        {
            "series": long["series"].astype(str).to_numpy(),
            "kind": kind,
            "source": source,
            "valid_time": pd.to_datetime(long[TIMESTAMP_COL], utc=True).to_numpy(),
            "knowledge_time": as_utc(knowledge_time),
            "issue_time": pd.NaT if issue_time is None else as_utc(issue_time),
            "value": long["value"].astype(float).to_numpy(),
        }
    )
    return validate_records(records)


def validate_records(records: pd.DataFrame) -> pd.DataFrame:
    """Check records against the contract and normalise their dtypes.

    Args:
        records: Candidate store records.

    Returns:
        The records with exactly :data:`STORE_COLUMNS`, UTC ``datetime64[ns]``
        time columns and float values, sorted by the version key.

    Raises:
        ValueError: If a column is missing, a kind is unknown, a value or a
            required time is missing, or a version key repeats.
    """
    missing = [c for c in STORE_COLUMNS if c not in records.columns]
    if missing:
        raise ValueError(f"store records lack column(s) {missing}")
    out = records[STORE_COLUMNS].copy()
    for column in _TIME_COLUMNS:
        out[column] = pd.to_datetime(out[column], utc=True).dt.as_unit("ns")
    out["value"] = out["value"].astype(float)
    out["series"] = out["series"].astype(str)
    out["kind"] = out["kind"].astype(str)
    out["source"] = out["source"].astype(str)
    unknown = sorted(set(out["kind"]) - set(KINDS))
    if unknown:
        raise ValueError(f"unknown store kind(s) {unknown}; expected {list(KINDS)}")
    if out["value"].isna().any():
        raise ValueError("store records must not hold NaN values (drop the row)")
    for column in ("valid_time", "knowledge_time"):
        if out[column].isna().any():
            raise ValueError(f"store records must have a {column}")
    if out.duplicated(subset=VERSION_KEY).any():
        raise ValueError(
            "store records repeat a (series, kind, source, valid_time, "
            "knowledge_time) key"
        )
    return out.sort_values(VERSION_KEY).reset_index(drop=True)
