"""common/paths.py — Locations of the raw-data files under ``data.raw_path``.

Ingest writes these files; featurise, serving and the training provenance
read them. The feature superset has its own helper,
:func:`src.common.superset.superset_paths`.
"""

from pathlib import Path

#: The hourly raw price frame written by ingest.
RAW_PRICES_FILE = "entsoe_prices.csv"

#: Provenance manifest of the raw price frame.
RAW_MANIFEST_FILE = "manifest.json"


def raw_prices_csv(raw_path: str | Path) -> Path:
    """Return the path of the raw price CSV.

    Args:
        raw_path: The raw-data directory (``data.raw_path``).

    Returns:
        ``{raw_path}/entsoe_prices.csv``.
    """
    return Path(raw_path) / RAW_PRICES_FILE


def raw_manifest(raw_path: str | Path) -> Path:
    """Return the path of the raw-data manifest.

    Args:
        raw_path: The raw-data directory (``data.raw_path``).

    Returns:
        ``{raw_path}/manifest.json``.
    """
    return Path(raw_path) / RAW_MANIFEST_FILE
