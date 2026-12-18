"""ingestion/manifest.py — Raw-data persistence and provenance manifest."""

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.common.atomic import write_csv_atomic, write_text_atomic
from src.common.columns import TIMESTAMP_COL
from src.common.errors import SyntheticDataRefusedError
from src.common.paths import raw_manifest

MODULE_LOGGER_NAME = "src.ingestion.manifest"
logger = logging.getLogger(MODULE_LOGGER_NAME)

#: Provenance ``source`` values recorded in manifests.
#: ``"synthetic"`` marks generated substitute data; a run
#: mixing synthetic with real sources is rejected (see
#: :func:`ensure_consistent_sources`).
SOURCE_ENTSOE = "entsoe"
SOURCE_OPEN_METEO = "open-meteo"
SOURCE_SYNTHETIC = "synthetic"


def write_manifest(
    raw_path: str,
    df: pd.DataFrame,
    sha256_hash: str | None = None,
    imputation_stats: dict | None = None,
    source: str | None = None,
) -> None:
    """Write a data manifest JSON file with download metadata.

    The manifest records the integrity hash, row counts, and — when
    ``imputation_stats`` is provided — how many rows were imputed vs.
    dropped, so that every run's data-quality story is auditable. If
    ``sha256_hash`` is supplied it is used directly (this is the on-disk
    file hash from ``save_raw_data``), so the manifest and the printed
    summary reference the same file.

    Args:
        raw_path: Path to the raw data directory.
        df: The raw DataFrame that was saved. Must have a ``timestamp``
            column (used for the ``date_range`` manifest entry).
        sha256_hash: SHA256 of the saved CSV file. Computed from the
            DataFrame if not provided.
        imputation_stats: Optional dict with imputation statistics
            (``n_imputed``, ``n_unfilled``, ``max_gap_periods``,
            ``fill_method``, ``freq``).
        source: Optional provenance tag (``SOURCE_ENTSOE`` /
            ``SOURCE_OPEN_METEO`` / ``SOURCE_SYNTHETIC``) recorded as the
            manifest's ``source`` field.
    """
    path_obj = Path(raw_path)
    path_obj.mkdir(parents=True, exist_ok=True)

    if sha256_hash is None:
        # Compute SHA256 of the DataFrame content
        csv_bytes = df.to_csv(index=False).encode("utf-8")
        sha256_hash = hashlib.sha256(csv_bytes).hexdigest()

    manifest = {
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "date_range": [
            df[TIMESTAMP_COL].min().isoformat(),
            df[TIMESTAMP_COL].max().isoformat(),
        ],
        "row_count": len(df),
        "sha256": sha256_hash,
    }

    if source:
        manifest["source"] = source

    if imputation_stats:
        manifest["n_imputed_rows"] = imputation_stats.get("n_imputed", 0)
        manifest["n_dropped_rows"] = imputation_stats.get("n_dropped_rows", 0)
        # fill_gaps reports "n_unfilled"; main() may normalize it to
        # "n_unfilled_rows" after deciding what dropna() removes.
        manifest["n_unfilled_rows"] = imputation_stats.get(
            "n_unfilled_rows",
            imputation_stats.get("n_unfilled", 0),
        )
        # Rows before the first value of a late-starting series (kept, NaN).
        manifest["n_unpublished_rows"] = imputation_stats.get("n_unpublished", 0)
        manifest["max_gap_periods"] = imputation_stats.get("max_gap_periods", 2)
        manifest["fill_method"] = imputation_stats.get("fill_method", "ffill")
        manifest["freq"] = imputation_stats.get("freq", "h")

    manifest_path = raw_manifest(path_obj)
    write_text_atomic(json.dumps(manifest, indent=2), manifest_path)

    logger.info("Manifest written to %s", manifest_path)


def ensure_consistent_sources(sources: dict[str, str]) -> None:
    """Reject runs that mix real and synthetic data sources.

    Policy: an all-synthetic run is a valid
    offline mode (tests, explicit offline dev runs); mixing synthetic
    with real data would train on fabricated correlations and is refused
    outright.

    Args:
        sources: Mapping of dataset name (e.g. ``"entsoe"``,
            ``"weather/warsaw"``) to its manifest ``source`` value.

    Raises:
        SyntheticDataRefusedError: If at least one dataset is synthetic and at least
            one is real.
    """
    synthetic = sorted(
        name for name, value in sources.items() if value == SOURCE_SYNTHETIC
    )
    real = sorted(
        name for name, value in sources.items() if value != SOURCE_SYNTHETIC
    )
    if synthetic and real:
        raise SyntheticDataRefusedError(
            "Run mixes real and synthetic data sources — refusing to "
            f"continue. synthetic: {synthetic}; real: {real}. Fix the "
            "failing download, or explicitly allow synthetic data for the "
            "affected dataset (e.g. features.weather.allow_synthetic) so "
            "the whole run is consistent."
        )
    logger.debug("Data sources consistent: %s", sources)


def save_raw_data(df: pd.DataFrame, path: str) -> str:
    """Save raw data to CSV, log a summary, and return the on-disk SHA256.

    Args:
        df: DataFrame to save. Must have a ``timestamp`` column (used
            for the logged data-range summary).
        path: Target CSV path.

    Returns:
        The SHA256 hex digest of the on-disk file. Callers should pass this
        to ``write_manifest`` so the manifest and the logged summary come
        from the same source.
    """
    path_obj = Path(path)
    path_obj.parent.mkdir(parents=True, exist_ok=True)

    write_csv_atomic(df, path_obj, index=False)

    # Compute SHA256 of the on-disk file
    sha256_hash = hashlib.sha256(path_obj.read_bytes()).hexdigest()

    logger.info("Saved %s", path_obj)
    logger.info("Saved %s rows", f"{len(df):,}")
    logger.info(
        "Data range: %s to %s",
        df[TIMESTAMP_COL].min(),
        df[TIMESTAMP_COL].max(),
    )
    logger.info("SHA256: %s", sha256_hash)
    return sha256_hash
