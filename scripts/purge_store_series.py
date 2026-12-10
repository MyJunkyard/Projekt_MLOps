"""scripts/purge_store_series.py — Remove series written with a wrong definition.

The information store is append-only by design, but records stored by a
reader that was wrong (the generation mapping before 2026-12-10: coal-derived
gas in coal and gas, pumped storage counted twice) must not survive as
"what was known": a refetch would only add the corrected values as
revisions, and as-of reads for earlier decision times would still return the
wrong ones. This script removes every record of the named series (one kind
and source) so the next ``store fetch`` stores them anew.

Every file it changes is first copied to ``{store}/../store_backup_{date}/``
under its relative path. Without ``--apply`` it only reports what it would
remove. First-seen times of the purged series restart at the refetch.

Usage::

    python scripts/purge_store_series.py --series coal_mw gas_mw hydro_mw
    python scripts/purge_store_series.py --series coal_mw gas_mw hydro_mw --apply
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config  # noqa: E402


def purge(
    store_dir: Path,
    kind: str,
    source: str,
    series: list[str],
    apply: bool,
) -> tuple[int, int]:
    """Remove the series' rows from every record file of ``kind``/``source``.

    Returns:
        ``(files changed, rows removed)``.
    """
    root = store_dir / kind / source
    backup = store_dir.parent / f"store_backup_{pd.Timestamp.now():%Y%m%d_%H%M%S}"
    files_changed = rows_removed = 0
    for path in sorted(root.glob("date=*/*.parquet")):
        frame = pd.read_parquet(path)
        drop = frame["series"].isin(series)
        if not drop.any():
            continue
        files_changed += 1
        rows_removed += int(drop.sum())
        print(f"{path.relative_to(store_dir)}: {int(drop.sum())} of {len(frame)} rows")  # noqa: T201
        if not apply:
            continue
        target = backup / path.relative_to(store_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        kept = frame.loc[~drop].reset_index(drop=True)
        if kept.empty:
            path.unlink()
        else:
            temporary = path.with_suffix(".tmp")
            kept.to_parquet(temporary, index=False)
            temporary.replace(path)
    if apply and files_changed:
        print(f"backup: {backup}")  # noqa: T201
    return files_changed, rows_removed


def main(argv: list[str] | None = None) -> None:
    """Parse arguments and purge."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default=None, help="Config YAML.")
    parser.add_argument("--kind", default="actual")
    parser.add_argument("--source", default="entsoe")
    parser.add_argument("--series", nargs="+", required=True)
    parser.add_argument("--apply", action="store_true", help="Really rewrite.")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    store_dir = Path(cfg.serving.forecast.store_dir)
    files, rows = purge(store_dir, args.kind, args.source, args.series, args.apply)
    verb = "removed" if args.apply else "would remove"
    print(f"{verb} {rows} rows in {files} files")  # noqa: T201


if __name__ == "__main__":
    main()
