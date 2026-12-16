"""common/atomic.py — Write files so readers never see a partial one.

Every artifact a later stage reads (the superset, its schema and manifest,
the raw CSVs, the input snapshots, the information store) is written to a
temporary file next to its target and renamed into place. A process killed
mid-write (e.g. by a scheduler's timeout) leaves the previous file intact,
and two writers of the same path never mix their bytes: each writes its own
temporary file and the last rename wins whole.
"""

import os
import uuid
from collections.abc import Callable
from pathlib import Path

import pandas as pd


def temporary_path(path: Path) -> Path:
    """A unique hidden temporary name in ``path``'s directory (``.tmp`` suffix)."""
    return path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")


def replace_atomically(path: str | Path, write: Callable[[Path], object]) -> Path:
    """Run ``write`` into a temporary file, then rename it to ``path``.

    Args:
        path: The target file (its directory is created).
        write: Writes the content to the path it is given.

    Returns:
        The target path.

    Raises:
        Exception: Whatever ``write`` raised; the target is unchanged and the
            temporary file removed.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = temporary_path(target)
    try:
        write(temporary)
        os.replace(temporary, target)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return target


def write_parquet_atomic(frame: pd.DataFrame, path: str | Path, **kwargs) -> Path:
    """``frame.to_parquet(path, **kwargs)``, atomically."""
    return replace_atomically(path, lambda tmp: frame.to_parquet(tmp, **kwargs))


def write_csv_atomic(frame: pd.DataFrame, path: str | Path, **kwargs) -> Path:
    """``frame.to_csv(path, **kwargs)``, atomically."""
    return replace_atomically(path, lambda tmp: frame.to_csv(tmp, **kwargs))


def write_text_atomic(text: str, path: str | Path, encoding: str = "utf-8") -> Path:
    """``Path(path).write_text(text)``, atomically."""
    return replace_atomically(path, lambda tmp: tmp.write_text(text, encoding=encoding))
