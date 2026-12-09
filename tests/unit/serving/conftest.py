"""Fixtures of the serving tests."""

import pytest

from tests.unit.serving._synthetic import write_raw_store


@pytest.fixture
def raw_store(tmp_path):
    """The synthetic training raw store under ``tmp_path/raw``."""
    return write_raw_store(tmp_path / "raw")
