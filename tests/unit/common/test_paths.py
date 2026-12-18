"""Tests for ``src.common.paths`` — the raw-data file locations."""

from pathlib import Path

from src.common.paths import raw_manifest, raw_prices_csv


class TestRawPaths:
    def test_files_live_under_the_raw_directory(self):
        """Positive: both helpers join the file name to ``data.raw_path``."""
        assert raw_prices_csv("data/raw/") == Path("data/raw/entsoe_prices.csv")
        assert raw_manifest(Path("data/raw")) == Path("data/raw/manifest.json")
