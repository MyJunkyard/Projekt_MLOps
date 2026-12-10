"""Unit tests — common/superset.py (paths, manifest, materialisation hash).

Coverage: path derivation, manifest write/read round-trip, corrupt-manifest
handling, and the materialisation-hash scope (it must not depend on
``features.select``).
"""

from __future__ import annotations

import logging

import pandas as pd
import pytest

from src.common import superset as superset_module
from src.common.superset import (
    build_manifest,
    compute_materialisation_hash,
    existing_manifest_path,
    read_manifest,
    superset_paths,
    write_manifest,
)
from src.config.models import PipelineConfig


def _base_data(tmp_path):
    """Shared minimal data config fragment used by the path/hash tests."""
    return {
        "data": {
            "target_col": "price_eur_mwh",
            "train_end": "2023-12-31",
            "val_end": "2024-01-01",
            "superset_dir": str(tmp_path / "superset") + "/",
        },
        "model": {"type": "sklearn.dummy.DummyRegressor"},
    }


def _minimal_cfg(tmp_path, resolution="hourly"):
    """A minimal PipelineConfig repointed at a temp superset dir."""
    return PipelineConfig.model_validate(
        {
            **_base_data(tmp_path),
            "temporal": {"resolution": resolution, "target_aggregation": "mean"},
        }
    )


class TestSupersetPaths:
    """``superset_paths`` derives the three sibling files of one resolution."""

    def test_parquet_schema_manifest_siblings(self, tmp_path):
        cfg = _minimal_cfg(tmp_path)
        paths = superset_paths(cfg)
        assert paths.parquet == tmp_path / "superset" / "features_hourly.parquet"
        assert paths.schema == tmp_path / "superset" / "features_hourly_schema.json"
        assert paths.manifest == (
            tmp_path / "superset" / "features_hourly_manifest.json"
        )
        assert paths.legacy_manifest == tmp_path / "superset" / "manifest.json"

    def test_resolution_changes_filename(self, tmp_path):
        hourly = superset_paths(_minimal_cfg(tmp_path, "hourly"))
        daily = superset_paths(_minimal_cfg(tmp_path, "daily"))
        assert hourly.parquet.name == "features_hourly.parquet"
        assert daily.parquet.name == "features_daily.parquet"


class TestManifest:
    """Manifest write/read round-trip and corrupt-manifest behaviour."""

    def test_write_read_roundtrip(self, tmp_path):
        cfg = _minimal_cfg(tmp_path)
        paths = superset_paths(cfg)
        paths.ensure_dir()
        frame = pd.DataFrame(
            {
                "timestamp": pd.date_range(
                    "2024-01-01", periods=10, freq="h", tz="UTC"
                ),
                "price_eur_mwh": list(range(10)),
            }
        )
        frame.to_parquet(paths.parquet, index=False)
        from src.common.schema import schema_from_dataframe

        schema_from_dataframe(
            frame, target_col="price_eur_mwh", families={}
        ).save(paths.schema)
        manifest = build_manifest(paths, cfg, raw_csv_path=None)
        write_manifest(paths, manifest)

        assert paths.manifest.exists()
        loaded = read_manifest(paths)
        assert loaded is not None
        assert loaded.n_rows == len(frame)
        assert loaded.n_columns == frame.shape[1]
        assert loaded.resolution == "hourly"
        assert loaded.materialisation_hash
        assert loaded.params_hash
        assert loaded.schema_sha256
        assert loaded.superset_sha256
        assert loaded.git_commit

    def test_corrupt_manifest_returns_none_and_warns(self, tmp_path, caplog):
        cfg = _minimal_cfg(tmp_path)
        paths = superset_paths(cfg)
        paths.ensure_dir()
        paths.parquet.write_text("not a parquet", encoding="utf-8")
        paths.schema.write_text("{}", encoding="utf-8")
        paths.manifest.write_text("{not valid json", encoding="utf-8")
        with caplog.at_level(logging.WARNING, logger="src.common.superset"):
            assert read_manifest(paths) is None
        assert any("corrupt" in r.message.lower() for r in caplog.records)


class TestMaterialisationHash:
    """The materialisation hash is content-scoped, never affected by select."""

    def test_materialisation_hash_ignores_select(self, tmp_path):
        cfg = PipelineConfig.model_validate({**_base_data(tmp_path), "features": {}})
        cfg2 = PipelineConfig.model_validate(
            {
                **_base_data(tmp_path),
                "features": {"select": {"families": ["calendar.basic"]}},
            }
        )
        assert compute_materialisation_hash(cfg) == compute_materialisation_hash(cfg2)

    @staticmethod
    def _aggregation_cfg(tmp_path, resolution, aggregation):
        return PipelineConfig.model_validate(
            {
                **_base_data(tmp_path),
                "temporal": {
                    "resolution": resolution,
                    "target_aggregation": aggregation,
                },
                "features": {"external": {"load": {"enabled": True}}},
            }
        )

    def test_target_aggregation_changes_daily_hash(self, tmp_path):
        """Negative: a load-weighted daily target is different content."""
        mean = self._aggregation_cfg(tmp_path, "daily", "mean")
        weighted = self._aggregation_cfg(tmp_path, "daily", "load_weighted")
        assert compute_materialisation_hash(mean) != compute_materialisation_hash(
            weighted
        )

    def test_target_aggregation_ignored_at_hourly(self, tmp_path):
        """Positive: the setting has no effect at hourly, so neither on the hash."""
        mean = self._aggregation_cfg(tmp_path, "hourly", "mean")
        weighted = self._aggregation_cfg(tmp_path, "hourly", "load_weighted")
        assert compute_materialisation_hash(mean) == compute_materialisation_hash(
            weighted
        )

    def test_disabled_forecast_area_leaves_the_hash(self, tmp_path):
        """Positive: settings of a disabled forecast area are not content."""
        base = PipelineConfig.model_validate(_base_data(tmp_path))
        tuned = PipelineConfig.model_validate(
            {
                **_base_data(tmp_path),
                "features": {"forecast": {"load": {"dev_window_hours": 24}}},
            }
        )
        assert compute_materialisation_hash(base) == compute_materialisation_hash(
            tuned
        )
        assert "forecast" not in superset_module._content_view(base)["features"]

    def test_enabled_forecast_leaf_changes_hash(self, tmp_path):
        """Negative: an enabled forecast leaf is new content."""
        load = {"external": {"load": {"enabled": True}}}
        base = PipelineConfig.model_validate({**_base_data(tmp_path), "features": load})
        enabled = PipelineConfig.model_validate(
            {
                **_base_data(tmp_path),
                "features": {
                    "external": {"load": {"enabled": True}},
                    "forecast": {"load": {"enabled": True}},
                },
            }
        )
        assert compute_materialisation_hash(base) != compute_materialisation_hash(
            enabled
        )

    def test_feature_semantics_version_changes_hash(self, tmp_path, monkeypatch):
        """Negative: same config, new feature semantics = a stale superset."""
        cfg = PipelineConfig.model_validate({**_base_data(tmp_path), "features": {}})
        before = compute_materialisation_hash(cfg)
        monkeypatch.setattr(
            superset_module,
            "FEATURE_SEMANTICS_VERSION",
            superset_module.FEATURE_SEMANTICS_VERSION + 1,
        )
        assert compute_materialisation_hash(cfg) != before


def _write_frame_and_schema(paths):
    """Materialise a tiny parquet + schema sidecar at ``paths``."""
    from src.common.schema import schema_from_dataframe

    paths.ensure_dir()
    frame = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=5, freq="h", tz="UTC"),
            "price_eur_mwh": [1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )
    frame.to_parquet(paths.parquet, index=False)
    schema_from_dataframe(
        frame, target_col="price_eur_mwh", families={}
    ).save(paths.schema)


class TestLegacyManifestFallback:
    """A pre per-resolution ``manifest.json`` is read only when it matches."""

    def test_matching_legacy_manifest_is_read(self, tmp_path, caplog):
        """Positive: an hourly legacy manifest serves the hourly superset."""
        cfg = _minimal_cfg(tmp_path)
        paths = superset_paths(cfg)
        _write_frame_and_schema(paths)
        manifest = build_manifest(paths, cfg, raw_csv_path=None)
        paths.legacy_manifest.write_text(
            manifest.model_dump_json(), encoding="utf-8"
        )
        assert not paths.manifest.exists()
        with caplog.at_level(logging.WARNING, logger="src.common.superset"):
            loaded = read_manifest(paths)
        assert loaded is not None and loaded.resolution == "hourly"
        assert any("legacy" in r.message.lower() for r in caplog.records)

    def test_other_resolution_legacy_manifest_ignored(self, tmp_path):
        """Negative: an hourly legacy manifest never describes the daily one."""
        hourly_cfg = _minimal_cfg(tmp_path, "hourly")
        hourly_paths = superset_paths(hourly_cfg)
        _write_frame_and_schema(hourly_paths)
        hourly_paths.legacy_manifest.write_text(
            build_manifest(hourly_paths, hourly_cfg, raw_csv_path=None)
            .model_dump_json(),
            encoding="utf-8",
        )
        daily_paths = superset_paths(_minimal_cfg(tmp_path, "daily"))
        assert existing_manifest_path(daily_paths) is None
        assert read_manifest(daily_paths) is None

    def test_per_resolution_manifest_wins(self, tmp_path):
        """Positive: the per-resolution file is preferred over the legacy one."""
        cfg = _minimal_cfg(tmp_path)
        paths = superset_paths(cfg)
        _write_frame_and_schema(paths)
        write_manifest(paths, build_manifest(paths, cfg, raw_csv_path=None))
        paths.legacy_manifest.write_text("{corrupt", encoding="utf-8")
        assert existing_manifest_path(paths) == paths.manifest


class TestSupersetHashCoversFeatureTree:
    """The hash covers every feature leaf setting — and never the selection."""

    @pytest.mark.parametrize(
        "features",
        [
            {"target": {"rolling": {"windows": [48]}}},
            {"target": {"recent": {"hours": [1]}}},
            {"calendar": {"holiday_adjacent": {"enabled": True}}},
            {"weather": {"locations": ["krakow"]}},
            {"external": {"generation": {"availability_lag_hours": 2}}},
        ],
    )
    def test_any_leaf_change_changes_hash(self, tmp_path, features):
        """Negative: any leaf setting change invalidates the cache."""
        base = PipelineConfig.model_validate(_base_data(tmp_path))
        changed = PipelineConfig.model_validate(
            {**_base_data(tmp_path), "features": features}
        )
        assert compute_materialisation_hash(base) != compute_materialisation_hash(
            changed
        )

    def test_manifest_records_superset_families(self, tmp_path):
        """Positive: the manifest counts the feature columns per family."""
        from src.common.schema import schema_from_dataframe

        cfg = PipelineConfig.model_validate(_base_data(tmp_path))
        paths = superset_paths(cfg)
        paths.ensure_dir()
        frame = pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC"),
                "price_eur_mwh": [1.0, 2.0, 3.0],
                "hour": [0, 1, 2],
                "month": [1, 1, 1],
                "lag_1h": [None, 1.0, 2.0],
            }
        )
        frame.to_parquet(paths.parquet, index=False)
        schema_from_dataframe(
            frame,
            target_col="price_eur_mwh",
            families={
                "hour": "calendar.basic",
                "month": "calendar.basic",
                "lag_1h": "target.recent",
            },
        ).save(paths.schema)
        manifest = build_manifest(paths, cfg, raw_csv_path=None)
        assert manifest.families == {"calendar.basic": 2, "target.recent": 1}
