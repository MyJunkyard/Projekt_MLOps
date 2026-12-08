"""Unit tests for the generation-mix ingestion.

Covers ``map_generation_sources`` (PSR-type → ``{source}_mw`` mapping,
MultiIndex flattening, missing-source NaN policy), the year-chunked
``download_generation_mix`` (mocked entsoe-py client), synthetic
generation fallback shapes, and the ``ingest_generation_mix``
cache discipline (hit avoids a second download, manifest provenance).
"""

import json
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from src.config.models import EntsoeConfig, ExternalGenerationConfig
from src.ingestion.entsoe import (
    InvalidBiddingZoneError,
    MissingApiKeyError,
    _as_utc_index,
    _entsoe_query_bounds,
    _resolve_area_tz,
    download_generation_mix,
    generate_synthetic_data,
    generate_synthetic_generation,
    ingest_generation_mix,
    map_generation_sources,
    query_bounds_for,
)

_SOURCES = ["wind", "solar", "coal", "gas", "nuclear", "hydro"]


def _psr_frame(n=24):
    """Mimic an entsoe-py query_generation result (flat columns)."""
    idx = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    return pd.DataFrame(
        {
            "Wind Offshore": np.linspace(100, 200, n),
            "Wind Onshore": np.linspace(300, 400, n),
            "Solar": np.linspace(0, 500, n),
            "Fossil Hard coal": np.linspace(4000, 5000, n),
            "Fossil Gas": np.linspace(1000, 1500, n),
            "Nuclear": np.linspace(6000, 6500, n),
            "Hydro Run-of-river and poundage": np.linspace(800, 900, n),
        },
        index=idx,
    )


def _entsoe_cfg(tmp_start="2024-01-01") -> EntsoeConfig:
    return EntsoeConfig.model_validate(
        {"bidding_zone": "PL", "start_date": tmp_start}
    )


class TestMapGenerationSources:
    def test_require_all_needs_every_matching_column(self):
        """Negative: with require_all a missing production type voids the hour."""
        frame = _psr_frame(2)
        frame.loc[frame.index[1], "Wind Offshore"] = np.nan
        strict = map_generation_sources(frame, ["wind"], require_all=True)
        lenient = map_generation_sources(frame, ["wind"])
        assert np.isnan(strict["wind_mw"].iloc[1])
        assert lenient["wind_mw"].iloc[1] == frame["Wind Onshore"].iloc[1]

    def test_maps_all_sources(self):
        mapped = map_generation_sources(_psr_frame(), _SOURCES)
        # Column order follows the requested source order
        assert list(mapped.columns) == [f"{s}_mw" for s in _SOURCES]
        assert mapped["wind_mw"].notna().all()

    def test_sums_multiple_matching_columns(self):
        """Positive: Wind Offshore + Wind Onshore sum into wind_mw."""
        frame = _psr_frame()
        expected = frame["Wind Offshore"] + frame["Wind Onshore"]
        mapped = map_generation_sources(frame, ["wind"])
        assert mapped["wind_mw"].equals(expected)

    def test_missing_source_becomes_nan_column_with_warning(self, caplog):
        frame = _psr_frame().drop(
            columns=["Nuclear", "Hydro Run-of-river and poundage"]
        )
        with caplog.at_level("WARNING"):
            mapped = map_generation_sources(frame, ["nuclear", "wind"])
        assert mapped["nuclear_mw"].isna().all()
        assert mapped["wind_mw"].notna().all()
        assert "nuclear" in caplog.text.lower()

    def test_multiindex_columns_flattened(self):
        frame = _psr_frame()
        frame.columns = pd.MultiIndex.from_tuples(
            [(c, "Actual Aggregated") for c in frame.columns]
        )
        mapped = map_generation_sources(frame, ["wind"])
        assert mapped["wind_mw"].notna().all()

    def test_unknown_source_raises(self):
        with pytest.raises(ValueError, match="Unknown generation source"):
            map_generation_sources(_psr_frame(), ["banana"])


class TestDownloadGenerationMix:
    def test_query_bounds_use_area_tz_same_instant(self):
        """Bounds are expressed in the area tz without moving the instant.

        entsoe-py truncates in area tz internally; pandas' truncate compares
        bound tzinfo objects, so mixed UTC/fixed-offset bounds raise. The
        same instant converts back to the UTC input exactly.
        """
        area_tz = _resolve_area_tz("PL")
        assert area_tz == "Europe/Warsaw"
        utc_start = pd.Timestamp("2026-01-01", tz="UTC")
        utc_end = pd.Timestamp("2026-10-02 17:30", tz="UTC")
        start, end = _entsoe_query_bounds(utc_start, utc_end, area_tz)
        assert str(start.tzinfo) == area_tz
        assert str(end.tzinfo) == area_tz
        assert start.tz_convert("UTC") == utc_start
        assert end.tz_convert("UTC") == utc_end

    def test_query_bounds_defaults_and_naive_assumed_utc(self):
        """None bounds come from the ingest window; naive inputs are UTC."""
        area_tz = _resolve_area_tz("pl ")
        entsoe = EntsoeConfig.model_validate(
            {"start_date": "2024-01-01", "end_date": "2024-01-31"}
        )
        start, end = query_bounds_for(entsoe, None, None, area_tz)
        assert str(start.tzinfo) == area_tz
        # Local delivery days 2024-01-01..31 (UTC+1)
        assert start.tz_convert("UTC") == pd.Timestamp("2023-12-31 23:00", tz="UTC")
        assert end.tz_convert("UTC") == pd.Timestamp("2024-01-31 22:00", tz="UTC")
        naive_start = pd.Timestamp("2024-03-01 00:00")
        naive_end = pd.Timestamp("2024-03-02 00:00")
        start2, end2 = _entsoe_query_bounds(naive_start, naive_end, area_tz)
        assert start2.tz_convert("UTC") == pd.Timestamp("2024-03-01 00:00", tz="UTC")
        assert end2.tz_convert("UTC") == pd.Timestamp("2024-03-02 00:00", tz="UTC")

    def test_as_utc_index_normalizes_area_tz(self):
        """Area-tz chunk indexes come back as the same instants in UTC."""
        idx = pd.date_range("2024-01-01", periods=3, freq="h", tz="Europe/Warsaw")
        frame = pd.DataFrame({"a": [1.0, 2.0, 3.0]}, index=idx)
        out = _as_utc_index(frame)
        assert str(out.index.tz) == "UTC"
        assert (out.index == idx.tz_convert("UTC")).all()

    def test_area_tz_bounds_survive_dst_spanning_truncate(self):
        """Regression: DST-spanning truncate works with area-tz bounds.

        2026-01-01 (CET, +01:00) .. 2026-10-02 (CEST, +02:00) against a
        Europe/Warsaw index — the exact shape that raised "Both dates must
        have the same UTC offset" with mixed UTC/fixed-offset bounds.
        """
        idx = pd.date_range(
            "2026-01-01", periods=24 * 300, freq="h", tz="Europe/Warsaw"
        )
        df = pd.DataFrame({"a": range(len(idx))}, index=idx)
        start, end = _entsoe_query_bounds(
            pd.Timestamp("2026-01-01", tz="UTC"),
            pd.Timestamp("2026-10-02 17:30", tz="UTC"),
            "Europe/Warsaw",
        )
        # This is entsoe-py's internal call shape: must not raise.
        out = df.truncate(before=start, after=end)
        assert len(out) > 0

    @mock.patch.dict("os.environ", {"ENTSOE_API_KEY": "test-key"}, clear=False)
    @mock.patch("src.ingestion.entsoe.EntsoeClient")
    def test_download_passes_area_tz_bounds_returns_utc(
        self, mock_client_class
    ):
        """Client gets area-tz bounds; our frame timestamp stays UTC."""
        mock_client = mock.MagicMock()
        mock_client_class.return_value = mock_client
        idx = pd.date_range("2024-01-01", periods=24, freq="h", tz="Europe/Warsaw")
        mock_client.query_generation.return_value = pd.DataFrame(
            {"Wind Onshore": np.linspace(100, 200, 24)}, index=idx
        )

        df = download_generation_mix(
            _entsoe_cfg("2024-01-01"),
            ["wind"],
            start=pd.Timestamp("2024-01-01", tz="UTC"),
            end=pd.Timestamp("2024-01-02", tz="UTC"),
        )
        _, kwargs = mock_client.query_generation.call_args
        assert str(kwargs["start"].tzinfo) == "Europe/Warsaw"
        assert str(kwargs["end"].tzinfo) == "Europe/Warsaw"
        # Same instants as the UTC inputs: midnight UTC == 01:00 Warsaw.
        assert kwargs["start"].tz_convert("UTC") == pd.Timestamp(
            "2024-01-01", tz="UTC"
        )
        assert str(df["timestamp"].dt.tz) == "UTC"

    @mock.patch.dict("os.environ", {"ENTSOE_API_KEY": "test-key"}, clear=False)
    @mock.patch("src.ingestion.entsoe.EntsoeClient")
    def test_year_chunking_queries_per_year(self, mock_client_class):
        """Positive: a range spanning two calendar years issues 2 chunk queries."""
        mock_client = mock.MagicMock()
        mock_client_class.return_value = mock_client
        mock_client.query_generation.return_value = _psr_frame(n=24)

        df = download_generation_mix(
            _entsoe_cfg("2023-01-01"),
            _SOURCES,
            start=pd.Timestamp("2023-11-01", tz="UTC"),
            end=pd.Timestamp("2024-02-15", tz="UTC"),
        )
        # One query per calendar year: 2023 and 2024
        assert mock_client.query_generation.call_count == 2
        assert list(df.columns) == [
            "timestamp",
            *[f"{s}_mw" for s in _SOURCES],
        ]
        assert df["timestamp"].is_monotonic_increasing

    @mock.patch.dict("os.environ", {"ENTSOE_API_KEY": "test-key"}, clear=False)
    @mock.patch("src.ingestion.entsoe.EntsoeClient")
    def test_uses_bidding_zone_from_config(self, mock_client_class):
        mock_client = mock.MagicMock()
        mock_client_class.return_value = mock_client
        mock_client.query_generation.return_value = _psr_frame(n=24)

        download_generation_mix(_entsoe_cfg(), _SOURCES)
        args, _ = mock_client.query_generation.call_args
        assert args[0] == "PL"

    @mock.patch.dict("os.environ", {}, clear=True)
    def test_no_api_key_raises(self):
        with pytest.raises(MissingApiKeyError, match="No ENTSO-E API key"):
            download_generation_mix(_entsoe_cfg(), _SOURCES)

    @mock.patch.dict("os.environ", {"ENTSOE_API_KEY": "test-key"}, clear=False)
    @mock.patch("src.ingestion.entsoe.EntsoeClient")
    def test_generation_query_failure_is_not_a_missing_key(
        self, mock_client_class
    ):
        """Negative: generation query errors must propagate, never fall back."""
        mock_client = mock.MagicMock()
        mock_client_class.return_value = mock_client
        mock_client.query_generation.side_effect = ValueError("boom")
        with pytest.raises(ValueError, match="generation query failed") as exc_info:
            download_generation_mix(_entsoe_cfg(), ["wind"])
        assert not isinstance(exc_info.value, MissingApiKeyError)

    def test_invalid_zone_never_falls_back(self, tmp_path):
        """Negative: bad zone raises InvalidBiddingZoneError, no synthetic cache.

        Regression for the production ``PSE`` failure: the generation path
        must not mask a config error as a missing key.
        """
        bad = EntsoeConfig.model_validate(
            {"bidding_zone": "PSE", "start_date": "2024-01-01"}
        )
        with (
            mock.patch.dict("os.environ", {"ENTSOE_API_KEY": "test-key"}),
            pytest.raises(InvalidBiddingZoneError, match="bidding_zone.*PSE"),
        ):
            ingest_generation_mix(
                ExternalGenerationConfig(enabled=True, sources=["wind"]),
                bad,
                tmp_path,
                pd.Timestamp("2024-01-01", tz="UTC"),
                pd.Timestamp("2024-01-02", tz="UTC"),
            )
        assert not (tmp_path / "entsoe" / "generation" / "generation.csv").exists()

    def test_generation_download_refused_without_flag(self, tmp_path):
        """Negative: missing key + allow_synthetic=false raises RuntimeError."""
        cfg = EntsoeConfig.model_validate(
            {
                "bidding_zone": "PL",
                "start_date": "2024-01-01",
                "allow_synthetic": False,
            }
        )
        with (
            mock.patch.dict("os.environ", {}, clear=True),
            pytest.raises(RuntimeError, match="allow_synthetic is false"),
        ):
            ingest_generation_mix(
                ExternalGenerationConfig(enabled=True, sources=["wind"]),
                cfg,
                tmp_path,
                pd.Timestamp("2024-01-01", tz="UTC"),
                pd.Timestamp("2024-01-02", tz="UTC"),
            )

    def test_synthetic_generation_cache_refused_without_flag(self, tmp_path):
        """Negative: synthetic cache entry is refused when flag is false.

        Mirrors the weather-cache policy: a cached SYNTHETIC frame must not
        be reused for real runs unless explicitly opted in.
        """
        from src.ingestion.entsoe import _generation_cache
        from src.ingestion.manifest import SOURCE_SYNTHETIC

        frame = pd.DataFrame(
            {
                "timestamp": pd.date_range(
                    "2024-01-01", periods=48, freq="h", tz="UTC"
                ),
                "wind_mw": np.linspace(100, 200, 48),
            }
        )
        # Seed a synthetic cache entry directly (offline, no network).
        _generation_cache(tmp_path).write(
            "generation",
            frame,
            SOURCE_SYNTHETIC,
            ["wind"],
            extra={"bidding_zone": "PL"},
        )
        cfg = EntsoeConfig.model_validate(
            {
                "bidding_zone": "PL",
                "start_date": "2024-01-01",
                "allow_synthetic": False,
            }
        )
        with pytest.raises(RuntimeError, match="SYNTHETIC"):
            ingest_generation_mix(
                ExternalGenerationConfig(enabled=True, sources=["wind"]),
                cfg,
                tmp_path,
                pd.Timestamp("2024-01-01", tz="UTC"),
                pd.Timestamp("2024-01-02", tz="UTC"),
            )


class TestSyntheticGeneration:
    def test_columns_match_sources(self):
        idx = pd.date_range("2024-01-01", periods=48, freq="h", tz="UTC")
        gen = generate_synthetic_generation(idx, _SOURCES)
        assert list(gen.columns) == [f"{s}_mw" for s in _SOURCES]

    def test_solar_zero_at_night(self):
        """Positive: the synthetic solar shape is physically plausible."""
        idx = pd.date_range("2024-06-01", periods=24, freq="h", tz="UTC")
        gen = generate_synthetic_generation(idx, ["solar"])
        night_hours = [0, 2, 4, 22, 23]
        night_values = gen["solar_mw"].to_numpy()[night_hours]
        assert (night_values == 0.0).all()
        assert gen["solar_mw"].max() > 0

    def test_all_values_non_negative_and_finite(self):
        idx = pd.date_range("2024-01-01", periods=200, freq="h", tz="UTC")
        gen = generate_synthetic_generation(idx, _SOURCES)
        assert (gen >= 0).all().all()
        assert np.isfinite(gen.to_numpy()).all()

    def test_deterministic_with_seed(self):
        idx = pd.date_range("2024-01-01", periods=48, freq="h", tz="UTC")
        gen1 = generate_synthetic_generation(idx, _SOURCES, seed=7)
        gen2 = generate_synthetic_generation(idx, _SOURCES, seed=7)
        pd.testing.assert_frame_equal(gen1, gen2)

    def test_generate_synthetic_data_schema_compatible(self):
        """Positive: fallback stays schema-compatible with generation runs."""
        df = generate_synthetic_data(
            n_hours=48, include_load=True, include_generation=True
        )
        for source in _SOURCES:
            assert f"{source}_mw" in df.columns


class TestIngestGenerationMix:
    def test_download_and_cache_write(self, tmp_path):
        """Positive: first call downloads, persists CSV + manifest, returns source."""
        with (
            mock.patch.dict("os.environ", {"ENTSOE_API_KEY": "k"}, clear=False),
            mock.patch(
                "src.ingestion.entsoe.download_generation_mix"
            ) as mock_dl,
        ):
            mock_dl.return_value = pd.DataFrame(
                {
                    "timestamp": pd.date_range(
                        "2024-01-01", periods=24, freq="h", tz="UTC"
                    ),
                    "wind_mw": np.linspace(100, 200, 24),
                }
            )
            df, source = ingest_generation_mix(
                ExternalGenerationConfig(enabled=True, sources=["wind"]),
                _entsoe_cfg(),
                tmp_path,
                pd.Timestamp("2024-01-01", tz="UTC"),
                pd.Timestamp("2024-01-02", tz="UTC"),
            )
        assert source == "entsoe"
        assert "wind_mw" in df.columns
        manifest = json.loads(
            (tmp_path / "entsoe" / "generation" / "manifest.json").read_text()
        )["generation"]
        assert manifest["source"] == "entsoe"
        assert manifest["generation_sources"] == ["wind"]
        assert manifest["non_null_rows"]["wind_mw"] == 24

    def test_cache_hit_avoids_second_download(self, tmp_path):
        """Positive: a covering manifest entry means zero additional calls."""
        frame = pd.DataFrame(
            {
                "timestamp": pd.date_range(
                    "2024-01-01", periods=48, freq="h", tz="UTC"
                ),
                "wind_mw": np.linspace(100, 200, 48),
            }
        )
        with (
            mock.patch.dict("os.environ", {"ENTSOE_API_KEY": "k"}, clear=False),
            mock.patch(
                "src.ingestion.entsoe.download_generation_mix",
                return_value=frame,
            ) as mock_dl,
        ):
            ingest_generation_mix(
                ExternalGenerationConfig(enabled=True, sources=["wind"]),
                _entsoe_cfg(),
                tmp_path,
                pd.Timestamp("2024-01-01", tz="UTC"),
                pd.Timestamp("2024-01-02", tz="UTC"),
            )
            assert mock_dl.call_count == 1

            # Second call: same range → cache hit, no new download
            df2, source2 = ingest_generation_mix(
                ExternalGenerationConfig(enabled=True, sources=["wind"]),
                _entsoe_cfg(),
                tmp_path,
                pd.Timestamp("2024-01-01", tz="UTC"),
                pd.Timestamp("2024-01-02", tz="UTC"),
            )
            assert mock_dl.call_count == 1
            assert source2 == "entsoe"
            # The cached 48h are clipped to the requested window (inclusive).
            assert len(df2) == 25
            assert df2["timestamp"].max() == pd.Timestamp("2024-01-02", tz="UTC")

    def test_cache_hit_drops_sources_removed_from_config(self, tmp_path):
        """Positive: a cache wider than the config returns only wanted cols.

        A stale cache written before a source was dropped (e.g. 'nuclear'
        removed from ``features.external.generation.sources``) must not leak its
        all-NaN column back into the frame — ``data.drop_long_gaps`` would
        then delete every row at ingest.
        """
        wide = pd.DataFrame(
            {
                "timestamp": pd.date_range(
                    "2024-01-01", periods=48, freq="h", tz="UTC"
                ),
                "wind_mw": np.linspace(100, 200, 48),
                "nuclear_mw": np.nan,  # stale column from an older config
            }
        )
        with (
            mock.patch.dict("os.environ", {"ENTSOE_API_KEY": "k"}, clear=False),
            mock.patch(
                "src.ingestion.entsoe.download_generation_mix",
                return_value=wide,
            ) as mock_dl,
        ):
            # First call writes the wider cache (sources listed as given).
            ingest_generation_mix(
                ExternalGenerationConfig.model_validate(
                    {"enabled": True, "sources": ["wind", "nuclear"]}
                ),
                _entsoe_cfg(),
                tmp_path,
                pd.Timestamp("2024-01-01", tz="UTC"),
                pd.Timestamp("2024-01-02", tz="UTC"),
            )
            # Second call with 'nuclear' dropped from the config: cache hit
            # must return only the configured columns.
            df, source = ingest_generation_mix(
                ExternalGenerationConfig(enabled=True, sources=["wind"]),
                _entsoe_cfg(),
                tmp_path,
                pd.Timestamp("2024-01-01", tz="UTC"),
                pd.Timestamp("2024-01-02", tz="UTC"),
            )
            assert mock_dl.call_count == 1
        assert source == "entsoe"
        assert list(df.columns) == ["timestamp", "wind_mw"]
        assert "nuclear_mw" not in df.columns

    def test_no_api_key_falls_back_to_synthetic(self, tmp_path):
        """Positive: no API key + explicit opt-in → synthetic frame cached."""
        cfg = EntsoeConfig.model_validate(
            {
                "bidding_zone": "PL",
                "start_date": "2024-01-01",
                "allow_synthetic": True,
            }
        )
        with mock.patch.dict("os.environ", {}, clear=True):
            df, source = ingest_generation_mix(
                ExternalGenerationConfig(enabled=True, sources=["wind", "solar"]),
                cfg,
                tmp_path,
                pd.Timestamp("2024-01-01", tz="UTC"),
                pd.Timestamp("2024-01-03", tz="UTC"),
            )
        assert source == "synthetic"
        # Column order follows ExternalGenerationConfig.sources (sorted by validator)
        assert list(df.columns) == ["timestamp", "solar_mw", "wind_mw"]
        manifest = json.loads(
            (tmp_path / "entsoe" / "generation" / "manifest.json").read_text()
        )["generation"]
        assert manifest["source"] == "synthetic"
        # Manifest stores the sorted sources
        assert manifest["generation_sources"] == ["solar", "wind"]
