"""DataFrame-schema contract tests.

Executable pin of ``docs/contracts.md`` §3 — the stage-boundary
DataFrame schema. Each class runs one producer and asserts the output
contract, so a change to one stage that silently breaks a consumer
fails here first.

Boundaries covered:

1. ``TestIngestOutputContract`` — ``ingestion.main.main()`` output:
   ``data/raw/entsoe_prices.csv`` + ``manifest.json``.
2. ``TestFeaturiseOutputContract`` — ``features.build.build_features()`` +
   ``materialize_superset()`` output: the superset parquet, its
   ``FeatureSchema`` sidecar and manifest.
3. ``TestTrainInputContract`` — ``training.loader.load_superset_features()``
   arrays vs ``resolve_selection`` / ``get_split_masks``.

All tests are fully offline: ENTSO-E downloads are mocked (or the API
key is blanked so the synthetic fallback runs), and weather frames are
built in memory — ``pytest`` never touches the network.
"""

import hashlib
import json
import os
from contextlib import ExitStack
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from src.common.schema import ColumnRole, FeatureSchema
from src.common.selection import drop_selected_nan_rows, resolve_selection
from src.common.splits import get_split_masks
from src.config.models import FeatureSelection, PipelineConfig
from src.features.build import build_features
from src.features.main import train_split
from src.ingestion.main import main as ingest_main
from src.training.loader import load_superset_features

#: Market timezone of the PL bidding zone.
TZ = "Europe/Warsaw"

# ---------------------------------------------------------------------------
# Contract vocabulary (docs/contracts.md §3)
# ---------------------------------------------------------------------------

CALENDAR_COLUMNS = [
    "hour",
    "day_of_week",
    "month",
    "week_of_year",
    "is_holiday",
    "is_workday",
    "days_to_next_holiday",
    "days_since_last_holiday",
    "is_long_weekend",
]
WEATHER_VARIABLES = ["temperature_2m", "wind_speed_100m"]
GENERATION_SOURCES = ["wind", "solar"]
NEIGHBOURS = ["CZ", "DE_LU"]
FLOW_COLUMNS = {"flow_cz_mw", "flow_de_lu_mw"}
RECENT_HOURS = [0, 23]
ROLLING_WINDOWS = [24]

#: Settings of every observed external/weather series in these configs.
OBSERVED_SETTINGS = {
    "recent_hours": [0],
    "rolling_windows": [24],
    "seasonal": {"fresh": True, "weekly": False},
}

#: Columns every superset carries besides the features.
BASE_COLUMNS = {
    "timestamp",
    "delivery_date",
    "slot",
    "price_eur_mwh",
    "is_imputed",
    "is_dst_filled",
}


def _observed(source: str) -> set[str]:
    """Feature names of one observed series under ``OBSERVED_SETTINGS``."""
    return {
        f"{source}_recent_0h",
        f"{source}_rolling_mean_24h",
        f"{source}_seasonal_fresh",
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _merge(*sections: dict[str, Any]) -> dict[str, Any]:
    """Deep-merge feature sections (two leaves of one area share a key)."""
    merged: dict[str, Any] = {}
    for section in sections:
        for key, value in section.items():
            if isinstance(value, dict) and isinstance(merged.get(key), dict):
                merged[key] = _merge(merged[key], value)
            else:
                merged[key] = value
    return merged


def _make_config(
    *feature_sections: dict[str, Any],
    raw_path=None,
    superset_dir=None,
    include_load=True,
    add_is_imputed=True,
    allow_synthetic=False,
):
    """Minimal valid PipelineConfig; every feature leaf defaults to off.

    ``feature_sections`` (e.g. ``_calendar_flags()``) are deep-merged into
    the ``features`` tree, so each test states exactly the leaves whose
    contract it pins. ``include_load`` enables ``features.external.load``
    — the switch that makes ingest acquire load and featurise align it.
    ``raw_path`` and ``superset_dir`` belong to ``data``.
    """
    data = {
        "target_col": "price_eur_mwh",
        "train_end": "2023-06-05",
        "val_end": "2023-06-08",
        "add_is_imputed_flag": add_is_imputed,
        "entsoe": {
            "bidding_zone": "PL",
            "start_date": "2023-06-01",
            "allow_synthetic": allow_synthetic,
        },
    }
    if raw_path is not None:
        data["raw_path"] = str(raw_path)
    if superset_dir is not None:
        data["superset_dir"] = str(superset_dir)
    features = _merge(
        {"external": {"load": {"enabled": include_load, **OBSERVED_SETTINGS}}},
        *feature_sections,
    )
    return PipelineConfig.model_validate(
        {
            "data": data,
            "features": features,
            "model": {"type": "sklearn.dummy.DummyRegressor"},
        }
    )


def _calendar_flags() -> dict[str, Any]:
    return {
        "calendar": {
            "basic": {"enabled": True},
            "holiday_adjacent": {"enabled": True},
        }
    }


def _lags_flags() -> dict[str, Any]:
    return {
        "target": {
            "recent": {"enabled": True, "hours": RECENT_HOURS},
            "rolling": {"enabled": True, "windows": ROLLING_WINDOWS},
            "seasonal": {"enabled": True, "weekly": False},
        }
    }


def _derivative_flags() -> dict[str, Any]:
    return {
        "target": {
            "derivative": {"enabled": True, "order": [1, 2], "smooth_windows": [3]}
        }
    }


def _weather_flags() -> dict[str, Any]:
    return {
        "weather": {
            "variables": WEATHER_VARIABLES,
            "locations": ["warsaw"],
            "allow_synthetic": False,
            "level": {"enabled": True, **OBSERVED_SETTINGS},
        }
    }


def _weather_derivative_flags() -> dict[str, Any]:
    return {
        "weather": {
            "derivative": {
                "enabled": True,
                "variables": ["wind_speed_100m"],
                "order": [1],
                "smooth_windows": [3],
            }
        }
    }


def _cross_border_flags() -> dict[str, Any]:
    return {
        "external": {
            "cross_border": {
                "enabled": True,
                "neighbours": NEIGHBOURS,
                **OBSERVED_SETTINGS,
            }
        }
    }


def _generation_flags() -> dict[str, Any]:
    return {
        "external": {
            "generation": {
                "enabled": True,
                "sources": GENERATION_SOURCES,
                **OBSERVED_SETTINGS,
            }
        }
    }


def _raw_df(
    n=400,
    start="2023-06-01",
    *,
    include_load=True,
    include_generation=False,
    include_flows=False,
    include_imputed=True,
):
    """Frame matching the ingest-output contract (docs/contracts.md §3)."""
    timestamps = pd.date_range(start=start, periods=n, freq="h", tz="UTC")
    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "price_eur_mwh": np.linspace(40.0, 60.0, n),
        }
    )
    if include_load:
        df["load_mw"] = np.linspace(9_000.0, 11_000.0, n)
    if include_generation:
        df["wind_mw"] = np.linspace(500.0, 2_500.0, n)
        df["solar_mw"] = np.linspace(0.0, 1_500.0, n)
    if include_flows:
        df["flow_cz_mw"] = np.linspace(-800.0, 400.0, n)
        df["flow_de_lu_mw"] = np.linspace(600.0, -1_200.0, n)
    if include_imputed:
        df["is_imputed"] = False
    return df


def _weather_frames(raw):
    """Synthetic tz-aware weather for ``warsaw`` over ``raw``'s timestamps."""
    n = len(raw)
    return {
        "warsaw": pd.DataFrame(
            {
                "timestamp": raw["timestamp"].reset_index(drop=True),
                "temperature_2m": np.linspace(-5.0, 25.0, n),
                "wind_speed_100m": np.linspace(1.0, 12.0, n),
            }
        )
    }


def _download_frame(include_load=True, n=96):
    """What the (mocked) price download returns: a contiguous hourly grid."""
    timestamps = pd.date_range("2023-06-01", periods=n, freq="h", tz="UTC")
    frame = pd.DataFrame(
        {
            "timestamp": timestamps,
            "price_eur_mwh": np.linspace(40.0, 60.0, n),
        }
    )
    if include_load:
        frame["load_mw"] = np.linspace(9_000.0, 11_000.0, n)
    return frame


def _flows_frame(n=96):
    """What the (mocked) flow download returns: signed net imports."""
    timestamps = pd.date_range("2023-06-01", periods=n, freq="h", tz="UTC")
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "flow_cz_mw": np.linspace(-800.0, 400.0, n),
            "flow_de_lu_mw": np.linspace(600.0, -1_200.0, n),
        }
    )


def _generation_frame(n=96):
    """What the (mocked) generation download returns, same hourly grid."""
    timestamps = pd.date_range("2023-06-01", periods=n, freq="h", tz="UTC")
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "wind_mw": np.linspace(500.0, 2_500.0, n),
            "solar_mw": np.linspace(0.0, 1_500.0, n),
        }
    )


def _run_ingest(cfg, *, natural=False):
    """Run ``ingestion.main.main()``; return the raw CSV path.

    The ENTSOE_API_KEY is blanked so a key in the developer environment
    can never trigger a live call. With ``natural=False`` the price and
    generation downloads are mocked (manifest source ``entsoe``); with
    ``natural=True`` nothing is mocked and the pipeline exercises the
    real all-synthetic offline fallback (source ``synthetic``). Weather is
    disabled in every config here, so no network I/O is possible either way.
    """
    with (
        mock.patch("src.ingestion.main.load_config", return_value=cfg),
        mock.patch.dict(os.environ, {"ENTSOE_API_KEY": ""}),
    ):
        if natural:
            ingest_main()
        else:
            with ExitStack() as stack:
                stack.enter_context(
                    mock.patch(
                        "src.ingestion.entsoe.download_entsoe_data",
                        return_value=_download_frame(
                            cfg.features.external.load.enabled
                        ),
                    )
                )
                if cfg.features.external.generation.enabled:
                    stack.enter_context(
                        mock.patch(
                            "src.ingestion.entsoe.download_generation_mix",
                            return_value=_generation_frame(),
                        )
                    )
                if cfg.features.external.cross_border.enabled:
                    stack.enter_context(
                        mock.patch(
                            "src.ingestion.cross_border.download_cross_border_flows",
                            return_value=_flows_frame(),
                        )
                    )
                ingest_main()
    return Path(cfg.data.raw_path) / "entsoe_prices.csv"


def _manifest_of(cfg):
    """Load ``manifest.json`` from the config's raw directory."""
    path = Path(cfg.data.raw_path) / "manifest.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _write_features(tmp_path, cfg, raw, weather=None):
    """build_features → materialise superset (+ reference) for a temp config.

    The featurise output contract is the superset, not a single
    ``features.parquet``. NaNs are retained by design; the reference
    dataset is the union-dropna train split.

    Returns ``(superset_parquet_path, schema_path, schema)``.
    """
    from src.features.main import materialize_superset, save_reference_data

    out, schema = build_features(
        raw, cfg.features, cfg.data.target_col, weather=weather, drop_na=False,
        tz=TZ,
    )
    paths = materialize_superset(
        out, schema, cfg, config_path=str(tmp_path / "params.yaml")
    )
    save_reference_data(
        train_split(out, cfg.data),
        str(tmp_path / "reference" / "reference.parquet"),
    )
    return str(paths.parquet), paths.schema, schema


def _schema_of(superset_parquet_path) -> FeatureSchema:
    """Read the sidecar that sits next to a superset parquet.

    Args:
        superset_parquet_path: Path to ``features_{resolution}.parquet``.

    Returns:
        The ``FeatureSchema`` loaded from the sibling ``_schema.json`` file.
    """
    sidecar = Path(str(superset_parquet_path)).with_name(
        Path(str(superset_parquet_path)).name.replace(".parquet", "_schema.json")
    )
    return FeatureSchema.from_file(sidecar)


def _superset_config(tmp_path, cfg, *sections):
    """Build a config pointed at a temp superset dir with feature flags set.

    Args:
        tmp_path: Pytest temp directory.
        cfg: Base config to copy (``sample_config``).
        *sections: Feature sections deep-merged into the config.

    Returns:
        A validated ``PipelineConfig`` writing to ``tmp_path``.
    """
    return _make_config(
        *sections,
        superset_dir=str(tmp_path / "superset") + "/",
    )


# ---------------------------------------------------------------------------
# 1. Ingest output — data/raw/entsoe_prices.csv + manifest.json
# ---------------------------------------------------------------------------


class TestIngestOutputContract:
    """Pin the 'ingest output' row of docs/contracts.md §3."""

    def test_default_output_exact_columns(self, tmp_path):
        """Positive: exact column set for the default flag combination."""
        cfg = _make_config(raw_path=tmp_path / "raw")
        df = pd.read_csv(_run_ingest(cfg), parse_dates=["timestamp"])
        assert set(df.columns) == {
            "timestamp",
            "price_eur_mwh",
            "load_mw",
            "is_imputed",
        }
        assert len(df) > 0

    def test_timestamp_is_tz_aware_utc(self, tmp_path):
        """Positive: timestamp parses as tz-aware UTC (§3 required dtype)."""
        cfg = _make_config(raw_path=tmp_path / "raw")
        df = pd.read_csv(_run_ingest(cfg), parse_dates=["timestamp"])
        assert str(df["timestamp"].dt.tz) == "UTC"

    def test_price_eur_mwh_is_float(self, tmp_path):
        """Positive: the target column is float (§3 required dtype)."""
        cfg = _make_config(raw_path=tmp_path / "raw")
        df = pd.read_csv(_run_ingest(cfg))
        assert pd.api.types.is_float_dtype(df["price_eur_mwh"])

    def test_is_imputed_present_when_flag_enabled(self, tmp_path):
        """Positive: add_is_imputed_flag=True → boolean column present."""
        cfg = _make_config(raw_path=tmp_path / "raw", add_is_imputed=True)
        df = pd.read_csv(_run_ingest(cfg))
        assert df["is_imputed"].dtype == bool

    def test_is_imputed_absent_when_flag_disabled(self, tmp_path):
        """Negative: add_is_imputed_flag=False → no is_imputed column."""
        cfg = _make_config(raw_path=tmp_path / "raw", add_is_imputed=False)
        df = pd.read_csv(_run_ingest(cfg))
        assert "is_imputed" not in df.columns
        assert set(df.columns) == {"timestamp", "price_eur_mwh", "load_mw"}

    def test_load_mw_present_when_include_load(self, tmp_path):
        """Positive: include_load=True → float load_mw column present."""
        cfg = _make_config(raw_path=tmp_path / "raw", include_load=True)
        df = pd.read_csv(_run_ingest(cfg))
        assert "load_mw" in df.columns
        assert pd.api.types.is_float_dtype(df["load_mw"])

    def test_load_mw_absent_when_include_load_false(self, tmp_path):
        """Negative: include_load=False → no load_mw column."""
        cfg = _make_config(raw_path=tmp_path / "raw", include_load=False)
        df = pd.read_csv(_run_ingest(cfg))
        assert "load_mw" not in df.columns
        assert set(df.columns) == {"timestamp", "price_eur_mwh", "is_imputed"}

    def test_generation_mw_columns_present_when_enabled(self, tmp_path):
        """Positive: generation flag on → every {source}_mw persisted."""
        cfg = _make_config(_generation_flags(), raw_path=tmp_path / "raw")
        df = pd.read_csv(_run_ingest(cfg), parse_dates=["timestamp"])
        assert set(df.columns) == {
            "timestamp",
            "price_eur_mwh",
            "load_mw",
            "is_imputed",
            "wind_mw",
            "solar_mw",
        }
        assert pd.api.types.is_float_dtype(df["wind_mw"])
        assert pd.api.types.is_float_dtype(df["solar_mw"])
        # No duplicate-merge corruption (wind_mw_x / wind_mw_y).
        assert not any(c.endswith(("_x", "_y")) for c in df.columns)

    def test_signed_flow_columns_present_when_enabled(self, tmp_path):
        """Positive: flows on → signed flow_{zone}_mw persisted (F-a)."""
        cfg = _make_config(_cross_border_flags(), raw_path=tmp_path / "raw")
        df = pd.read_csv(_run_ingest(cfg), parse_dates=["timestamp"])
        assert FLOW_COLUMNS <= set(df.columns)
        assert (df["flow_cz_mw"] < 0).any()  # net exports survive validation
        assert _manifest_of(cfg)["source"] == "entsoe"

    def test_all_synthetic_run_with_flows(self, tmp_path):
        """Positive: offline + opt-in → synthetic flows pass the source gate."""
        cfg = _make_config(
            _generation_flags(),
            _cross_border_flags(),
            raw_path=tmp_path / "raw",
            allow_synthetic=True,
        )
        df = pd.read_csv(_run_ingest(cfg, natural=True))
        assert FLOW_COLUMNS <= set(df.columns)
        assert _manifest_of(cfg)["source"] == "synthetic"

    def test_generation_mw_columns_absent_when_disabled(self, tmp_path):
        """Negative: generation flag off → no generation columns."""
        cfg = _make_config(raw_path=tmp_path / "raw")
        df = pd.read_csv(_run_ingest(cfg))
        assert set(df.columns) == {
            "timestamp",
            "price_eur_mwh",
            "load_mw",
            "is_imputed",
        }

    def test_no_weather_columns_in_raw_csv(self, tmp_path):
        """Weather is cached separately — never in entsoe_prices.csv (§3)."""
        cfg = _make_config(raw_path=tmp_path / "raw")
        df = pd.read_csv(_run_ingest(cfg))
        assert not any("__" in c for c in df.columns)

    def test_manifest_has_required_fields(self, tmp_path):
        """Positive: manifest carries provenance + imputation stats."""
        cfg = _make_config(raw_path=tmp_path / "raw")
        _run_ingest(cfg)
        manifest = _manifest_of(cfg)
        for key in (
            "downloaded_at",
            "date_range",
            "row_count",
            "sha256",
            "source",
            "n_imputed_rows",
            "n_dropped_rows",
            "n_unfilled_rows",
            "max_gap_periods",
            "fill_method",
            "freq",
        ):
            assert key in manifest, f"manifest missing {key!r}"
        assert manifest["source"] in {"entsoe", "synthetic"}

    def test_manifest_sha256_and_row_count_match_csv(self, tmp_path):
        """Positive: manifest hash/rows describe the on-disk CSV exactly."""
        cfg = _make_config(raw_path=tmp_path / "raw")
        csv_path = _run_ingest(cfg)
        manifest = _manifest_of(cfg)
        on_disk = hashlib.sha256(csv_path.read_bytes()).hexdigest()
        assert manifest["sha256"] == on_disk
        assert manifest["row_count"] == len(pd.read_csv(csv_path))
        assert manifest["row_count"] > 0

    def test_missing_api_key_without_opt_in_raises(self, tmp_path):
        """Option A: no key + no explicit opt-in → loud, actionable error.

        Production can never silently fall back to fabricated data —
        aligned with ``features.weather.allow_synthetic``.
        """
        cfg = _make_config(raw_path=tmp_path / "raw")
        with pytest.raises(RuntimeError, match="allow_synthetic"):
            _run_ingest(cfg, natural=True)

    def test_natural_synthetic_fallback_offline(self, tmp_path):
        """Explicit opt-in: the all-synthetic path.

        Exercises the real fallback wiring end-to-end — price, load, and
        generation all synthetic and source-consistent — and pins that
        the generation columns persist with no duplicate merge suffixes.
        ``main()`` raising here would mean the source-consistency gate
        rejected a mixed run.
        """
        cfg = _make_config(
            _generation_flags(), raw_path=tmp_path / "raw", allow_synthetic=True
        )
        csv_path = _run_ingest(cfg, natural=True)
        df = pd.read_csv(csv_path, parse_dates=["timestamp"])
        assert set(df.columns) == {
            "timestamp",
            "price_eur_mwh",
            "load_mw",
            "is_imputed",
            "wind_mw",
            "solar_mw",
        }
        assert not any(c.endswith(("_x", "_y")) for c in df.columns)
        assert len(df) > 0
        assert str(df["timestamp"].dt.tz) == "UTC"
        assert _manifest_of(cfg)["source"] == "synthetic"


# ---------------------------------------------------------------------------
# 2. Featurise output — features DataFrame + FeatureSchema sidecar
# ---------------------------------------------------------------------------


class TestFeaturiseOutputContract:
    """Pin the 'featurise output' row of docs/contracts.md §3."""

    def test_all_feature_leaves_disabled_exact_columns(self):
        """Positive: every leaf off → only identifiers, target and meta remain.

        The raw ``load_mw`` of the disabled ``external.load`` leaf is
        dropped — a raw external never reaches the superset.
        """
        raw = _raw_df()
        cfg = _make_config(include_load=False)
        out, schema = build_features(raw, cfg.features, cfg.data.target_col, tz=TZ)
        assert set(out.columns) == BASE_COLUMNS
        schema.assert_matches_dataframe(out)

    def test_calendar_columns_when_enabled(self):
        """Positive: calendar flag on → exactly the configured names."""
        raw = _raw_df()
        cfg = _make_config(_calendar_flags(), include_load=False)
        out, _ = build_features(raw, cfg.features, cfg.data.target_col, tz=TZ)
        assert set(out.columns) == BASE_COLUMNS | set(CALENDAR_COLUMNS)

    def test_price_history_columns_match_config(self):
        """Positive: recent, rolling and seasonal price columns, no others."""
        raw = _raw_df()
        cfg = _make_config(_lags_flags(), include_load=False)
        out, schema = build_features(raw, cfg.features, cfg.data.target_col, tz=TZ)
        assert set(out.columns) - BASE_COLUMNS == {
            "price_eur_mwh_recent_0h",
            "price_eur_mwh_recent_23h",
            "price_eur_mwh_rolling_mean_24h",
            "price_eur_mwh_rolling_std_24h",
            "price_eur_mwh_seasonal_fresh",
        }
        assert schema.select(family="target.seasonal") == [
            "price_eur_mwh_seasonal_fresh"
        ]

    def test_derivative_columns_when_enabled(self):
        """Positive: {target}_diff_{n}_w{window} for each order × window."""
        raw = _raw_df()
        cfg = _make_config(_derivative_flags(), include_load=False)
        out, _ = build_features(raw, cfg.features, cfg.data.target_col, tz=TZ)
        assert set(out.columns) - BASE_COLUMNS == {
            "price_eur_mwh_diff_1_w3",
            "price_eur_mwh_diff_2_w3",
        }

    def test_weather_columns_when_enabled(self):
        """Positive: {location}__{variable} names, pinned."""
        raw = _raw_df()
        cfg = _make_config(_weather_flags())
        out, schema = build_features(
            raw, cfg.features, cfg.data.target_col, weather=_weather_frames(raw),
            tz=TZ,
        )
        weather_cols = {c for c in out.columns if "__" in c}
        assert weather_cols == _observed("warsaw__temperature_2m") | _observed(
            "warsaw__wind_speed_100m"
        )
        assert set(schema.select(family="weather.level")) == weather_cols
        assert not {"warsaw__temperature_2m", "warsaw__wind_speed_100m"} & set(
            out.columns
        )

    def test_weather_derivative_columns_in_their_own_family(self):
        """Positive: derivatives join weather.derivative, never weather.level."""
        raw = _raw_df()
        cfg = _make_config(_weather_flags(), _weather_derivative_flags())
        out, schema = build_features(
            raw, cfg.features, cfg.data.target_col, weather=_weather_frames(raw),
            tz=TZ,
        )
        assert schema.select(family="weather.derivative") == [
            "warsaw__wind_speed_100m_diff_1_w3"
        ]
        assert set(schema.select(family="weather.level")) == _observed(
            "warsaw__temperature_2m"
        ) | _observed("warsaw__wind_speed_100m")
        assert out["warsaw__wind_speed_100m_diff_1_w3"].dtype == np.float64

    def test_no_weather_columns_when_disabled(self):
        """Negative: weather flag off → no {location}__{variable} columns."""
        raw = _raw_df()
        cfg = _make_config(_calendar_flags())
        out, _ = build_features(raw, cfg.features, cfg.data.target_col, tz=TZ)
        assert not any("__" in c for c in out.columns)

    def test_timestamp_stays_tz_aware_after_weather_merge(self):
        """Regression: the weather merge must not strip the timezone.

        ``merge_weather`` normalized to tz-naive UTC, which broke
        ``get_split_masks`` downstream (it compares against tz-aware
        boundaries) and contradicted the schema's declared dtype.
        """
        raw = _raw_df()
        cfg = _make_config(_weather_flags())
        out, schema = build_features(
            raw, cfg.features, cfg.data.target_col, weather=_weather_frames(raw),
            tz=TZ,
        )
        assert str(out["timestamp"].dt.tz) == "UTC"
        assert schema.columns["timestamp"].dtype == str(out["timestamp"].dtype)

    def test_known_at_origin_columns_replace_raw_externals(self):
        """No-leakage: raw externals never survive; only origin-known values."""
        raw = _raw_df(include_generation=True)
        cfg = _make_config(_generation_flags())
        out, schema = build_features(raw, cfg.features, cfg.data.target_col, tz=TZ)
        assert not {"load_mw", "wind_mw", "solar_mw"} & set(out.columns)
        assert set(schema.select(family="external.load")) == _observed("load_mw")
        assert set(schema.select(family="external.generation")) == _observed(
            "wind_mw"
        ) | _observed("solar_mw")
        spec = schema.columns["load_mw_recent_0h"]
        assert spec.availability_lag_hours == 1
        assert spec.alignment == "origin"
        assert spec.derived_from == ["load_mw"]

    def test_flows_only_lagged_in_their_own_family(self):
        """No-leakage: flows reach the superset lagged, as external.cross_border."""
        raw = _raw_df(include_generation=True, include_flows=True)
        cfg = _make_config(_generation_flags(), _cross_border_flags())
        out, schema = build_features(raw, cfg.features, cfg.data.target_col, tz=TZ)
        assert not FLOW_COLUMNS & set(out.columns)
        assert set(schema.select(family="external.cross_border")) == _observed(
            "flow_cz_mw"
        ) | _observed("flow_de_lu_mw")
        assert not any(
            c.startswith("flow_") for c in schema.select(family="external.generation")
        )

    def test_raw_external_of_disabled_leaf_dropped(self):
        """No-leakage: a disabled external leaf's raw column is dropped."""
        raw = _raw_df(include_generation=True)
        cfg = _make_config(include_load=False)
        out, _ = build_features(raw, cfg.features, cfg.data.target_col, tz=TZ)
        assert set(out.columns) == BASE_COLUMNS

    def test_unknown_raw_column_raises(self):
        """Negative: a column outside the ingest contract fails fast."""
        raw = _raw_df()
        raw["unexpected"] = 1.0
        cfg = _make_config()
        with pytest.raises(ValueError, match="unexpected"):
            build_features(raw, cfg.features, cfg.data.target_col, tz=TZ)

    def test_schema_drift_guard_and_order(self):
        """Positive: schema covers exactly the frame, in frame order."""
        raw = _raw_df(include_generation=True)
        cfg = _make_config(
            _calendar_flags(),
            _lags_flags(),
            _generation_flags(),
            _weather_flags(),
            _derivative_flags(),
        )
        out, schema = build_features(
            raw, cfg.features, cfg.data.target_col, weather=_weather_frames(raw),
            tz=TZ,
        )
        schema.assert_matches_dataframe(out)
        assert schema.names() == list(out.columns)

    def test_feature_names_exclude_identifier_target_meta(self):
        """Positive: feature_names() is exactly the model matrix X."""
        raw = _raw_df(include_generation=True)
        cfg = _make_config(_calendar_flags(), _generation_flags())
        out, schema = build_features(raw, cfg.features, cfg.data.target_col, tz=TZ)
        for name in ("timestamp", "delivery_date", "slot"):
            assert schema.columns[name].role == ColumnRole.IDENTIFIER
        assert schema.columns["price_eur_mwh"].role == ColumnRole.TARGET
        assert schema.columns["is_imputed"].role == ColumnRole.META
        assert schema.columns["is_dst_filled"].role == ColumnRole.META
        names = schema.feature_names()
        assert not (BASE_COLUMNS & set(names))
        assert "hour" in names
        assert names == [c for c in out.columns if c in names]

    def test_full_config_exact_column_set_and_dtypes(self):
        """The §3 contract end-to-end: every group on, exact output."""
        raw = _raw_df(include_generation=True)
        cfg = _make_config(
            _calendar_flags(),
            _lags_flags(),
            _generation_flags(),
            _weather_flags(),
            _weather_derivative_flags(),
            _derivative_flags(),
        )
        out, schema = build_features(
            raw, cfg.features, cfg.data.target_col, weather=_weather_frames(raw),
            tz=TZ,
        )
        expected = (
            BASE_COLUMNS
            | set(CALENDAR_COLUMNS)
            | _observed("load_mw")
            | _observed("wind_mw")
            | _observed("solar_mw")
            | _observed("warsaw__temperature_2m")
            | _observed("warsaw__wind_speed_100m")
            | {"warsaw__wind_speed_100m_diff_1_w3"}
            | {
                "price_eur_mwh_recent_0h",
                "price_eur_mwh_recent_23h",
                "price_eur_mwh_rolling_mean_24h",
                "price_eur_mwh_rolling_std_24h",
                "price_eur_mwh_seasonal_fresh",
            }
            | {"price_eur_mwh_diff_1_w3", "price_eur_mwh_diff_2_w3"}
        )
        assert set(out.columns) == expected
        # The final dropna gate leaves no NaN anywhere (§3).
        assert not out.isna().any().any()
        # dtypes per the contract:
        assert str(out["timestamp"].dtype) == "datetime64[ns, UTC]"
        assert str(out["delivery_date"].dtype) == "datetime64[ns]"
        # 24 slots per delivery day; the raw frame ends inside its last day.
        slots_per_day = out.groupby("delivery_date").size()
        assert (slots_per_day.iloc[:-1] == 24).all()
        assert out["price_eur_mwh"].dtype == np.float64
        assert out["is_imputed"].dtype == bool
        assert str(out["days_to_next_holiday"].dtype) == "Int64"
        assert out["is_long_weekend"].dtype == bool
        assert out["warsaw__wind_speed_100m_diff_1_w3"].dtype == np.float64
        schema.assert_matches_dataframe(out)


# ---------------------------------------------------------------------------
# 3. Train input — load_features arrays vs get_feature_names / split masks
# ---------------------------------------------------------------------------


class TestTrainInputContract:
    """Pin the 'train/evaluate input' row of docs/contracts.md §3.

    The train input is the materialised superset narrowed by
    ``features.select``. All three files are required — a missing parquet,
    sidecar or manifest is an actionable error, never a silent fallback.
    """

    @pytest.fixture
    def feature_bundle(self, tmp_path):
        """Materialise a superset from a contract-shaped frame.

        Returns ``(superset_path, schema_path, schema, cfg)`` where ``cfg``
        already points at the temp superset directory.
        """
        raw = _raw_df()
        cfg = _superset_config(
            tmp_path, _make_config(), _calendar_flags(), _lags_flags()
        )
        path, schema_path, schema = _write_features(tmp_path, cfg, raw)
        return path, schema_path, schema, cfg

    def test_feature_count_matches_resolved_selection(self, feature_bundle):
        """Positive: X column count equals the resolved selection length."""
        path, _, _, cfg = feature_bundle
        schema = _schema_of(path)
        names = resolve_selection(schema, cfg.features.select)
        X_splits, _, feature_cols, _, _ = load_superset_features(cfg)
        assert len(names) > 0
        assert feature_cols == names
        assert all(X.shape[1] == len(names) for X in X_splits)

    def test_row_counts_match_split_masks(self, feature_bundle):
        """Positive: split array lengths equal the split masks exactly.

        The masks are computed on the same post-dropna frame the loader
        builds: the superset keeps warm-up NaNs, and the loader drops rows
        NaN in the *selected* columns. Counting masks
        on the raw superset would overstate the train rows.
        """
        path, _, _, cfg = feature_bundle
        df = pd.read_parquet(path)
        feature_cols = load_superset_features(cfg)[2]
        df = drop_selected_nan_rows(df, feature_cols, cfg.data.target_col)
        train_mask, val_mask, test_mask = get_split_masks(df, cfg.data)
        X_splits, y_splits, _, _, _ = load_superset_features(cfg)
        expected = [int(train_mask.sum()), int(val_mask.sum()), int(test_mask.sum())]
        for X, y, n_rows in zip(X_splits, y_splits, expected, strict=True):
            assert X.shape[0] == n_rows == y.shape[0]

    def test_excludes_identifier_and_target(self, feature_bundle):
        """Positive: X never contains an identifier or the target column."""
        path, _, _, cfg = feature_bundle
        feature_cols = load_superset_features(cfg)[2]
        assert not {"timestamp", "delivery_date", "slot"} & set(feature_cols)
        assert "price_eur_mwh" not in feature_cols
        assert "price_eur_mwh_seasonal_fresh" in feature_cols

    def test_schema_sidecar_drives_selection(self, feature_bundle):
        """Positive: with a sidecar, names come from role==FEATURE."""
        path, _, schema, cfg = feature_bundle
        feature_cols = resolve_selection(_schema_of(path), cfg.features.select)
        assert feature_cols == schema.feature_names()
        # The sidecar's FEATURE role excludes the meta column...
        assert "is_imputed" not in feature_cols

    def test_missing_sidecar_raises(self, feature_bundle):
        """Negative: a superset without its sidecar is a hard error."""
        path, schema_path, _, cfg = feature_bundle
        schema_path.unlink()
        with pytest.raises(FileNotFoundError, match="schema sidecar"):
            load_superset_features(cfg)

    def test_missing_manifest_raises(self, feature_bundle):
        """Negative: a superset without manifest.json is a hard error."""
        from src.common.superset import superset_paths

        _, _, _, cfg = feature_bundle
        superset_paths(cfg).manifest.unlink()
        with pytest.raises(FileNotFoundError, match="manifest"):
            load_superset_features(cfg)

    def test_missing_superset_raises_actionable_error(self, feature_bundle):
        """Negative: no superset at all → error naming `make featurise`."""
        import shutil

        _, _, _, cfg = feature_bundle
        shutil.rmtree(cfg.data.superset_dir)
        with pytest.raises(FileNotFoundError, match="featurise"):
            load_superset_features(cfg)

    def test_selection_narrows_columns(self, feature_bundle):
        """Positive: a family selection trains on a strict subset."""
        import copy

        _, _, _, cfg = feature_bundle
        all_cols = load_superset_features(cfg)[2]

        narrowed = copy.deepcopy(cfg)
        narrowed.features.select = FeatureSelection(
            families=["target.recent", "target.rolling"]
        )
        subset_cols = load_superset_features(narrowed)[2]

        assert 0 < len(subset_cols) < len(all_cols)
        assert set(subset_cols) < set(all_cols)
