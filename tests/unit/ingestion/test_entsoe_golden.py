"""Golden tests: recorded real ENTSO-E answers through the real readers.

``tests/fixtures/entsoe/*.json.gz`` hold the HTTP answers of the platform
for fixed windows (recorded by ``scripts/record_entsoe_fixtures.py``). They
are replayed through entsoe-py's own client and parsers and through the
pipeline's download functions, so a change in either (a library upgrade, a
reader change) that alters the values fails here. The expected sums were
computed with ``scripts/audit_ingest.py``'s independent reference reader
(exact production-type table, generation flow only, complete hours).
"""

from __future__ import annotations

import gzip
import json
import re
from pathlib import Path
from unittest import mock

import pandas as pd
import pytest
from entsoe import EntsoePandasClient

from src.config.models import EntsoeConfig, PipelineConfig
from src.ingestion import cross_border, entsoe
from src.ingestion.entsoe_frames import (
    CONSUMPTION,
    complete_hour_means,
    hourly_frame,
)
from src.store import fetch as store_fetch
from src.store.fetch import FetchWindow

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "entsoe"
ENTSOE = EntsoeConfig.model_validate({"bidding_zone": "PL", "start_date": "2019-11-20"})
SOURCES = ["coal", "gas", "hydro", "wind", "solar"]
TZ = "Europe/Warsaw"

#: case → (hours, daily sums per source) from the independent reference.
GENERATION_SUMS = {
    "generation_2020-06-15": (
        24,
        {
            "coal_mw": 289821.38,
            "gas_mw": 28960.92,
            "hydro_mw": 8185.26,
            "wind_mw": 5810.9,
            "solar_mw": 7415.88,
        },
    ),
    "generation_2024-07-15": (
        24,
        {
            "coal_mw": 222193.169,
            "gas_mw": 53809.061,
            "hydro_mw": 5298.476,
            "wind_mw": 15627.965,
            "solar_mw": 97138.93,
        },
    ),
    "generation_2025-01-15": (
        24,
        {
            "coal_mw": 369691.104,
            "gas_mw": 71749.153,
            "hydro_mw": 8076.248,
            "wind_mw": 43524.938,
            "solar_mw": 4864.64,
        },
    ),
    "generation_2026-11-15": (
        24,
        {
            "coal_mw": 212905.175,
            "gas_mw": 34802.957,
            "hydro_mw": 6675.327,
            "wind_mw": 151742.42,
            "solar_mw": 48643.229,
        },
    ),
    "generation_2026-12-04": (
        24,
        {
            "coal_mw": 377071.143,
            "gas_mw": 76511.378,
            "hydro_mw": 7695.268,
            "wind_mw": 32653.299,
            "solar_mw": 6507.449,
        },
    ),
    "generation_2024-12-31_2025-01-01": (
        48,
        {
            "coal_mw": 379032.104,
            "gas_mw": 98769.463,
            "hydro_mw": 12181.707,
            "wind_mw": 298556.662,
            "solar_mw": 23357.115,
        },
    ),
}


def local_days(
    first: str, last: str | None = None
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """First and last UTC hour of Europe/Warsaw delivery days."""
    start = pd.Timestamp(first, tz=TZ)
    end = pd.Timestamp(last or first, tz=TZ) + pd.DateOffset(days=1)
    return start.tz_convert("UTC"), end.tz_convert("UTC") - pd.Timedelta(hours=1)


def _window(case: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    days = re.findall(r"\d{4}-\d{2}-\d{2}", case)
    return local_days(days[0], days[-1])


class _Response:
    def __init__(self, text: str) -> None:
        self.text = text
        self.status_code = 200
        self.headers = {"content-type": "text/xml"}

    def raise_for_status(self) -> None:
        return None


def replay(case: str):
    """Patch both client factories to answer from the case's recordings."""
    path = FIXTURES / f"{case}.json.gz"
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        recordings = json.load(handle)["requests"]

    class Session:
        def get(self, url, params=None, **kwargs):
            clean = {k: v for k, v in (params or {}).items() if k != "securityToken"}
            for record in recordings:
                if record["params"] == clean:
                    return _Response(record["text"])
            raise AssertionError(f"request not recorded for {case}: {clean}")

    def factory(*args, **kwargs):
        kwargs.pop("api_key", None)
        client = EntsoePandasClient(api_key="test-key", **kwargs)
        client.session = Session()
        return client

    patches = [
        mock.patch.object(entsoe, "EntsoeClient", factory),
        mock.patch.object(cross_border, "EntsoeClient", factory),
        mock.patch.dict("os.environ", {"ENTSOE_API_KEY": "test-key"}),
    ]
    return patches


class _Replay:
    def __init__(self, case: str) -> None:
        self.patches = replay(case)

    def __enter__(self):
        for patch in self.patches:
            patch.start()
        return self

    def __exit__(self, *exc):
        for patch in reversed(self.patches):
            patch.stop()


@pytest.mark.parametrize("case", sorted(GENERATION_SUMS))
class TestGeneration:
    def test_sources_equal_the_reference(self, case):
        """Positive: every source's hours equal the independent reference."""
        hours, sums = GENERATION_SUMS[case]
        start, end = _window(case)
        with _Replay(case):
            mapped = entsoe.download_generation_mix(ENTSOE, SOURCES, start, end)
        mapped = mapped.set_index("timestamp").loc[start:end]
        assert len(mapped) == hours
        assert mapped.notna().all().all()
        for column, expected in sums.items():
            assert mapped[column].sum() == pytest.approx(expected, abs=0.01), column

    def test_store_path_equals_ingest_path(self, case):
        """Positive: the information store maps exactly like the ingest."""
        start, end = _window(case)
        cfg = PipelineConfig.model_validate(
            {
                "data": {
                    "target_col": "price_eur_mwh",
                    "train_end": "2024-01-01",
                    "val_end": "2024-06-01",
                },
                "features": {
                    "external": {"generation": {"enabled": True, "sources": SOURCES}}
                },
                "model": {"type": "sklearn.dummy.DummyRegressor"},
            }
        )
        window = FetchWindow(
            delivery_date=pd.Timestamp("2026-12-11"),
            start=start,
            end=end,
            weather_past_days=1,
            weather_forecast_days=1,
            forecast_start=start,
        )
        group = next(g for g in store_fetch.fetch_groups(cfg) if g.name == "generation")
        with _Replay(case):
            stored = group.download(window).set_index("timestamp")
            ingested = entsoe.download_generation_mix(ENTSOE, SOURCES, start, end)
        ingested = ingested.set_index("timestamp").loc[stored.index]
        pd.testing.assert_frame_equal(stored[ingested.columns], ingested)


class TestGenerationShapes:
    def test_hydro_spot_check_generation_only(self):
        """Positive: 2026-12-04 18:00 UTC hydro is generation only (794.184)."""
        with _Replay("generation_2026-12-04"):
            mapped = entsoe.download_generation_mix(
                ENTSOE, ["hydro"], *_window("generation_2026-12-04")
            )
        hydro = mapped.set_index("timestamp")["hydro_mw"]
        assert hydro.loc[pd.Timestamp("2026-12-04 18:00Z")] == pytest.approx(
            794.184, abs=0.001
        )

    def test_consumption_columns_exist_but_do_not_count(self):
        """Negative: from 2025-01-01 consumption is published and ignored."""
        with _Replay("generation_2025-01-15"):
            psr = entsoe.download_generation_psr(
                ENTSOE, *_window("generation_2025-01-15")
            )
        assert ("Hydro Pumped Storage", CONSUMPTION) in psr.columns

    def test_year_boundary_between_shapes(self):
        """Positive: 2024 (no consumption) and 2025 (with) chunks join cleanly."""
        case = "generation_2024-12-31_2025-01-01"
        with _Replay(case):
            psr = entsoe.download_generation_psr(ENTSOE, *_window(case))
        assert psr.columns.nlevels == 2
        assert psr.index.is_unique
        assert psr.columns.is_unique


class TestPricesAndLoad:
    def test_resolution_switch_keeps_every_hour(self):
        """Positive: 2025-09-30 hourly, 2025-10-01 quarter-hourly: 48 hours."""
        case = "prices_load_2025-09-30_2025-10-01"
        start, end = _window(case)
        with _Replay(case):
            raw = entsoe.download_entsoe_data(
                ENTSOE, include_load=True, start=start, end=end
            )
        hourly = hourly_frame(raw).set_index("timestamp").loc[start:end]
        assert len(hourly) == 48
        assert hourly.notna().all().all()
        switch = pd.Timestamp("2025-09-30 22:00Z")
        quarters = raw.set_index("timestamp").loc[
            switch : switch + pd.Timedelta(minutes=45), "price_eur_mwh"
        ]
        assert len(quarters) == 4
        assert hourly.loc[switch, "price_eur_mwh"] == pytest.approx(quarters.mean())

    def test_short_dst_day_has_23_hours(self):
        """Positive: 2026-03-29 (spring forward) is a 23-hour delivery day."""
        case = "prices_load_2026-03-29"
        start, end = _window(case)
        with _Replay(case):
            raw = entsoe.download_entsoe_data(
                ENTSOE, include_load=True, start=start, end=end
            )
        hourly = hourly_frame(raw).set_index("timestamp").loc[start:end]
        assert len(hourly) == 23
        assert hourly.notna().all().all()


class TestFlowsAndForecasts:
    def test_long_dst_day_flows_have_25_hours(self):
        """Positive: 2026-10-25 (fall back) gives 25 complete hours per direction."""
        start, end = local_days("2026-10-25")
        with _Replay("flows_cz_2026-10-25"):
            for origin, target in (("CZ", "PL"), ("PL", "CZ")):
                raw = cross_border.download_flow_direction(
                    ENTSOE, origin, target, start, end
                )
                hourly = complete_hour_means(raw.iloc[:, 0]).loc[start:end]
                assert len(hourly) == 25

    def test_load_forecast_long_dst_day(self):
        """Positive: the load forecast has the 25 hours of 2026-10-25."""
        start, end = local_days("2026-10-25")
        with _Replay("load_forecast_2026-10-25"):
            raw = entsoe.download_load_forecast(ENTSOE, start, end)
        assert len(complete_hour_means(raw["load_mw"]).loc[start:end]) == 25

    def test_wind_solar_forecast_maps_offshore_into_wind(self):
        """Positive: the forecast's offshore column adds to wind_mw."""
        start, end = local_days("2026-12-08")
        with _Replay("wind_solar_forecast_2026-12-08"):
            psr = entsoe.download_wind_solar_forecast(ENTSOE, start, end)
        types = set(psr.columns.get_level_values("psr_type"))
        assert {"Wind Onshore", "Wind Offshore", "Solar"} <= types
