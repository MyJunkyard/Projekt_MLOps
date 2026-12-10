"""scripts/record_entsoe_fixtures.py — Record real ENTSO-E answers for tests.

Runs the pipeline's own download functions for a fixed set of windows (the
shapes that broke or could break the readers: hourly and quarter-hourly
generation, consumption columns from 2025-01-01, a year boundary between
both shapes, new production types, the price resolution switch, DST days)
with an HTTP session that records every request and its response text.
The recordings are written to ``tests/fixtures/entsoe/{case}.json.gz`` and
replayed by ``tests/unit/ingestion/test_entsoe_golden.py`` through entsoe-py's
real parsers, so a library upgrade that changes shapes is caught too.

The API key is removed from every recorded request (and checked to appear
nowhere in the file) before writing.

Usage::

    python scripts/record_entsoe_fixtures.py            # all cases
    python scripts/record_entsoe_fixtures.py generation_2025-01-15
"""

from __future__ import annotations

import gzip
import json
import sys
from collections.abc import Callable
from pathlib import Path
from unittest import mock

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config.models import EntsoeConfig  # noqa: E402
from src.ingestion import cross_border, entsoe  # noqa: E402
from src.ingestion.entsoe import _require_api_key  # noqa: E402

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "entsoe"
ENTSOE = EntsoeConfig.model_validate({"bidding_zone": "PL", "start_date": "2019-11-20"})


def utc(stamp: str) -> pd.Timestamp:
    """A UTC timestamp."""
    return pd.Timestamp(stamp, tz="UTC")


def local_day(day: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """First and last UTC hour of a Europe/Warsaw delivery day."""
    start = pd.Timestamp(day, tz="Europe/Warsaw")
    end = start + pd.DateOffset(days=1)
    return start.tz_convert("UTC"), end.tz_convert("UTC") - pd.Timedelta(hours=1)


def _generation(day: str) -> Callable[[], object]:
    return lambda: entsoe.download_generation_psr(ENTSOE, *local_day(day))


#: Case name → the download call that is recorded (and replayed by the tests).
CASES: dict[str, Callable[[], object]] = {
    "generation_2020-06-15": _generation("2020-06-15"),
    "generation_2024-07-15": _generation("2024-07-15"),
    "generation_2025-01-15": _generation("2025-01-15"),
    "generation_2026-11-15": _generation("2026-11-15"),
    "generation_2026-12-04": _generation("2026-12-04"),
    "generation_2024-12-31_2025-01-01": lambda: entsoe.download_generation_psr(
        ENTSOE, local_day("2024-12-31")[0], local_day("2025-01-01")[1]
    ),
    "prices_load_2025-09-30_2025-10-01": lambda: entsoe.download_entsoe_data(
        ENTSOE,
        include_load=True,
        start=local_day("2025-09-30")[0],
        end=local_day("2025-10-01")[1],
    ),
    "prices_load_2026-03-29": lambda: entsoe.download_entsoe_data(
        ENTSOE,
        include_load=True,
        start=local_day("2026-03-29")[0],
        end=local_day("2026-03-29")[1],
    ),  # fmt: skip
    "flows_cz_2026-10-25": lambda: [
        cross_border.download_flow_direction(ENTSOE, a, b, *local_day("2026-10-25"))
        for a, b in (("CZ", "PL"), ("PL", "CZ"))
    ],
    "load_forecast_2026-10-25": lambda: entsoe.download_load_forecast(
        ENTSOE, *local_day("2026-10-25")
    ),
    "wind_solar_forecast_2026-12-08": lambda: entsoe.download_wind_solar_forecast(
        ENTSOE, *local_day("2026-12-08")
    ),
}


def record(case: str, call: Callable[[], object], api_key: str) -> Path:
    """Run one case against the live API and write its recordings."""
    recordings: list[dict] = []
    real_client = entsoe.EntsoeClient

    def recording_client(*args, **kwargs):
        client = real_client(*args, **kwargs)
        real_get = client.session.get

        def get(url, params=None, **rest):
            response = real_get(url, params=params, **rest)
            clean = {k: v for k, v in (params or {}).items() if k != "securityToken"}
            recordings.append(
                {"params": clean, "status": response.status_code, "text": response.text}
            )
            return response

        client.session.get = get
        return client

    with (
        mock.patch.object(entsoe, "EntsoeClient", recording_client),
        mock.patch.object(cross_border, "EntsoeClient", recording_client),
    ):
        call()
    payload = json.dumps({"case": case, "requests": recordings})
    if api_key in payload:
        raise RuntimeError("the API key leaked into a recording — not written")
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FIXTURE_DIR / f"{case}.json.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(payload)
    return path


def main(argv: list[str] | None = None) -> None:
    """Record the named cases (default: all)."""
    names = (argv if argv is not None else sys.argv[1:]) or list(CASES)
    api_key = _require_api_key()
    for name in names:
        path = record(name, CASES[name], api_key)
        print(f"{name}: {path.stat().st_size / 1024:.0f} KiB")  # noqa: T201


if __name__ == "__main__":
    main()
