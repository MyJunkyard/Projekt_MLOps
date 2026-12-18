"""scripts/audit_ingest.py — Audit stored data against fresh source answers.

For each sample delivery day the script queries ENTSO-E (and Open-Meteo)
again, normalises the answers with its **own** reference reader (written
independently of ``src/ingestion``, so it is a real cross-check) and compares
them with what the pipeline stored:

- ``data/raw/entsoe_prices.csv`` (the hourly raw frame featurise reads):
  price, load, generation per source, net flow per neighbour;
- the load-forecast cache (``forecast.load`` training input);
- the information store's actuals (live serving inputs);
- the weather and Previous Runs caches (Open-Meteo).

It also checks the hourly **energy balance**: generation of every production
type + net imports − storage consumption ≈ load. A double count shows up as a
level shift of the residual.

Reference definitions (decisions of 2026-12-10):

- an hour is the mean of its values only when complete (4 quarter-hours for
  quarter-hourly data, 1 value for hourly data), otherwise it is missing;
- generation = "Actual Aggregated" only; "Fossil Coal-derived gas" counts as
  coal; a production type without any value on a UTC day contributes 0.

Outputs ``{out}/audit_rows.csv`` (one row per day × series × stored path) and
``{out}/audit_summary.md``. Read-only apart from these files.

Usage::

    python scripts/audit_ingest.py --config configs/production.yaml
    python scripts/audit_ingest.py --days 2025-01-15 2026-03-29 --no-weather
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.weather_names import validate_location  # noqa: E402
from src.config import load_config  # noqa: E402
from src.config.models import PipelineConfig  # noqa: E402
from src.ingestion.entsoe_client import (  # noqa: E402
    entsoe_client,
    redact_api_key,
    require_api_key,
)
from src.ingestion.forecasts.previous_runs import PREVIOUS_RUNS_URL  # noqa: E402
from src.ingestion.weather.openmeteo import (  # noqa: E402
    ARCHIVE_URL,
    get_json_with_retries,
)
from src.store import KIND_ACTUAL, InformationStore  # noqa: E402

logger = logging.getLogger("scripts.audit_ingest")

TZ = "Europe/Warsaw"
_HOUR = pd.Timedelta(hours=1)

#: Production types per source (exact ENTSO-E names; generation flow only).
REFERENCE_SOURCES: dict[str, tuple[str, ...]] = {
    "coal": (
        "Fossil Hard coal",
        "Fossil Brown coal/Lignite",
        "Fossil Coal-derived gas",
    ),
    "gas": ("Fossil Gas",),
    "hydro": (
        "Hydro Pumped Storage",
        "Hydro Run-of-river and pondage",
        "Hydro Water Reservoir",
    ),
    "wind": ("Wind Onshore", "Wind Offshore"),
    "solar": ("Solar",),
    "nuclear": ("Nuclear",),
}

#: Production types that count as 0 MW on a day they are not published
#: (Poland has no nuclear; offshore wind starts in 2026).
REFERENCE_ZERO_WHEN_ABSENT = frozenset({"Wind Offshore", "Nuclear"})

#: Sample days: one per half-year, both DST days of 2020/2024/2026, the
#: resolution switches (load and generation 2024, prices 2025-10-01) and the
#: newest complete days.
DEFAULT_DAYS = [
    "2019-11-21", "2020-03-29", "2020-06-15", "2020-10-25", "2021-01-15",
    "2021-07-15", "2022-01-15", "2022-07-15", "2023-01-15", "2023-07-15",
    "2024-01-15", "2024-03-31", "2024-05-21", "2024-05-22", "2024-07-15",
    "2024-10-27", "2024-12-31", "2025-01-01", "2025-01-15", "2025-07-15",
    "2025-09-30", "2025-10-01", "2026-01-15", "2026-03-29", "2026-07-15",
    "2026-10-25", "2026-11-15", "2026-12-05", "2026-12-08",
]  # fmt: skip

#: An absolute difference at or below this counts as equal (MW or EUR/MWh).
TOLERANCE = 0.01


# ---------------------------------------------------------------------------
# Reference reader
# ---------------------------------------------------------------------------


def complete_hourly(series: pd.Series) -> pd.Series:
    """Hourly means of complete hours (step inferred per UTC day)."""
    values = series.dropna().astype(float)
    values = values[~values.index.duplicated(keep="last")].sort_index()
    if values.empty:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))
    out = []
    for _, part in values.groupby(values.index.floor("D")):
        spacing = pd.Series(part.index).diff().dropna()
        step = min(spacing.min(), _HOUR) if len(spacing) else _HOUR
        expected = int(round(_HOUR / step))
        grouped = part.groupby(part.index.floor("h"))
        means, counts = grouped.mean(), grouped.count()
        out.append(means[counts == expected])
    return pd.concat(out).sort_index()


def split_flows(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generation and consumption per production type, whatever the shape."""
    gen, cons = {}, {}
    for column in raw.columns:
        if isinstance(column, tuple):
            name, flow = column[0], column[1]
        else:
            name, flow = column, "Actual Aggregated"
        if flow == "Actual Aggregated":
            gen[name] = raw[column]
        elif flow == "Actual Consumption":
            cons[name] = raw[column]
        else:
            raise ValueError(f"unknown generation flow label {flow!r}")
    return pd.DataFrame(gen), pd.DataFrame(cons)


def hourly_types(frame: pd.DataFrame) -> pd.DataFrame:
    """Complete-hour means per production type."""
    if frame.empty:
        return pd.DataFrame(index=pd.DatetimeIndex([], tz="UTC"))
    return pd.DataFrame({c: complete_hourly(frame[c]) for c in frame.columns})


def source_sums(hourly_gen: pd.DataFrame, hours: pd.DatetimeIndex) -> pd.DataFrame:
    """Per-source sums of the types published that day.

    A type with no value that day adds 0 only if it is in
    ``REFERENCE_ZERO_WHEN_ABSENT``; any other absent type makes the source
    missing for the whole day.
    """
    frame = hourly_gen.reindex(hours)
    out = {}
    for source, names in REFERENCE_SOURCES.items():
        present = [n for n in names if n in frame.columns and frame[n].notna().any()]
        absent = [n for n in names if n not in present]
        if any(n not in REFERENCE_ZERO_WHEN_ABSENT for n in absent):
            out[f"{source}_mw"] = pd.Series(np.nan, index=hours)
        elif not present:
            out[f"{source}_mw"] = pd.Series(0.0, index=hours)
        else:
            out[f"{source}_mw"] = frame[present].sum(axis=1, min_count=len(present))
    return pd.DataFrame(out)


def _series(obj: pd.Series | pd.DataFrame) -> pd.Series:
    series = obj.iloc[:, 0] if isinstance(obj, pd.DataFrame) else obj
    return series.tz_convert("UTC").astype(float)


def reference_day(client, day: str, neighbours: Sequence[str]) -> dict:
    """Fresh hourly reference values for one local delivery day."""
    start = pd.Timestamp(day, tz=TZ)
    end = start + pd.DateOffset(days=1)
    hours = pd.date_range(
        start.tz_convert("UTC"), end.tz_convert("UTC") - _HOUR, freq="h"
    )

    def clip(series: pd.Series) -> pd.Series:
        return series.reindex(hours)

    out: dict[str, pd.Series] = {}
    price = _series(client.query_day_ahead_prices("PL", start=start, end=end))
    out["price_eur_mwh"] = clip(complete_hourly(price))
    load = _series(client.query_load("PL", start=start, end=end))
    out["load_mw"] = clip(complete_hourly(load))
    raw_gen = client.query_generation("PL", start=start, end=end).tz_convert("UTC")
    gen, cons = split_flows(raw_gen)
    hourly_gen, hourly_cons = hourly_types(gen), hourly_types(cons)
    for column, values in source_sums(hourly_gen, hours).items():
        out[column] = values
    net_total = pd.Series(0.0, index=hours)
    for zone in neighbours:
        inflow = complete_hourly(
            _series(client.query_crossborder_flows(zone, "PL", start=start, end=end))
        )
        outflow = complete_hourly(
            _series(client.query_crossborder_flows("PL", zone, start=start, end=end))
        )
        net = clip(inflow) - clip(outflow)
        out[f"flow_{zone.lower()}_mw"] = net
        net_total = net_total + net
    forecast = _series(client.query_load_forecast("PL", start=start, end=end))
    out["forecast:load_mw"] = clip(complete_hourly(forecast))
    total_gen = hourly_gen.reindex(hours).sum(axis=1, min_count=1)
    total_cons = (
        hourly_cons.reindex(hours).sum(axis=1, min_count=1).fillna(0.0)
        if not hourly_cons.empty
        else pd.Series(0.0, index=hours)
    )
    out["balance_residual_mw"] = total_gen + net_total - total_cons - out["load_mw"]
    out["_types"] = pd.Series(
        {"generation": sorted(gen.columns), "consumption": sorted(cons.columns)}
    )
    return out


# ---------------------------------------------------------------------------
# Stored values
# ---------------------------------------------------------------------------


def _read_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    frame = pd.read_csv(path)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    return frame.set_index("timestamp").sort_index()


def stored_paths(cfg: PipelineConfig) -> dict[str, Callable[[str], pd.Series | None]]:
    """Stored values per path, as ``lookup(series) -> hourly Series | None``."""
    raw_dir = Path(cfg.data.raw_path)
    raw = _read_csv(raw_dir / "entsoe_prices.csv")
    load_fc = _read_csv(raw_dir / "forecasts" / "entsoe_load" / "load_forecast.csv")
    store_dir = Path(cfg.serving.forecast.store_dir)
    store = InformationStore(store_dir) if store_dir.exists() else None
    store_actuals = (
        store.as_of(None, kind=KIND_ACTUAL, source="entsoe") if store else None
    )
    if store_actuals is not None and not store_actuals.empty:
        store_wide = store_actuals.pivot_table(
            index="valid_time", columns="series", values="value", aggfunc="last"
        )
        store_wide.index = pd.DatetimeIndex(store_wide.index).tz_convert("UTC")
    else:
        store_wide = None

    def from_frame(frame: pd.DataFrame | None) -> Callable[[str], pd.Series | None]:
        def lookup(series: str) -> pd.Series | None:
            if frame is None or series not in frame.columns:
                return None
            return frame[series]

        return lookup

    def load_forecast(series: str) -> pd.Series | None:
        if load_fc is None or series != "forecast:load_mw":
            return None
        return load_fc["load_mw"]

    return {
        "raw_frame": from_frame(raw),
        "load_forecast_cache": load_forecast,
        "store_actual": from_frame(store_wide),
    }


# ---------------------------------------------------------------------------
# Weather
# ---------------------------------------------------------------------------


def weather_rows(cfg: PipelineConfig, days: Sequence[str]) -> list[dict]:
    """Weather cache vs a fresh archive answer, per location and day."""
    rows = []
    raw_dir = Path(cfg.data.raw_path)
    variables = list(cfg.features.weather.variables)
    for location in cfg.features.weather.locations:
        cached = _read_csv(raw_dir / "weather" / f"{location}.csv")
        if cached is None:
            continue
        lat, lon = validate_location(location)
        for day in days:
            payload = get_json_with_retries(
                ARCHIVE_URL,
                {
                    "latitude": lat,
                    "longitude": lon,
                    "start_date": day,
                    "end_date": day,
                    "hourly": ",".join(variables),
                    "timezone": "UTC",
                },
                location,
            )
            hourly = payload["hourly"]
            fresh = pd.DataFrame(
                {
                    v: pd.to_numeric(pd.Series(hourly[v]), errors="coerce")
                    for v in variables
                }
            )
            fresh.index = pd.to_datetime(hourly["time"], utc=True)
            for variable in variables:
                rows.append(
                    _compare(
                        day, f"weather:{location}__{variable}", "weather_cache",
                        fresh[variable], cached.get(variable),
                    )
                )  # fmt: skip
    leaf = cfg.features.forecast.weather
    if not leaf.enabled:
        return rows
    for location in cfg.features.weather.locations:
        cache_dir = (
            raw_dir / "forecasts" / f"previous_runs_{leaf.model}_day{leaf.lead_days}"
        )
        cached = _read_csv(cache_dir / f"{location}.csv")
        if cached is None:
            continue
        lat, lon = validate_location(location)
        fields = [f"{v}_previous_day{leaf.lead_days}" for v in leaf.variables]
        for day in days:
            payload = get_json_with_retries(
                PREVIOUS_RUNS_URL,
                {
                    "latitude": lat,
                    "longitude": lon,
                    "hourly": ",".join(fields),
                    "models": leaf.model,
                    "start_date": day,
                    "end_date": day,
                    "timezone": "UTC",
                },
                location,
            )
            hourly = payload["hourly"]
            index = pd.to_datetime(hourly["time"], utc=True)
            for forecast_variable, field in zip(leaf.variables, fields, strict=True):
                fresh = pd.Series(
                    pd.to_numeric(pd.Series(hourly[field]), errors="coerce").to_numpy(),
                    index=index,
                )
                rows.append(
                    _compare(
                        day, f"forecast:{location}__{forecast_variable}",
                        "previous_runs_cache", fresh, cached.get(forecast_variable),
                    )
                )  # fmt: skip
    return rows


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------


def _compare(
    day: str,
    series: str,
    path: str,
    reference: pd.Series,
    stored: pd.Series | None,
) -> dict:
    row = {"day": day, "series": series, "path": path}
    if stored is None:
        return {**row, "verdict": "absent"}
    joined = pd.DataFrame({"ref": reference, "stored": stored}).loc[reference.index]
    both = joined.dropna()
    diff = (both["stored"] - both["ref"]).abs()
    only_ref = int((joined["ref"].notna() & joined["stored"].isna()).sum())
    only_stored = int((joined["ref"].isna() & joined["stored"].notna()).sum())
    max_diff = float(diff.max()) if len(diff) else np.nan
    if joined["ref"].isna().all() and joined["stored"].isna().all():
        return {**row, "verdict": "ok", "note": "unpublished: missing in both"}
    if both.empty and joined["stored"].isna().all():
        verdict = "not stored"
    elif len(both) and max_diff > TOLERANCE:
        verdict = "DIFFERS"
    elif only_stored:
        verdict = "stored extra"
    else:
        verdict = "ok"
    return {
        **row,
        "verdict": verdict,
        "hours_compared": len(both),
        "max_abs_diff": max_diff,
        "mean_diff": float((both["stored"] - both["ref"]).mean())
        if len(both)
        else np.nan,
        "ref_only_hours": only_ref,
        "stored_only_hours": only_stored,
    }


def audit(cfg: PipelineConfig, days: Sequence[str], weather: bool) -> pd.DataFrame:
    """Run every check; one row per day × series × stored path."""
    client = entsoe_client(require_api_key())
    neighbours = list(cfg.features.external.cross_border.neighbours)
    paths = stored_paths(cfg)
    rows: list[dict] = []
    for day in days:
        logger.info("auditing %s", day)
        try:
            ref = reference_day(client, day, neighbours)
        except Exception as exc:  # noqa: BLE001 - one failing day must not stop the audit
            logger.warning(
                "%s: reference query failed: %s: %s",
                day,
                type(exc).__name__,
                redact_api_key(str(exc))[:300],
            )
            rows.append(
                {"day": day, "series": "*", "path": "*", "verdict": "query failed"}
            )
            continue
        types = ref.pop("_types")
        rows.append(
            {
                "day": day,
                "series": "_types",
                "path": "entsoe",
                "verdict": "info",
                "note": (
                    f"generation={types['generation']} "
                    f"consumption={types['consumption']}"
                ),
            }
        )
        residual = ref.pop("balance_residual_mw").dropna()
        rows.append(
            {
                "day": day,
                "series": "balance_residual_mw",
                "path": "entsoe",
                "verdict": "info",
                "mean_diff": float(residual.mean()) if len(residual) else np.nan,
                "max_abs_diff": float(residual.abs().max())
                if len(residual)
                else np.nan,
                "hours_compared": len(residual),
            }
        )
        for series, reference in ref.items():
            for path, lookup in paths.items():
                stored = lookup(series)
                if stored is None:
                    continue
                rows.append(_compare(day, series, path, reference, stored))
    if weather:
        rows.extend(weather_rows(cfg, days))
    return pd.DataFrame(rows)


def summary_markdown(rows: pd.DataFrame) -> str:
    """Per series and path: verdict counts and the largest difference."""
    checked = rows[~rows["verdict"].isin(["info"])]
    lines = [
        "# Ingest audit",
        "",
        "| series | path | ok | differs | other | max abs diff | days differing |",
        "|---|---|---|---|---|---|---|",
    ]
    for (series, path), part in checked.groupby(["series", "path"]):
        differs = part[part["verdict"] == "DIFFERS"]
        n_ok = int((part["verdict"] == "ok").sum())
        lines.append(
            f"| {series} | {path} | {n_ok} | {len(differs)} "
            f"| {int((~part['verdict'].isin(['ok', 'DIFFERS'])).sum())} "
            f"| {part['max_abs_diff'].max():.2f} | {', '.join(differs['day'])} |"
        )
    balance = rows[rows["series"] == "balance_residual_mw"]
    lines += [
        "",
        "## Energy balance (generation + net imports − storage consumption − load)",
        "",
        "| day | mean residual MW | max abs MW |",
        "|---|---|---|",
    ]
    for _, row in balance.iterrows():
        lines.append(
            f"| {row['day']} | {row['mean_diff']:.0f} | {row['max_abs_diff']:.0f} |"
        )
    types = rows[rows["series"] == "_types"]
    lines += ["", "## Production types", ""]
    lines += [f"- {row['day']}: {row['note']}" for _, row in types.iterrows()]
    return "\n".join(lines) + "\n"  # fmt: skip


def main(argv: list[str] | None = None) -> None:
    """Parse arguments, run the audit, write the outputs."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--config", default=None, help="Config YAML (default: params.yaml)."
    )
    parser.add_argument("--days", nargs="*", default=None, help="Local delivery days.")
    parser.add_argument("--no-weather", action="store_true", help="Skip Open-Meteo.")
    parser.add_argument("--out", default="reports/data_audit", help="Output directory.")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    for noisy in ("src", "urllib3", "entsoe"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    cfg = load_config(args.config)
    rows = audit(cfg, args.days or DEFAULT_DAYS, weather=not args.no_weather)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows.to_csv(out / "audit_rows.csv", index=False)
    (out / "audit_summary.md").write_text(summary_markdown(rows), encoding="utf-8")
    logger.info("audit written to %s", out)


if __name__ == "__main__":
    main()
