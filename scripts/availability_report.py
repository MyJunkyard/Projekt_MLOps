r"""scripts/availability_report.py — when ENTSO-E actuals are really published.

Usage (from the repository root, venv active)::

    python scripts/availability_report.py --config configs/production.yaml
    python scripts/availability_report.py --checks 10:30 11:00 11:30 --periods 8 9 10

Reads the information store that the availability probe fills
(``python -m src store fetch --actuals --days 2`` every 15 minutes in the
late morning, ``scripts/probe_store_fetch.ps1``). The first time an hour of a
series appears in the store is when it was published, up to the probe
interval (the first-seen time is an upper bound; the previous fetch is the
lower bound). Hours that were already published at a day's first probe run
are censored and left out of the lag statistics.

Three tables, per ENTSO-E series (local market time):

1. **Publication lag** — ``first seen − end of the period``, in hours
   (count, p50, p90, max), over the hours that ended while the probe ran.
2. **Lag at decision time** — at each ``--checks`` time, how many hours
   behind the series is: ``check − end of the newest period seen by then``
   (p50, p90, max over the probe days). The day-ahead features need the
   period ending ``1 + availability_lag_hours`` before the 12:00 origin.
3. **Availability by period** — the share of probe days on which the period
   starting at each ``--periods`` local hour was in by each check time.

A check counts for a day only when the probe fetched within 20 minutes
before it. Nothing is written unless ``--out`` is given (a CSV prefix).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.common.clock import market_tz  # noqa: E402
from src.config.loader import load_config  # noqa: E402
from src.ingestion.manifest import SOURCE_ENTSOE  # noqa: E402
from src.store import KIND_ACTUAL, InformationStore  # noqa: E402
from src.store.fetch import FORECAST_GROUP_PREFIX  # noqa: E402

#: A check is observed when the probe fetched at most this long before it.
CHECK_TOLERANCE = pd.Timedelta(minutes=20)

_ONE_HOUR = pd.Timedelta(hours=1)


def build_parser() -> argparse.ArgumentParser:
    """Command-line interface."""
    parser = argparse.ArgumentParser(
        prog="availability_report",
        description="Publication lag of ENTSO-E actuals from the probe's store.",
    )
    parser.add_argument("--config", default=None, help="Config (default params.yaml).")
    parser.add_argument(
        "--checks",
        nargs="+",
        default=["10:30", "11:00", "11:30", "12:00"],
        help="Local decision times (HH:MM).",
    )
    parser.add_argument(
        "--periods",
        nargs="+",
        type=int,
        default=[8, 9, 10],
        help="Local start hours of the periods to check.",
    )
    parser.add_argument("--out", type=Path, default=None, help="CSV prefix.")
    return parser


def _hours(delta: pd.Series) -> pd.Series:
    return delta / _ONE_HOUR


def _probe_days(log: pd.DataFrame, tz: str) -> pd.DataFrame:
    """Fetch times of successful ENTSO-E actuals fetches with their local date."""
    ok = log[
        (log["source"] == SOURCE_ENTSOE)
        & (log["status"] == "ok")
        & ~log["group"].astype(str).str.startswith(FORECAST_GROUP_PREFIX)
    ]
    times = pd.DataFrame(
        {"fetch": pd.to_datetime(ok["knowledge_time"], utc=True).drop_duplicates()}
    ).sort_values("fetch")
    times["day"] = times["fetch"].dt.tz_convert(tz).dt.tz_localize(None).dt.normalize()
    return times


def publication_lag(first: pd.DataFrame, probes: pd.DataFrame) -> pd.DataFrame:
    """Lag statistics over hours that ended while the probe ran (table 1)."""
    day_start = probes.groupby("day")["fetch"].min()
    rows = []
    for series, part in first.groupby("series"):
        end = part["valid_time"] + _ONE_HOUR
        fetch_day = part["first_seen"].map(
            lambda t: probes.loc[probes["fetch"] <= t, "day"].max()
        )
        first_fetch = fetch_day.map(day_start)
        uncensored = (end > first_fetch) & (part["first_seen"] > first_fetch)
        lag = _hours(part.loc[uncensored, "first_seen"] - end[uncensored])
        rows.append(
            {
                "series": series,
                "n_hours": int(uncensored.sum()),
                "censored": int((~uncensored).sum()),
                "lag_p50_h": lag.median(),
                "lag_p90_h": lag.quantile(0.9),
                "lag_max_h": lag.max(),
            }
        )
    return pd.DataFrame(rows)


def _check_times(probes: pd.DataFrame, checks: Sequence[str], tz: str) -> pd.DataFrame:
    """Every observed (day, check) as a UTC instant."""
    rows = []
    for day in probes["day"].unique():
        for check in checks:
            local = pd.Timestamp(f"{pd.Timestamp(day).date()} {check}")
            instant = local.tz_localize(tz).tz_convert("UTC")
            fetches = probes["fetch"]
            recent = (fetches <= instant) & (fetches > instant - CHECK_TOLERANCE)
            if recent.any():
                rows.append({"day": day, "check": check, "instant": instant})
    return pd.DataFrame(rows)


def lag_at_checks(first: pd.DataFrame, checks: pd.DataFrame) -> pd.DataFrame:
    """Hours behind at each decision time (table 2)."""
    rows = []
    for series, part in first.groupby("series"):
        for check, at in checks.groupby("check"):
            behind = []
            for instant in at["instant"]:
                seen = part.loc[part["first_seen"] <= instant, "valid_time"]
                if not seen.empty:
                    behind.append((instant - (seen.max() + _ONE_HOUR)) / _ONE_HOUR)
            values = pd.Series(behind, dtype=float)
            rows.append(
                {
                    "series": series,
                    "check": check,
                    "days": len(values),
                    "behind_p50_h": values.median(),
                    "behind_p90_h": values.quantile(0.9),
                    "behind_max_h": values.max(),
                }
            )
    return pd.DataFrame(rows)


def availability_by_period(
    first: pd.DataFrame, checks: pd.DataFrame, periods: Sequence[int], tz: str
) -> pd.DataFrame:
    """Share of days a period was in by each check (table 3)."""
    seen = first.set_index(["series", "valid_time"])["first_seen"]
    rows = []
    for series in sorted(first["series"].unique()):
        for check, at in checks.groupby("check"):
            row: dict[str, object] = {"series": series, "check": check, "days": len(at)}
            for hour in periods:
                hits = []
                for day, instant in zip(at["day"], at["instant"], strict=True):
                    start = (
                        (pd.Timestamp(day) + pd.Timedelta(hours=hour))
                        .tz_localize(tz)
                        .tz_convert("UTC")
                    )
                    when = seen.get((series, start), pd.NaT)
                    hits.append(bool(pd.notna(when) and when <= instant))
                row[f"{hour:02d}:00"] = float(np.mean(hits)) if hits else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def main(argv: Sequence[str] | None = None) -> int:
    """Print the three availability tables."""
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    tz = market_tz(cfg.data.entsoe.bidding_zone)
    store = InformationStore(cfg.serving.forecast.store_dir)
    first = store.first_seen(kind=KIND_ACTUAL, source=SOURCE_ENTSOE)
    # Day-ahead prices are published before delivery: no publication lag.
    first = first[first["series"] != cfg.data.target_col]
    probes = _probe_days(store.read_fetch_log(), tz)
    if first.empty or probes.empty:
        sys.stdout.write(
            f"No probe data in {cfg.serving.forecast.store_dir} yet — run "
            "`python -m src store fetch --actuals --days 2` on a schedule first.\n"
        )
        return 1
    checks = _check_times(probes, args.checks, tz)
    if checks.empty:
        sys.stdout.write(
            f"No probe fetch within {CHECK_TOLERANCE} before any of {args.checks} "
            "(local) — schedule the probe around the decision times.\n"
        )
        return 1
    tables = {
        "publication_lag": publication_lag(first, probes),
        "lag_at_checks": lag_at_checks(first, checks),
        "availability_by_period": availability_by_period(
            first, checks, args.periods, tz
        ),
    }
    days = probes["day"].dt.date.unique()
    sys.stdout.write(
        f"\nProbe days: {len(days)} ({days.min()} .. {days.max()}), "
        f"{len(probes)} fetches\n"
    )
    for name, table in tables.items():
        sys.stdout.write(
            f"\n{name}\n" + table.to_string(index=False, float_format="%.2f") + "\n"
        )
        if args.out is not None:
            table.to_csv(f"{args.out}_{name}.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
