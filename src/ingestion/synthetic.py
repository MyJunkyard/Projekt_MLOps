"""ingestion/synthetic.py — synthetic price, load and generation data.

Schema-compatible stand-ins for the ENTSO-E downloads, used by offline
dev/CI runs (gated by ``data.entsoe.allow_synthetic``) and by tests. The
synthetic weather generator lives in ``src.ingestion.weather.synthetic``.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from src.common.columns import TIMESTAMP_COL
from src.ingestion.entsoe_frames import SOURCE_PSR_TYPES, check_sources


def generate_synthetic_generation(
    timestamps: pd.Series | pd.DatetimeIndex,
    sources: Sequence[str],
    seed: int = 42,
) -> pd.DataFrame:
    """Generate synthetic per-source generation columns for timestamps.

    Plausible shapes per source (schema-compatible fallback for offline
    runs and tests): solar follows a daylight half-sine (zero at night),
    wind is a slow multi-day sinusoid clipped at zero, coal/gas carry a
    smooth base with daily modulation, nuclear/hydro are near-constant.

    Args:
        timestamps: Hourly tz-aware UTC timestamps to generate values for.
        sources: Generation source names (keys of ``SOURCE_PSR_TYPES``).
        seed: Random seed for reproducibility.

    Returns:
        A DataFrame indexed like ``timestamps`` (positional 0..n-1) with
        one float ``{source}_mw`` column per requested source.

    Raises:
        ValueError: If a source is not a known generation source.
    """
    check_sources(sources)
    rng = np.random.default_rng(seed)
    n = len(timestamps)
    hours = np.asarray(pd.DatetimeIndex(timestamps).hour, dtype=float)
    time_steps = np.arange(n, dtype=float)
    daylight = np.clip(np.sin(np.pi * (hours - 6.0) / 12.0), 0.0, None)

    shapes: dict[str, np.ndarray] = {
        "solar": 1200.0 * daylight,
        "wind": np.clip(
            1500.0
            + 1000.0 * np.sin(2 * np.pi * time_steps / 72.0)
            + rng.normal(0, 200.0, size=n),
            0.0,
            None,
        ),
        "coal": 8000.0
        + 800.0 * np.sin(2 * np.pi * time_steps / 24.0)
        + rng.normal(0, 150.0, size=n),
        "gas": 3000.0
        + 600.0 * np.sin(2 * np.pi * time_steps / 24.0 + 1.0)
        + rng.normal(0, 150.0, size=n),
        "nuclear": 7000.0 + rng.normal(0, 50.0, size=n),
        "hydro": 1000.0
        + 200.0 * np.sin(2 * np.pi * time_steps / (24 * 7.0))
        + rng.normal(0, 50.0, size=n),
    }
    return pd.DataFrame(
        {f"{source}_mw": np.clip(shapes[source], 0.0, None) for source in sources},
        index=pd.DatetimeIndex(timestamps),
    )


def generate_synthetic_data(
    n_hours: int = 50000,
    seed: int = 42,
    include_load: bool = True,
    include_generation: bool = False,
    generation_sources: Sequence[str] | None = None,
    start: pd.Timestamp | str = "2020-01-01",
) -> pd.DataFrame:
    """Generate synthetic hourly electricity price data.

    Price = base (50) + daily seasonality (sine, amplitude 10)
            + weekly seasonality (sine, amplitude 5) + noise (std 5)
    With occasional price spikes (×3 for 0.5% of rows)
    and occasional negative prices (0.1% of rows, realistic for electricity).

    Args:
        n_hours: Number of hourly timestamps to generate.
        seed: Random seed for reproducibility.
        include_load: Whether to also generate a synthetic ``load_mw`` column.
        include_generation: Whether to also generate synthetic
            ``{source}_mw`` generation columns so the
            fallback stays schema-compatible with generation-mix runs.
        generation_sources: Sources to generate when
            ``include_generation`` is true; defaults to all known sources.
        start: First timestamp (naive values are taken as UTC).

    Returns:
        A DataFrame with columns ``timestamp`` (tz-aware UTC) and
        ``price_eur_mwh`` (float), plus ``load_mw`` (float) when
        ``include_load`` is true and ``{source}_mw`` columns when
        ``include_generation`` is true.
    """
    rng = np.random.default_rng(seed)

    first = pd.Timestamp(start)
    first = first.tz_localize("UTC") if first.tzinfo is None else first
    timestamps = pd.date_range(start=first.tz_convert("UTC"), periods=n_hours, freq="h")

    # Base price components
    time_steps = np.arange(n_hours, dtype=float)
    base = 50.0
    daily_seasonality = 10.0 * np.sin(2 * np.pi * time_steps / 24)
    weekly_seasonality = 5.0 * np.sin(2 * np.pi * time_steps / (24 * 7))
    noise = rng.normal(0, 5.0, size=n_hours)

    price = base + daily_seasonality + weekly_seasonality + noise

    # Price spikes (multiply by 3 for 0.5% of rows)
    spike_mask = rng.random(n_hours) < 0.005
    price[spike_mask] *= 3.0

    # Negative prices (flip sign for 0.1% of rows)
    negative_mask = rng.random(n_hours) < 0.001
    price[negative_mask] = -np.abs(price[negative_mask])

    df = pd.DataFrame({TIMESTAMP_COL: timestamps, "price_eur_mwh": price})

    if include_load:
        # Synthetic actual load (MW): strong daily/weekly seasonality plus
        # noise, loosely correlated with the price seasonality. Keeps the
        # synthetic fallback schema-compatible with real ENTSO-E downloads
        # made with features.external.load.enabled: true.
        load = (
            10000.0
            + 3000.0 * np.sin(2 * np.pi * time_steps / 24)
            + 1500.0 * np.sin(2 * np.pi * time_steps / (24 * 7))
            + rng.normal(0, 500.0, size=n_hours)
        )
        df["load_mw"] = load

    if include_generation:
        sources = (
            generation_sources
            if generation_sources is not None
            else sorted(SOURCE_PSR_TYPES)
        )
        generation = generate_synthetic_generation(timestamps, sources, seed=seed)
        df = pd.concat(
            [df.reset_index(drop=True), generation.reset_index(drop=True)], axis=1
        )

    return df
