"""modeling/bundle.py — the multi-step data bundle and the naive-baseline lags.

:class:`HorizonBundle` is what training fits a multi-step strategy on and
what evaluation rebuilds for the test split; the helpers resolve the
seasonal-naive season and the publication delay of the period target.
"""

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.common.clock import SLOTS_PER_DAY, market_tz
from src.common.columns import DELIVERY_DATE_COL, SLOT_COL
from src.common.schema import FeatureSchema
from src.config.models import PipelineConfig
from src.modeling.baselines import target_lookup
from src.modeling.horizon import (
    HorizonGrid,
    HorizonSplit,
    StepLayout,
    assemble_grid,
    lead0_steps,
    split_grid,
    step_layout,
)

MODULE_LOGGER_NAME = "src.modeling.bundle"
logger = logging.getLogger(MODULE_LOGGER_NAME)


#: Default seasonal-naive season (one week) in origin periods per resolution:
#: 7 days at hourly and daily resolution, 1 week at weekly. Used by
#: :func:`resolve_naive_period` when no explicit ``evaluation.naive_period``
#: is supplied.
_NAIVE_PERIOD_DEFAULT_BY_RESOLUTION: dict[str, int] = {
    "hourly": 7,
    "daily": 7,
    "weekly": 1,
}


def resolve_naive_period(resolution: str, naive_period: int | None = None) -> int:
    """Resolve the seasonal-naive season in origin periods.

    The season is counted on the origin grid — days at hourly and daily
    resolution, weeks at weekly — which is also the grid of every per-step
    series of a multi-step run. When it is not supplied, one week is used.

    Args:
        resolution: ``temporal.resolution`` (``hourly``, ``daily``,
            ``weekly``).
        naive_period: Optional explicit season in origin periods.

    Returns:
        The season in origin periods (>= 1).

    Raises:
        ValueError: If the resolved period is not positive, or the resolution
            is unknown and no explicit ``naive_period`` is given.
    """
    if naive_period is None:
        try:
            naive_period = _NAIVE_PERIOD_DEFAULT_BY_RESOLUTION[resolution]
        except KeyError as exc:
            raise ValueError(
                f"Unknown temporal.resolution {resolution!r}; expected one of "
                f"{sorted(_NAIVE_PERIOD_DEFAULT_BY_RESOLUTION)} — or set "
                "naive_period explicitly."
            ) from exc
    naive_period = int(naive_period)
    if naive_period <= 0:
        raise ValueError(
            f"naive_period must be a positive int (got {naive_period!r}) — "
            "the seasonal-naive denominator would be empty."
        )
    return naive_period


def row_naive_lag(resolution: str, naive_period: int) -> int:
    """The seasonal-naive lag in superset rows (24 slots per day at hourly).

    Metrics on a series of superset rows (``single_step`` runs, the lead-0
    analysis view) compare each row with the row ``naive_period`` origin
    periods earlier; at hourly resolution that is ``24 * naive_period`` rows.
    """
    return naive_period * SLOTS_PER_DAY if resolution == "hourly" else naive_period


def target_publication_lag(cfg: PipelineConfig) -> int | None:
    """When the period target of the day before the origin is known.

    ``None`` when every value is known (prices); the load's publication delay
    when a daily/weekly target is load-weighted (``common.clock.fresh_lag``).
    """
    if cfg.temporal.effective_target_aggregation == "load_weighted":
        return cfg.features.external.load.availability_lag_hours
    return None


@dataclass(frozen=True)
class HorizonBundle:
    """Multi-step data for the ``direct`` / ``shared`` / ``native`` strategies.

    Returned by ``training.loader.load_superset_features`` for every strategy except
    ``single_step`` (which keeps its 5-tuple). Built by
    :func:`build_horizon_bundle`, which evaluation reuses for the test split.

    Attributes:
        parts: ``[train, val, test]`` valid origins (``modeling.horizon``).
        grid: Every origin before splitting (sequence models read it).
        layout: Lead and slot of each step.
        feature_cols: Selected feature columns (no ``horizon_step``).
        subset_schema: Superset schema narrowed to the selection.
        frame: The full superset.
        strategy: ``"direct"``, ``"shared"`` or ``"native"``.
        tz: Market timezone.
        history: The period target by ``(delivery_date, slot)`` — what the
            naive baselines forecast from.
        target_lag: Publication delay of the period target
            (:func:`target_publication_lag`).
    """

    parts: list[HorizonSplit]
    grid: HorizonGrid
    layout: StepLayout
    feature_cols: list[str]
    subset_schema: FeatureSchema
    frame: pd.DataFrame
    strategy: str
    tz: str
    history: pd.Series
    target_lag: int | None

    @property
    def horizon(self) -> int:
        """Number of steps H."""
        return self.layout.horizon

    @property
    def row_counts(self) -> dict[str, int]:
        """Valid origins per split (logged as ``n_rows_*``)."""
        return {
            name: len(part)
            for name, part in zip(("train", "val", "test"), self.parts, strict=True)
        }


def build_horizon_bundle(
    frame: pd.DataFrame,
    feature_cols: list[str],
    subset_schema: FeatureSchema,
    cfg: PipelineConfig,
) -> HorizonBundle:
    """Build the multi-step bundle from the superset.

    Args:
        frame: The full superset (NaN rows kept; an origin with a NaN in any
            selected feature of any step, or in any target, is dropped).
        feature_cols: Selected feature columns.
        subset_schema: Schema of the selection (alignments).
        cfg: Pipeline config (target, splits, resolution, horizon, strategy).

    Returns:
        The :class:`HorizonBundle`.
    """
    layout = step_layout(cfg.temporal.resolution, cfg.temporal.horizon)
    tz = market_tz(cfg.data.entsoe.bidding_zone)
    target_col = cfg.data.target_col
    grid = assemble_grid(
        frame, feature_cols, subset_schema, target_col, layout, cfg.data
    )
    parts = [split_grid(grid, split, tz) for split in (0, 1, 2)]
    logger.info(
        "Horizon bundle (%s, H=%d): %d valid origins, %d dropped (missing values "
        "or crossing a split boundary)",
        cfg.temporal.strategy,
        layout.horizon,
        int(grid.valid.sum()),
        int((~grid.valid).sum()),
    )
    return HorizonBundle(
        parts=parts,
        grid=grid,
        layout=layout,
        feature_cols=list(feature_cols),
        subset_schema=subset_schema,
        frame=frame,
        strategy=cfg.temporal.strategy,
        tz=tz,
        history=target_lookup(frame, target_col),
        target_lag=target_publication_lag(cfg),
    )


def lead0_view(
    bundle: HorizonBundle, split: int, Y_pred: np.ndarray
) -> tuple[pd.DataFrame, np.ndarray]:
    """The superset rows of the origins' own periods, with their forecasts.

    The steps with lead 0 target the origin's own period(s) — the 24 hours of
    the delivery day at hourly resolution. Their features are exactly the
    superset rows ``(O, slot)``, which is what the residual analysis needs.

    Args:
        bundle: The horizon bundle.
        split: 0 train, 1 val, 2 test.
        Y_pred: ``(n, H)`` forecasts of that split.

    Returns:
        ``(rows, y_pred)`` ordered by origin, then step.
    """
    part = bundle.parts[split]
    steps = lead0_steps(bundle.layout)
    keyed = bundle.frame.set_index([DELIVERY_DATE_COL, SLOT_COL])
    dates = np.repeat(pd.DatetimeIndex(part.origin_dates).to_numpy(), len(steps))
    slots = np.tile(bundle.layout.slot[steps], len(part))
    rows = keyed.loc[pd.MultiIndex.from_arrays([dates, slots])].reset_index()
    return rows, np.asarray(Y_pred, dtype=float)[:, steps].ravel()
