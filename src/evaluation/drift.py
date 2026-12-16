"""evaluation/drift.py — forecast quality and input drift by distance from training.

A model trained once on data up to ``data.train_end`` is scored on val and
test periods that lie further and further from its training data. This module
measures how its accuracy and its inputs change with that distance, without
retraining:

- **Distance buckets** — every delivery date gets the index of its
  ``bucket_days``-long block since ``train_end`` (the first val day, because
  splits are half-open: train < ``train_end`` ≤ val).
- **Skill** — a run's MAE divided by a naive baseline's MAE on the same
  periods. Raw MAE follows price volatility; the ratio removes most of it.
- **Same season** — skill per quarter-of-year × year. Season and distance
  are confounded in a single fixed split; comparing the same season across
  years separates them.
- **Gap trend** — the slope of the daily MAE difference between two runs
  over distance, with a Newey–West (HAC) standard error. A growing gap means
  one feature set degrades faster than the other.
- **Input drift** — per feature family and bucket, the share of values
  outside the training [p1, p99] range (≈ 2 % without drift) and the median
  standardised mean shift.

All functions are pure (frames in, frames out). ``scripts/drift_by_distance.py``
loads the predictions and the superset and prints the tables.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats

from src.common.columns import DELIVERY_DATE_COL, SLOT_COL, Y_PRED_COL, Y_TRUE_COL
from src.common.schema import ColumnRole, FeatureSchema
from src.modeling.baselines import PersistenceModel, SeasonalNaiveModel
from src.modeling.comparison import newey_west_lags

MODULE_LOGGER_NAME = "src.evaluation.drift"
logger = logging.getLogger(MODULE_LOGGER_NAME)

#: Column names of the naive baselines in an error frame.
PERSISTENCE = "persistence"
SEASONAL_NAIVE = "seasonal_naive"
BASELINES = (PERSISTENCE, SEASONAL_NAIVE)

#: Error-frame bookkeeping column (``val`` / ``test``).
SPLIT_COL = "split"

#: Days per year, for slopes per year.
_DAYS_PER_YEAR = 365.25


def bucket_days(months: int) -> int:
    """Length in days of a bucket of ``months`` average months (3 → 91)."""
    if months < 1:
        raise ValueError(f"months must be >= 1, got {months}")
    return round(months * _DAYS_PER_YEAR / 12)


def distance_days(delivery_dates: npt.ArrayLike, train_end: date) -> np.ndarray:
    """Days between each delivery date and ``train_end`` (the first val day = 0).

    Args:
        delivery_dates: Tz-naive local delivery dates.
        train_end: ``data.train_end``.

    Returns:
        Integer array aligned with ``delivery_dates``.
    """
    dates = pd.DatetimeIndex(np.asarray(delivery_dates).ravel())
    return np.asarray((dates - pd.Timestamp(train_end)).days, dtype=np.int64)


def distance_buckets(
    delivery_dates: npt.ArrayLike, train_end: date, months: int = 3
) -> np.ndarray:
    """Bucket index of each delivery date: whole ``months``-blocks since ``train_end``.

    Dates before ``train_end`` (training data) get negative indices.

    Args:
        delivery_dates: Tz-naive local delivery dates.
        train_end: ``data.train_end``.
        months: Bucket length in average months.

    Returns:
        Integer array aligned with ``delivery_dates``.
    """
    return distance_days(delivery_dates, train_end) // bucket_days(months)


def baseline_forecasts(
    keys: pd.DataFrame,
    history: pd.Series,
    *,
    resolution: str,
    season_length: int,
    publication_lag_hours: int | None = None,
) -> pd.DataFrame:
    """Persistence and seasonal-naive forecasts for the given target periods.

    Args:
        keys: ``delivery_date``, ``slot`` and optionally ``lead`` (0 when
            absent) of the target periods.
        history: The period target by ``(delivery_date, slot)``
            (``modeling.baselines.target_lookup``).
        resolution: Temporal resolution.
        season_length: Seasonal-naive season in origin periods.
        publication_lag_hours: ``training.loader.target_publication_lag``.

    Returns:
        Frame aligned with ``keys`` with columns ``persistence`` and
        ``seasonal_naive`` (NaN where the reference period is missing).
    """
    lead = keys["lead"].to_numpy() if "lead" in keys else np.zeros(len(keys), int)
    models = {
        PERSISTENCE: PersistenceModel(resolution, publication_lag_hours),
        SEASONAL_NAIVE: SeasonalNaiveModel(
            season_length, resolution, publication_lag_hours
        ),
    }
    out = {
        name: model.predict_grid(
            keys[DELIVERY_DATE_COL].to_numpy()[:, None],
            keys[SLOT_COL].to_numpy()[:, None],
            np.asarray(lead)[:, None],
            history,
        )[:, 0]
        for name, model in models.items()
    }
    return pd.DataFrame(out, index=keys.index)


def error_frame(
    predictions: Mapping[str, pd.DataFrame], baselines: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Absolute errors of every run (and the baselines) on their common periods.

    Args:
        predictions: Label → predictions with ``delivery_date``, ``slot``,
            ``y_true``, ``y_pred`` and optionally ``split``.
        baselines: Optional frame indexed by ``(delivery_date, slot)`` with
            baseline forecasts (:func:`baseline_forecasts`).

    Returns:
        Frame indexed by ``(delivery_date, slot)`` with ``y_true``, one
        absolute-error column per label (and per baseline), and ``split``
        when the predictions carry it. Only periods present in every run
        (and with every baseline value) are kept.

    Raises:
        ValueError: If ``predictions`` is empty or no period is shared.
    """
    if not predictions:
        raise ValueError("error_frame needs at least one run")
    columns: dict[str, pd.Series] = {}
    y_true: pd.Series | None = None
    split: pd.Series | None = None
    for label, df in predictions.items():
        indexed = df.set_index([DELIVERY_DATE_COL, SLOT_COL])
        indexed = indexed[~indexed.index.duplicated(keep="last")]
        columns[label] = (indexed[Y_PRED_COL] - indexed[Y_TRUE_COL]).abs()
        if y_true is None:
            y_true = indexed[Y_TRUE_COL]
            if SPLIT_COL in indexed:
                split = indexed[SPLIT_COL]
    frame = pd.DataFrame(columns).dropna()
    if y_true is None:  # unreachable: predictions is non-empty
        raise ValueError("error_frame needs at least one run")
    frame.insert(0, Y_TRUE_COL, y_true.reindex(frame.index))
    if baselines is not None:
        for name in baselines.columns:
            baseline = baselines[name].reindex(frame.index)
            frame[name] = (baseline - frame[Y_TRUE_COL]).abs()
        frame = frame.dropna()
    if split is not None:
        frame[SPLIT_COL] = split.reindex(frame.index)
    if frame.empty:
        raise ValueError("the runs share no target period")
    dropped = {label: len(df) - len(frame) for label, df in predictions.items()}
    if any(dropped.values()):
        logger.info("Periods dropped to align runs/baselines: %s", dropped)
    return frame.sort_index()


def _error_columns(errors: pd.DataFrame) -> list[str]:
    return [c for c in errors.columns if c not in (Y_TRUE_COL, SPLIT_COL)]


def _dates(errors: pd.DataFrame) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(errors.index.get_level_values(DELIVERY_DATE_COL))


def mae_by_bucket(
    errors: pd.DataFrame, train_end: date, months: int = 3
) -> pd.DataFrame:
    """MAE of every error column per distance bucket.

    Args:
        errors: :func:`error_frame` output.
        train_end: ``data.train_end``.
        months: Bucket length in average months.

    Returns:
        One row per bucket: ``first`` / ``last`` delivery date, ``n_days``,
        ``split`` (the splits present), then the MAE of each error column.
    """
    dates = _dates(errors)
    buckets = distance_buckets(dates, train_end, months)
    grouped = errors[_error_columns(errors)].groupby(buckets)
    table = grouped.mean()
    day_groups = pd.Series(dates, index=errors.index).groupby(buckets)
    table.insert(0, "first", day_groups.min().dt.date)
    table.insert(1, "last", day_groups.max().dt.date)
    table.insert(2, "n_days", day_groups.nunique())
    if SPLIT_COL in errors:
        splits = (
            errors[SPLIT_COL]
            .groupby(buckets)
            .agg(lambda s: "+".join(sorted(s.dropna().unique())))
        )
        table.insert(3, SPLIT_COL, splits)
    table.index.name = "bucket"
    return table


def skill_by_bucket(
    errors: pd.DataFrame,
    train_end: date,
    months: int = 3,
    reference: str = PERSISTENCE,
) -> pd.DataFrame:
    """Run MAE / ``reference`` MAE per distance bucket (< 1 = beats the reference).

    Args:
        errors: :func:`error_frame` output with the ``reference`` column.
        train_end: ``data.train_end``.
        months: Bucket length in average months.
        reference: Error column used as the denominator.

    Returns:
        :func:`mae_by_bucket` with each run column (not the baselines)
        replaced by its ratio to ``reference``; the ``reference`` MAE is
        kept as ``<reference>_mae``.

    Raises:
        KeyError: If ``reference`` is not an error column.
    """
    if reference not in errors:
        raise KeyError(f"reference column {reference!r} not in the error frame")
    mae = mae_by_bucket(errors, train_end, months)
    runs = [c for c in _error_columns(errors) if c not in BASELINES]
    skill = mae.drop(columns=[c for c in BASELINES if c in mae])
    skill[runs] = mae[runs].div(mae[reference], axis=0)
    skill[f"{reference}_mae"] = mae[reference]
    return skill


def same_season(errors: pd.DataFrame, reference: str = PERSISTENCE) -> pd.DataFrame:
    """Skill (run MAE / ``reference`` MAE) per run, quarter-of-year and year.

    Args:
        errors: :func:`error_frame` output with the ``reference`` column.
        reference: Error column used as the denominator.

    Returns:
        Index ``(run, quarter)`` (quarter ``"Q1"``..``"Q4"``), one column per
        year; NaN where a quarter-year has no data.
    """
    dates = _dates(errors)
    keys = [dates.year, "Q" + pd.Series(dates.quarter, dtype=str).to_numpy()]
    mae = errors[_error_columns(errors)].groupby(keys).mean()
    mae.index.names = ["year", "quarter"]
    runs = [c for c in _error_columns(errors) if c not in BASELINES]
    ratio = mae[runs].div(mae[reference], axis=0)
    long = ratio.stack().rename("skill").reset_index()
    long = long.rename(columns={long.columns[2]: "run"})
    table = long.pivot_table(index=["run", "quarter"], columns="year", values="skill")
    order = {label: i for i, label in enumerate(runs)}
    return table.sort_index(key=lambda idx: idx.map(lambda v: order.get(v, v)))


@dataclass(frozen=True)
class TrendResult:
    """Linear trend of the daily MAE gap between two runs over distance.

    Attributes:
        run_a: Reference run label.
        run_b: Candidate run label (the gap is ``b − a``).
        n_days: Delivery days in the regression.
        mean_gap: Mean daily MAE gap (positive: ``b`` is worse).
        intercept: Fitted gap at distance 0.
        slope_per_year: Change of the gap per year of distance.
        se: Newey–West standard error of the slope.
        lags: HAC lags used.
        p_value: Two-sided p-value of ``slope == 0`` (t with ``n − 2`` df).
    """

    run_a: str
    run_b: str
    n_days: int
    mean_gap: float
    intercept: float
    slope_per_year: float
    se: float
    lags: int
    p_value: float


def daily_gap(errors: pd.DataFrame, run_a: str, run_b: str) -> pd.Series:
    """Daily MAE of ``run_b`` minus daily MAE of ``run_a``, by delivery date."""
    for label in (run_a, run_b):
        if label not in errors:
            raise KeyError(f"run {label!r} not in the error frame")
    by_day = errors[[run_a, run_b]].groupby(level=DELIVERY_DATE_COL).mean()
    return (by_day[run_b] - by_day[run_a]).sort_index()


def hac_slope(
    y: npt.ArrayLike, x: npt.ArrayLike, lags: int | None = None
) -> tuple[float, float, float, int]:
    """OLS ``y = a + b x`` with a Newey–West (Bartlett) standard error of ``b``.

    Args:
        y: Response (e.g. a daily loss differential), in time order.
        x: Regressor (e.g. distance in years).
        lags: HAC lags; ``None`` uses ``comparison.newey_west_lags(n)``.

    Returns:
        ``(intercept, slope, se_slope, lags)``.

    Raises:
        ValueError: With fewer than 3 observations or a constant ``x``.
    """
    y_arr = np.asarray(y, dtype=float)
    x_arr = np.asarray(x, dtype=float)
    n = len(y_arr)
    if n < 3 or np.ptp(x_arr) == 0:
        raise ValueError("hac_slope needs >= 3 observations and a varying x")
    X = np.column_stack([np.ones(n), x_arr])
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ X.T @ y_arr
    resid = y_arr - X @ beta
    lag_count = newey_west_lags(n) if lags is None else min(int(lags), n - 1)
    scores = X * resid[:, None]
    meat = scores.T @ scores
    for lag in range(1, lag_count + 1):
        weight = 1.0 - lag / (lag_count + 1)
        cross = scores[lag:].T @ scores[:-lag]
        meat += weight * (cross + cross.T)
    cov = xtx_inv @ meat @ xtx_inv
    return float(beta[0]), float(beta[1]), float(np.sqrt(cov[1, 1])), lag_count


def gap_trend(
    errors: pd.DataFrame, run_a: str, run_b: str, train_end: date
) -> TrendResult:
    """Trend of the daily MAE gap ``run_b − run_a`` over distance from training.

    Args:
        errors: :func:`error_frame` output.
        run_a: Reference run label.
        run_b: Candidate run label.
        train_end: ``data.train_end``.

    Returns:
        The fitted trend (slope per year with HAC standard error).
    """
    gap = daily_gap(errors, run_a, run_b)
    years = distance_days(gap.index, train_end) / _DAYS_PER_YEAR
    intercept, slope, se, lags = hac_slope(gap.to_numpy(), years)
    n = len(gap)
    t_stat = slope / se if se > 0 else np.inf * np.sign(slope)
    p_value = (
        float(2 * stats.t.sf(abs(t_stat), df=n - 2)) if np.isfinite(t_stat) else 0.0
    )
    return TrendResult(
        run_a=run_a,
        run_b=run_b,
        n_days=n,
        mean_gap=float(gap.mean()),
        intercept=intercept,
        slope_per_year=slope,
        se=se,
        lags=lags,
        p_value=p_value,
    )


def _feature_columns(frame: pd.DataFrame, schema: FeatureSchema) -> dict[str, str]:
    """Numeric feature column → family, for columns present in ``frame``."""
    return {
        name: spec.family
        for name, spec in schema.columns.items()
        if spec.role == ColumnRole.FEATURE
        and name in frame
        and pd.api.types.is_numeric_dtype(frame[name])
    }


def column_drift(
    frame: pd.DataFrame,
    schema: FeatureSchema,
    train_mask: npt.ArrayLike,
    buckets: npt.ArrayLike,
    quantiles: tuple[float, float] = (0.01, 0.99),
) -> pd.DataFrame:
    """Per feature column and bucket: share outside the train range, mean shift.

    Args:
        frame: Superset rows (features as known at each row's origin).
        schema: The superset's feature schema (column families).
        train_mask: Boolean mask of the training rows.
        buckets: Distance bucket per row (:func:`distance_buckets`); training
            rows (negative buckets) are ignored.
        quantiles: Training quantiles that bound the "in range" interval.

    Returns:
        Long frame with ``column``, ``family``, ``bucket``, ``share_outside``
        (fraction of non-NaN values outside the training quantile range) and
        ``shift`` (``|mean − train mean| / train std``; NaN for a constant
        training column).
    """
    train = np.asarray(train_mask, dtype=bool)
    bucket_arr = np.asarray(buckets)
    cols = _feature_columns(frame, schema)
    values = frame[list(cols)].astype(float)
    train_vals = values[train]
    lo = train_vals.quantile(quantiles[0])
    hi = train_vals.quantile(quantiles[1])
    mean = train_vals.mean()
    std = train_vals.std().replace(0.0, np.nan)
    later = ~train & (bucket_arr >= 0)
    rows = []
    for bucket in np.unique(bucket_arr[later]):
        part = values[later & (bucket_arr == bucket)]
        present = part.notna()
        outside = ((part < lo) | (part > hi)) & present
        share = outside.sum() / present.sum().replace(0, np.nan)
        shift = (part.mean() - mean).abs() / std
        rows.append(
            pd.DataFrame(
                {
                    "column": list(cols),
                    "family": list(cols.values()),
                    "bucket": int(bucket),
                    "share_outside": share.to_numpy(),
                    "shift": shift.to_numpy(),
                }
            )
        )
    if not rows:
        return pd.DataFrame(
            columns=["column", "family", "bucket", "share_outside", "shift"]
        )
    return pd.concat(rows, ignore_index=True)


def family_drift(
    column_table: pd.DataFrame, statistic: str = "share_outside"
) -> pd.DataFrame:
    """Median of a :func:`column_drift` statistic per family (rows) and bucket."""
    return column_table.pivot_table(
        index="family", columns="bucket", values=statistic, aggfunc="median"
    )


def top_drifting_columns(
    column_table: pd.DataFrame, buckets: Sequence[int] | None = None, n: int = 10
) -> pd.DataFrame:
    """Columns with the highest mean ``share_outside`` over the given buckets.

    Args:
        column_table: :func:`column_drift` output.
        buckets: Buckets to average over (default: all).
        n: Number of columns.

    Returns:
        ``column``, ``family``, mean ``share_outside`` and mean ``shift``,
        sorted descending by ``share_outside``.
    """
    table = column_table
    if buckets is not None:
        table = table[table["bucket"].isin(list(buckets))]
    summary = (
        table.groupby(["column", "family"], as_index=False)[["share_outside", "shift"]]
        .mean()
        .sort_values("share_outside", ascending=False)
    )
    return summary.head(n).reset_index(drop=True)


def to_markdown(table: pd.DataFrame, floatfmt: str = ".3f", index: bool = True) -> str:
    """Render a frame as a GitHub markdown table (no ``tabulate`` dependency)."""
    frame = table.reset_index() if index else table
    headers = [str(c) for c in frame.columns]

    def cell(value: object) -> str:
        if isinstance(value, (float, np.floating)):
            return "—" if np.isnan(value) else format(value, floatfmt)
        return str(value)

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines += [
        "| " + " | ".join(cell(v) for v in row) + " |"
        for row in frame.itertuples(index=False)
    ]
    return "\n".join(lines)
