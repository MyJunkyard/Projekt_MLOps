"""config/models/data.py — the ``data`` and ``temporal`` sections."""

from __future__ import annotations

from datetime import date
from typing import Annotated, Any

from pydantic import (
    Field,
    NonNegativeInt,
    PositiveInt,
    field_validator,
    model_validator,
)

from src.config.models.base import StrictModel
from src.config.models.vocabulary import (
    FillMethod,
    ForecastStrategy,
    SplitMode,
    TargetAggregation,
    TemporalResolution,
)


class EntsoeConfig(StrictModel):
    """``data.entsoe`` — ENTSO-E Transparency Platform download settings.

    ``start_date`` and ``end_date`` are delivery dates in the bidding zone's
    local time, both inclusive.
    They set the one window every ingested source covers (prices, load,
    generation, cross-border flows and weather; ``src/ingestion/window.py``).
    ``end_date: null`` means "up to now": the window moves on every run, so
    pin it for reproducible data. A moving window extends the raw caches
    incrementally: only the new hours are downloaded, plus the last
    ``refresh_overlap_days`` before the cached end again (late or revised
    values); ``python -m src ingest --full-refresh`` downloads everything.
    """

    bidding_zone: str = "PL"
    start_date: date = date(2018, 1, 1)
    end_date: date | None = None
    allow_synthetic: bool = False
    refresh_overlap_days: Annotated[int, Field(ge=0)] = 7

    @model_validator(mode="after")
    def _end_not_before_start(self) -> "EntsoeConfig":
        """``end_date`` is inclusive, so it may equal ``start_date``."""
        if self.end_date is not None and self.end_date < self.start_date:
            raise ValueError(
                f"data.entsoe.end_date {self.end_date} is before "
                f"start_date {self.start_date}"
            )
        return self

    @model_validator(mode="before")
    @classmethod
    def _reject_include_load(cls, data: Any) -> Any:
        """Point the unsupported ``include_load`` key to its feature leaf."""
        if isinstance(data, dict) and "include_load" in data:
            raise ValueError(
                "data.entsoe.include_load is not supported — load is acquired "
                "when features.external.load.enabled is true"
            )
        return data

    @field_validator("bidding_zone", mode="before")
    @classmethod
    def _zone_not_empty(cls, v: object) -> str:
        """Normalize the bidding zone code and reject empty values.

        Only a structural guard lives here: require a string, strip
        whitespace, uppercase, require non-empty. Authoritative Area-code
        validation lives in
        ``src.ingestion.entsoe_client.resolve_bidding_zone`` (offline, against
        the bundled ``entsoe.mappings.Area`` enum) so this leaf model
        stays free of third-party imports and cannot drift from the
        installed ``entsoe-py`` version.

        Args:
            v: Raw ``data.entsoe.bidding_zone`` value from ``params.yaml``.

        Returns:
            The normalized (stripped, uppercased) bidding zone code.

        Raises:
            ValueError: If the zone is not a string or is empty after stripping.
        """
        if not isinstance(v, str):
            raise ValueError(
                f"data.entsoe.bidding_zone must be a non-empty string, got {v!r}"
            )
        zone = v.strip().upper()
        if not zone:
            raise ValueError("data.entsoe.bidding_zone must be a non-empty string")
        return zone


class SplitConfig(StrictModel):
    """``data.split`` — how the train/val/test boundaries are set.

    ``fixed`` uses ``data.train_end`` / ``data.val_end`` (the research
    setup: every run scores the same test window). ``rolling`` anchors the
    split to ``data_end``, the newest delivery day with a complete price
    series, so a retrain always uses the most recent data:

    - test = the last ``test_days`` days up to ``data_end``;
    - val = the ``val_days`` days before the test window;
    - train = everything before val.

    The resolved dates are logged on the run, and evaluate reuses them.
    """

    mode: SplitMode = "fixed"
    val_days: PositiveInt = 182
    test_days: PositiveInt = 28


class DataConfig(StrictModel):
    """``data`` — paths, columns, split boundaries, and imputation policy.

    The split boundaries are local delivery dates and half-open: a row
    belongs to train when its delivery date is before ``train_end``, to val
    before ``val_end``, and to test from ``val_end`` up to (excluding)
    ``test_end``. ``test_end: null`` lets the test set run to the end of the
    data. Under ``split.mode: rolling`` all three are resolved at run time and
    must be absent from the config.

    Imputation: the target is never imputed; ingest fails on a missing
    target hour. ``max_gap_periods`` is the longest run of missing hours of
    an input series that ingest fills with ``fill_method``; the default 0
    fills nothing, so a gap stays NaN and training drops the rows of runs
    that select the column. The archives are complete (audit 2026-12), so a
    gap there is a finding, not something to paper over.
    """

    raw_path: str = "data/raw/"
    superset_dir: str = "data/processed/superset/"
    reference_path: str = "data/reference/reference.parquet"
    target_col: str
    split: SplitConfig = SplitConfig()
    # Local delivery dates: a row belongs to the split of its delivery date.
    train_end: date | None = None
    val_end: date | None = None
    test_end: date | None = None
    max_gap_periods: NonNegativeInt = 0
    fill_method: FillMethod = "ffill"
    add_is_imputed_flag: bool = True
    drop_long_gaps: bool = True
    entsoe: EntsoeConfig = EntsoeConfig()

    @model_validator(mode="before")
    @classmethod
    def _drop_date_col(cls, data: Any) -> Any:
        """Accept the deprecated ``date_col`` key and drop it.

        The timestamp column is always ``timestamp``
        (``src.common.columns.TIMESTAMP_COL``). Configs logged with older
        runs still carry ``date_col: timestamp``; that value is accepted so
        a run's logged config keeps validating.

        TODO: Stage 5 - reject the key once no registered model's logged
        config carries it.

        Raises:
            ValueError: If ``date_col`` is not ``timestamp``.
        """
        if not isinstance(data, dict) or "date_col" not in data:
            return data
        if data["date_col"] != "timestamp":
            raise ValueError(
                f"data.date_col ({data['date_col']!r}) is deprecated; the "
                "timestamp column is always 'timestamp' — remove data.date_col"
            )
        return {key: value for key, value in data.items() if key != "date_col"}

    @model_validator(mode="after")
    def _split_dates_match_mode(self) -> "DataConfig":
        """Fixed needs ordered dates; rolling resolves them, so forbids them.

        Raises:
            ValueError: If a fixed split lacks ``train_end``/``val_end`` or
                its boundaries are not strictly increasing, or a rolling
                split sets any boundary.
        """
        if self.split.mode == "rolling":
            given = [
                name
                for name in ("train_end", "val_end", "test_end")
                if getattr(self, name) is not None
            ]
            if given:
                raise ValueError(
                    f"data.{', data.'.join(given)} must be absent when "
                    "data.split.mode is rolling (the boundaries are resolved "
                    "from the data at run time)"
                )
            return self
        if self.train_end is None or self.val_end is None:
            raise ValueError(
                "data.train_end and data.val_end are required when "
                "data.split.mode is fixed"
            )
        if self.val_end <= self.train_end:
            raise ValueError(
                f"data.val_end ({self.val_end}) must be after "
                f"data.train_end ({self.train_end})"
            )
        if self.test_end is not None and self.test_end <= self.val_end:
            raise ValueError(
                f"data.test_end ({self.test_end}) must be after "
                f"data.val_end ({self.val_end})"
            )
        return self


class TemporalConfig(StrictModel):
    """``temporal`` — data resolution, forecast horizon, and strategy.

    ``strategy`` selects how the horizon is trained. Every origin is a
    delivery period (a day at hourly and daily resolution, a week at weekly),
    so an hourly multi-step horizon covers whole delivery days: 24, 48, ...,
    168 hours (the day-ahead auction and up to six days after it).
    ``single_step`` forecasts each superset row from its own origin and
    ignores ``horizon``.

    ``target_aggregation`` sets how the hourly target becomes a daily or
    weekly value: ``load_weighted`` (the default) weights each hour's price
    by its actual load, the closest available stand-in for a volume-weighted
    price (ENTSO-E publishes no PL day-ahead volume); ``mean`` is the plain
    time-weighted average. It has no effect at hourly resolution; at daily
    and weekly, ``load_weighted`` requires ``features.external.load.enabled``
    (checked on :class:`PipelineConfig`).
    """

    resolution: TemporalResolution = "hourly"
    horizon: PositiveInt = 24
    strategy: ForecastStrategy = "single_step"
    target_aggregation: TargetAggregation = "load_weighted"

    @model_validator(mode="after")
    def _hourly_horizon_whole_days(self) -> "TemporalConfig":
        """An hourly multi-step horizon is 1..7 whole delivery days."""
        if (
            self.resolution == "hourly"
            and self.strategy != "single_step"
            and (self.horizon % 24 or self.horizon > 168)
        ):
            raise ValueError(
                "temporal.horizon at hourly resolution covers whole delivery "
                f"days: 24, 48, ..., 168 (got {self.horizon})"
            )
        return self

    @property
    def effective_target_aggregation(self) -> TargetAggregation:
        """The aggregation actually applied (always ``mean`` at hourly)."""
        return "mean" if self.resolution == "hourly" else self.target_aggregation

    @property
    def pandas_freq(self) -> str:
        """Pandas frequency alias for the resolution (``"h"``, ``"D"``, ``"W"``)."""
        return {"hourly": "h", "daily": "D", "weekly": "W"}[self.resolution]
