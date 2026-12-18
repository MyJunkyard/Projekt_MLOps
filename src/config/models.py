"""config/models.py — Pydantic schema of ``params.yaml``.

The single source of truth for the configuration *shape*: every key in
``params.yaml`` has a typed field here, and unknown keys are rejected
(``extra="forbid"``) so typos fail at load time instead of mid-run.
``params.yaml`` remains the source of truth for the *values*.

Layering rule: this module is a strict leaf — it must import nothing
from ``src`` (only stdlib + pydantic). Every other package may depend on
it; nothing it depends on can depend back, so import cycles are
structurally impossible.

Design notes:

- **Required vs defaulted fields.** Only fields with no sensible default
  are required (``data.target_col``, ``model.type``, and ``data.train_end``
  / ``data.val_end`` under a fixed split); everything else defaults to its
  effective value
  (e.g. a missing ``mlflow.promote_to_production`` means "only the
  promotion gate moves the champion").
- **Dates are ``datetime.date``.** Pydantic parses the YAML strings once
  at load time; ``pd.Timestamp(d, tz="UTC")`` and entsoe-py both accept
  ``date`` objects directly.
- **Vocabulary Literals live here** (``SupportedMetric``,
  ``WeatherVariable``, ...). They are the contract the validators and the
  pipeline code share; a parametrized test pins
  ``SupportedMetric`` to what ``common.metrics.compute_metrics``
  actually implements.
- **Sub-config signatures.** Consumer functions take the narrowest
  sub-model they consume (``DataConfig``, ``ModelConfig``, ...) rather
  than the whole ``PipelineConfig`` — dependencies stay explicit.
"""

from __future__ import annotations

from datetime import date
from typing import Annotated, Any, Literal, get_args

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveInt,
    field_validator,
    model_validator,
)

# ---------------------------------------------------------------------------
# Vocabulary (shared contracts, defined here so this module stays a leaf)
# ---------------------------------------------------------------------------

#: Metric names understood by ``common.metrics.compute_metrics`` (no
#: ``mape``; ``mase`` is opt-in; see ``docs/metrics_research.md``). Kept in
#: lock-step with what
#: ``common.metrics`` actually implements by the parametrized contract
#: test ``TestSupportedMetricContract``.
SupportedMetric = Literal["mae", "rmse", "smape", "rmae", "mase", "r2"]

SUPPORTED_METRICS: frozenset[str] = frozenset(get_args(SupportedMetric))

#: Open-Meteo hourly weather variables.
WeatherVariable = Literal[
    "temperature_2m",
    "wind_speed_100m",
    "shortwave_radiation",
    "cloud_cover",
    "precipitation",
]

#: Weather variables of the day-ahead forecast leaf (``features.forecast.weather``):
#: the ones JMA GSM archives in the Open-Meteo Previous Runs API since 2016.
ForecastWeatherVariable = Literal[
    "temperature_2m",
    "cloud_cover",
    "precipitation",
    "wind_speed_10m",
]

#: Weather models of the Previous Runs API the forecast leaf may pin.
ForecastWeatherModel = Literal["jma_gsm"]

#: ENTSO-E generation sources mapped to ``*_mw`` columns.
GenerationSource = Literal["wind", "solar", "coal", "gas", "nuclear", "hydro"]

#: ENTSO-E neighbour areas for cross-border physical flows (EXP-006).
#: Each zone ``Z`` yields a raw ``flow_{z.lower()}_mw`` column at
#: ingest and ``flow_{z.lower()}_mw_lag{L}h`` after availability alignment.
CrossBorderZone = Literal["DE_LU", "CZ", "SK", "LT", "SE_4"]

TemporalResolution = Literal["hourly", "daily", "weekly"]

#: Forecast-horizon training strategies (EXP-014/015).
#: ``single_step`` fits ``X_t -> y_t`` and ignores ``temporal.horizon``
#: for training; ``direct`` trains one
#: model per horizon step; ``shared`` uses ``horizon_step`` as a feature;
#: ``native`` is for models that decode all H steps themselves (the TFT,
#: EXP-021) — the pipeline scores every step.
ForecastStrategy = Literal["single_step", "direct", "shared", "native"]
TargetAggregation = Literal["mean", "load_weighted"]
#: Diebold–Mariano comparison mode (``modeling.comparison``).
DMMode = Literal["one_step", "trajectory"]

FillMethod = Literal["ffill", "interpolate"]

# How the train/val/test boundaries are set (``data.split.mode``): ``fixed``
# reads them from ``data.train_end`` / ``data.val_end``; ``rolling`` derives
# them from the newest complete delivery day of the data at run time.
SplitMode = Literal["fixed", "rolling"]

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]


class _Strict(BaseModel):
    """Base for all config models: unknown keys are rejected.

    A typo in ``params.yaml`` (e.g. ``raw_pat``) must fail validation at
    load time, not silently disappear. Adding a key to ``params.yaml``
    therefore requires adding the field here in the same change — the
    model is the source of truth for the configuration shape.
    """

    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# Section models (order follows params.yaml, top to bottom)
# ---------------------------------------------------------------------------


class EntsoeConfig(_Strict):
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


class SplitConfig(_Strict):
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


class DataConfig(_Strict):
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


class TemporalConfig(_Strict):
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


class FeatureLeaf(_Strict):
    """Base of every feature config leaf ``features.<area>.<leaf>``.

    Each leaf produces exactly one feature family ``<area>.<leaf>``
    (``src/common/families.py``; the one-to-one mapping is pinned by a
    test). ``enabled`` means "the superset contains this family" — never
    "this run uses it" (that is ``features.select``).
    """

    enabled: bool = False


def _unique_sorted(v: list[Any]) -> list[Any]:
    """Dedupe and sort a list-valued setting (order carries no meaning)."""
    return sorted(set(v))


#: Largest publication delay with a known period on ``D - 1`` at the origin
#: (gate closure 12:00 local: a period ending at 11:00 needs a delay of 0..1).
MAX_PUBLICATION_LAG_HOURS = 11


class SeasonalConfig(_Strict):
    """Same-slot values of earlier periods (target-relative features).

    ``fresh`` is the freshest same-slot value known at the origin (``D - 1``
    for prices, ``D - 1`` or ``D - 2`` for actuals depending on the slot);
    ``weekly`` the same slot one week earlier (hourly/daily resolution);
    ``extra_periods`` further fixed lags in periods (days at hourly/daily,
    weeks at weekly), each >= 2 so it is always known at the origin.
    """

    fresh: bool = True
    weekly: bool = True
    extra_periods: list[Annotated[int, Field(ge=2)]] = []

    @field_validator("extra_periods")
    @classmethod
    def _dedupe_sort_extra_periods(cls, v: list[Any]) -> list[Any]:
        """Dedupe and sort: the values are a set, order carries no meaning."""
        return _unique_sorted(v)


class _ObservedSeriesSettings(_Strict):
    """Origin-relative and seasonal settings of an observed hourly series.

    ``recent_hours`` are offsets before the series' cutoff (0 = the last
    published hour); ``rolling_windows`` are rolling-mean windows in hours
    ending at the cutoff; ``seasonal`` adds the same-slot lags.
    """

    recent_hours: list[NonNegativeInt] = [0, 1, 2]
    rolling_windows: list[PositiveInt] = [24]
    seasonal: SeasonalConfig = SeasonalConfig()

    @field_validator("recent_hours", "rolling_windows")
    @classmethod
    def _dedupe_sort_series_settings(cls, v: list[Any]) -> list[Any]:
        """Dedupe and sort: the values are a set, order carries no meaning."""
        return _unique_sorted(v)


# -- calendar ---------------------------------------------------------------


class CalendarBasicConfig(FeatureLeaf):
    """``features.calendar.basic`` — hour, day of week, month, week of year,
    holiday and workday flags (family ``calendar.basic``).

    Computed on the local delivery date and slot of the target period.
    Columns that carry no information at the resolution are dropped
    (``hour`` at daily, also the weekday columns at weekly).
    """


class CalendarHolidayAdjacentConfig(FeatureLeaf):
    """``features.calendar.holiday_adjacent`` — distance to the nearest
    holidays and ``is_long_weekend`` (a run of >= 3 days off, bridge days
    included; family ``calendar.holiday_adjacent``)."""


class CalendarConfig(_Strict):
    """``features.calendar`` — calendar area."""

    basic: CalendarBasicConfig = CalendarBasicConfig()
    holiday_adjacent: CalendarHolidayAdjacentConfig = CalendarHolidayAdjacentConfig()


# -- weather ----------------------------------------------------------------


class WeatherLevelConfig(FeatureLeaf, _ObservedSeriesSettings):
    """``features.weather.level`` — weather observations per location (family
    ``weather.level``), from the area's ``variables`` × ``locations``.

    Archive values up to the cutoff stand in for the observations a
    forecaster has at the origin: recent values, rolling means and same-slot
    lags (``_ObservedSeriesSettings``).
    """


class WeatherDerivativeConfig(FeatureLeaf):
    """``features.weather.derivative`` — smoothed weather derivatives
    (family ``weather.derivative``).

    One derivative per configured ``variables`` entry, location, ``order``
    and smoothing window (the same smooth-then-difference recipe as
    ``features.target.derivative``), sampled at the cutoff. Validated on
    :class:`WeatherConfig`: requires ``weather.level`` and ``variables`` ⊆ the
    area's variables. Columns are named ``{location}__{variable}_diff_{n}_w{w}``.
    """

    variables: list[WeatherVariable] = ["wind_speed_100m"]
    order: list[PositiveInt] = [1]
    smooth_windows: list[PositiveInt] = [3]

    @field_validator("order", "smooth_windows")
    @classmethod
    def _dedupe_sort(cls, v: list[Any]) -> list[Any]:
        """Dedupe and sort: the values are a set, order carries no meaning."""
        return _unique_sorted(v)


class WeatherConfig(_Strict):
    """``features.weather`` — Open-Meteo weather area.

    ``variables``, ``locations`` and ``allow_synthetic`` are area-level
    *acquisition* settings shared by both leaves (ingest downloads them once
    whenever ``level`` is enabled). ``allow_synthetic`` gates the synthetic
    weather fallback explicitly: with the default ``false`` a failed download
    raises and featurise refuses a synthetic-marked cache.
    ``availability_lag_hours`` is the delay after which an hour's observation
    is treated as known (it sets the cutoff of both leaves).
    """

    variables: list[WeatherVariable] = [
        "temperature_2m",
        "wind_speed_100m",
        "shortwave_radiation",
        "cloud_cover",
        "precipitation",
    ]
    locations: list[str] = ["warsaw"]
    allow_synthetic: bool = False
    availability_lag_hours: Annotated[
        int, Field(ge=0, le=MAX_PUBLICATION_LAG_HOURS)
    ] = 1
    level: WeatherLevelConfig = WeatherLevelConfig()
    derivative: WeatherDerivativeConfig = WeatherDerivativeConfig()

    @property
    def acquired(self) -> bool:
        """Whether ingest/featurise need the weather data at all."""
        return self.level.enabled

    @field_validator("locations")
    @classmethod
    def _locations_non_empty_lowercase(cls, v: list[str]) -> list[str]:
        """Locations are cache-file keys: non-empty, lowercase, unique."""
        if not v:
            raise ValueError("features.weather.locations must not be empty")
        for loc in v:
            if not loc or loc != loc.lower():
                raise ValueError(
                    f"features.weather.locations entries must be lowercase "
                    f"non-empty strings, got {loc!r}"
                )
        if len(set(v)) != len(v):
            raise ValueError("features.weather.locations contains duplicates")
        return v

    @model_validator(mode="after")
    def _derivative_needs_level(self) -> "WeatherConfig":
        """A derivative needs its level columns and a configured variable.

        Checked only while the derivative leaf is enabled, so a narrowed
        ``variables`` list does not fail for an unused leaf.
        """
        if self.derivative.enabled:
            if not self.level.enabled:
                raise ValueError(
                    "features.weather.derivative requires "
                    "features.weather.level.enabled: true — derivatives are "
                    "computed from the level columns"
                )
            unknown = sorted(set(self.derivative.variables) - set(self.variables))
            if unknown:
                raise ValueError(
                    f"features.weather.derivative.variables {unknown} not in "
                    f"features.weather.variables {sorted(self.variables)}"
                )
        return self


# -- target history ---------------------------------------------------------


class TargetRecentConfig(FeatureLeaf):
    """``features.target.recent`` — the last known prices (family
    ``target.recent``).

    Every price of ``D - 1`` is known at the origin of ``D``; ``hours`` are
    offsets before the last of them (0 = ``D - 1`` 23:00 local).
    """

    hours: list[NonNegativeInt] = [0, 1, 2, 3, 6, 12, 23]

    @field_validator("hours")
    @classmethod
    def _dedupe_sort(cls, v: list[Any]) -> list[Any]:
        """Dedupe and sort: the values are a set, order carries no meaning."""
        return _unique_sorted(v)


class TargetRollingConfig(FeatureLeaf):
    """``features.target.rolling`` — rolling mean/std of the price over the
    ``windows`` hours ending at the last known price (family
    ``target.rolling``)."""

    windows: list[PositiveInt] = [24, 168]

    @field_validator("windows")
    @classmethod
    def _dedupe_sort(cls, v: list[Any]) -> list[Any]:
        """Dedupe and sort: the values are a set, order carries no meaning."""
        return _unique_sorted(v)


class TargetDerivativeConfig(FeatureLeaf):
    """``features.target.derivative`` — smoothed price derivatives at the last
    known price (family ``target.derivative``): one column per ``order`` ×
    ``smooth_windows``."""

    order: list[PositiveInt] = [1, 2]
    smooth_windows: list[PositiveInt] = [3, 6, 12]

    @field_validator("order", "smooth_windows")
    @classmethod
    def _dedupe_sort(cls, v: list[Any]) -> list[Any]:
        """Dedupe and sort: the values are a set, order carries no meaning."""
        return _unique_sorted(v)


class TargetSeasonalConfig(FeatureLeaf, SeasonalConfig):
    """``features.target.seasonal`` — same-slot prices of earlier periods
    (family ``target.seasonal``; settings of :class:`SeasonalConfig`)."""


class TargetScaleConfig(FeatureLeaf):
    """``features.target.scale`` — robust level and scale of the price over the
    ``window_hours`` hours ending at the last known price (family
    ``target.scale``): the rolling median and the rolling MAD (scaled by
    1.4826). They are the normalisation statistics of
    ``model.target_transform``."""

    window_hours: PositiveInt = 672


class TargetConfig(_Strict):
    """``features.target`` — price-history area."""

    recent: TargetRecentConfig = TargetRecentConfig()
    rolling: TargetRollingConfig = TargetRollingConfig()
    derivative: TargetDerivativeConfig = TargetDerivativeConfig()
    seasonal: TargetSeasonalConfig = TargetSeasonalConfig()
    scale: TargetScaleConfig = TargetScaleConfig()

    @model_validator(mode="before")
    @classmethod
    def _reject_lag(cls, data: Any) -> Any:
        """Point the unsupported ``lag`` leaf to its replacements."""
        if isinstance(data, dict) and "lag" in data:
            raise ValueError(
                "features.target.lag is not supported — prices are known up to "
                "the end of D-1 at the origin: use features.target.recent "
                "(hours before the last known price) and features.target."
                "seasonal (same-slot prices of earlier days)"
            )
        return data


# -- external actuals -------------------------------------------------------


class _ExternalLeaf(FeatureLeaf, _ObservedSeriesSettings):
    """An external actual, featurised as known at the origin.

    ``availability_lag_hours`` is the publication delay: an hour's value is
    known ``availability_lag_hours`` after the hour ends, which sets the
    cutoff (10:00 local on ``D - 1`` for the default 1 hour). Every raw
    ``*_mw`` column becomes recent values, rolling means and same-slot lags
    taken at or before that cutoff (``_ObservedSeriesSettings``); the raw
    columns never reach the superset.
    """

    availability_lag_hours: Annotated[
        int, Field(ge=0, le=MAX_PUBLICATION_LAG_HOURS)
    ] = 1

    def raw_columns(self) -> list[str]:
        """Raw ingest columns this leaf aligns (configured members only)."""
        raise NotImplementedError

    @classmethod
    def possible_raw_columns(cls) -> list[str]:
        """Every raw column this leaf could ever produce (vocabulary)."""
        raise NotImplementedError


#: Raw actual-load column written by ingest (``features.external.load``).
LOAD_COLUMN = "load_mw"


class ExternalLoadConfig(_ExternalLeaf):
    """``features.external.load`` — actual load (family ``external.load``).

    Also the acquisition switch: ingest downloads load only when enabled.
    """

    def raw_columns(self) -> list[str]:
        """``["load_mw"]``."""
        return [LOAD_COLUMN]

    @classmethod
    def possible_raw_columns(cls) -> list[str]:
        """``["load_mw"]``."""
        return [LOAD_COLUMN]


class ExternalGenerationConfig(_ExternalLeaf):
    """``features.external.generation`` — actual generation per source
    (family ``external.generation``); the acquisition switch for the
    generation download."""

    # No "nuclear" by default: Poland has no operating nuclear plant, so the
    # column would be all-NaN and drop_long_gaps would delete every row.
    sources: list[GenerationSource] = ["coal", "gas", "hydro", "solar", "wind"]

    @field_validator("sources")
    @classmethod
    def _dedupe_sort(cls, v: list[Any]) -> list[Any]:
        """Dedupe and sort: the values are a set, order carries no meaning."""
        return _unique_sorted(v)

    def raw_columns(self) -> list[str]:
        """``{source}_mw`` per configured source."""
        return [f"{source}_mw" for source in self.sources]

    @classmethod
    def possible_raw_columns(cls) -> list[str]:
        """``{source}_mw`` for every known source."""
        return [f"{source}_mw" for source in get_args(GenerationSource)]


#: Prefix of the raw cross-border flow columns. They hold a signed net
#: import, so ingest validation exempts them from the non-negativity check
#: that applies to every other ``*_mw`` column.
SIGNED_FLOW_PREFIX = "flow_"


def flow_column(zone: str) -> str:
    """Raw net-import column for a neighbour zone (``flow_{zone}_mw``)."""
    return f"{SIGNED_FLOW_PREFIX}{zone.lower()}_mw"


class ExternalCrossBorderConfig(_ExternalLeaf):
    """``features.external.cross_border`` — net cross-border physical flows
    (family ``external.cross_border``), one signed ``flow_{zone}_mw``
    (positive = import) per neighbour; also the acquisition switch for the
    flow download (``ingestion.cross_border``)."""

    neighbours: list[CrossBorderZone] = ["CZ", "DE_LU", "LT", "SE_4", "SK"]

    @field_validator("neighbours")
    @classmethod
    def _dedupe_sort(cls, v: list[Any]) -> list[Any]:
        """Dedupe and sort: the values are a set, order carries no meaning."""
        return _unique_sorted(v)

    def raw_columns(self) -> list[str]:
        """``flow_{zone}_mw`` per configured neighbour."""
        return [flow_column(zone) for zone in self.neighbours]

    @classmethod
    def possible_raw_columns(cls) -> list[str]:
        """``flow_{zone}_mw`` for every known neighbour."""
        return [flow_column(zone) for zone in get_args(CrossBorderZone)]


#: Derived series of ``features.external.residual``: residual load
#: (load − wind − solar) and the wind + solar share of load.
RESIDUAL_LOAD_COLUMN = "residual_load_mw"
RES_SHARE_COLUMN = "res_share"


class ExternalRelativeConfig(FeatureLeaf):
    """``features.external.relative`` — scale-free versions of the external
    series (family ``external.relative``).

    For every raw column of the enabled acquisition leaves (load, generation,
    cross-border) and the residual series (when ``external.residual`` is
    enabled), and every window ``w`` in ``windows`` (hours): the deviation of
    the value at the series' cutoff from its rolling mean
    (``{col}_dev_{w}h``) and that deviation over the rolling std
    (``{col}_z_{w}h``; 0 for a constant window). Validated on
    :class:`ExternalConfig`: needs at least one enabled acquisition leaf.
    """

    windows: list[PositiveInt] = [672]

    @field_validator("windows")
    @classmethod
    def _dedupe_sort(cls, v: list[Any]) -> list[Any]:
        """Dedupe and sort: the values are a set, order carries no meaning."""
        return _unique_sorted(v)


class ExternalResidualConfig(FeatureLeaf, _ObservedSeriesSettings):
    """``features.external.residual`` — residual load and RES share (family
    ``external.residual``).

    Derived hourly series ``residual_load_mw`` (load − wind − solar) and
    ``res_share`` ((wind + solar) / load), featurised like the external
    actuals (recent values, rolling means, same-slot lags) at the later of
    the load and generation cutoffs. Above hourly resolution the seasonal
    lags use the period means (``res_share`` = share of the means).
    Validated on :class:`ExternalConfig`: needs load, and generation with
    wind and solar.
    """


class ExternalResidualRelativeConfig(FeatureLeaf):
    """``features.external.residual_relative`` — the ``external.residual``
    features in units of their series' own recent distribution (family
    ``external.residual_relative``).

    Every ``external.residual`` column ``f`` of a series ``s`` becomes
    ``(f − median(s)) / MAD(s)``, with the rolling median and MAD (× 1.4826) of
    ``s`` over the ``window_hours`` ending at the residual cutoff; the MAD is
    floored per series (1 MW for residual load, 0.001 for the RES share). The
    day profile (recent and same-slot values) is kept while the level and
    spread that drift with renewable capacity are divided out. Validated on
    :class:`ExternalConfig`: needs ``external.residual``.
    """

    window_hours: PositiveInt = 672


class ExternalConfig(_Strict):
    """``features.external`` — external-actuals area.

    ``load``, ``generation`` and ``cross_border`` are the acquisition leaves
    (:meth:`leaves`); ``relative``, ``residual`` and ``residual_relative`` are
    derived from them.
    """

    load: ExternalLoadConfig = ExternalLoadConfig()
    generation: ExternalGenerationConfig = ExternalGenerationConfig()
    cross_border: ExternalCrossBorderConfig = ExternalCrossBorderConfig()
    relative: ExternalRelativeConfig = ExternalRelativeConfig()
    residual: ExternalResidualConfig = ExternalResidualConfig()
    residual_relative: ExternalResidualRelativeConfig = ExternalResidualRelativeConfig()

    def leaves(self) -> dict[str, _ExternalLeaf]:
        """The acquisition leaves ``{leaf name: leaf config}`` in a stable order."""
        return {
            "load": self.load,
            "generation": self.generation,
            "cross_border": self.cross_border,
        }

    @property
    def residual_lag_hours(self) -> int:
        """Publication delay of the residual series (the later of load/generation)."""
        return max(
            self.load.availability_lag_hours, self.generation.availability_lag_hours
        )

    @model_validator(mode="after")
    def _derived_leaves_need_sources(self) -> "ExternalConfig":
        """Derived leaves need their sources.

        ``relative`` needs an acquisition leaf; ``residual`` load and
        generation with wind and solar; ``residual_relative`` ``residual``.
        """
        if self.relative.enabled and not any(
            leaf.enabled for leaf in self.leaves().values()
        ):
            raise ValueError(
                "features.external.relative requires at least one of "
                "features.external.load / generation / cross_border enabled — "
                "it is derived from their series"
            )
        if self.residual.enabled:
            missing = []
            if not self.load.enabled:
                missing.append("features.external.load.enabled: true")
            if not self.generation.enabled:
                missing.append("features.external.generation.enabled: true")
            lacking = sorted({"wind", "solar"} - set(self.generation.sources))
            if lacking:
                missing.append(f"features.external.generation.sources with {lacking}")
            if missing:
                raise ValueError(
                    "features.external.residual (load − wind − solar) requires "
                    + "; ".join(missing)
                )
        if self.residual_relative.enabled and not self.residual.enabled:
            raise ValueError(
                "features.external.residual_relative requires "
                "features.external.residual.enabled: true — it rescales the "
                "residual features"
            )
        return self


# -- selection --------------------------------------------------------------


class FeatureSelection(_Strict):
    """``features.select`` — the column subset THIS run trains on.

    Read by training/evaluation only; it never triggers ingest or
    featurise. The default ``features.select: null`` means "all feature
    columns in the materialised superset".

    ``families`` are leaf feature families (``src/common/families.py``,
    e.g. ``calendar.basic``, ``target.seasonal``), matched exactly — no prefixes
    or aliases, so a feature family added later never joins an existing
    selection. ``columns`` adds individual columns (sub-family picks).
    Existence is checked at train time against the superset sidecar
    (``common/selection.resolve_selection``), not here — the superset may
    not exist at config-load time.
    """

    families: list[str] = []
    columns: list[str] = []

    @model_validator(mode="before")
    @classmethod
    def _reject_groups(cls, data: Any) -> Any:
        """Reject the unsupported ``groups`` key with a hint to ``families``."""
        if isinstance(data, dict) and "groups" in data:
            raise ValueError(
                "features.select.groups is not supported — use "
                "features.select.families "
                "(leaf families such as calendar.basic, target.seasonal, "
                "weather.level — see src/common/families.py)"
            )
        return data

    @model_validator(mode="after")
    def _at_least_one_non_empty(self) -> "FeatureSelection":
        """An explicit selection must pick something, with no blank names."""
        blank = [name for name in (*self.families, *self.columns) if not name.strip()]
        if blank:
            raise ValueError(
                f"features.select entries must be non-empty strings, got {blank!r}"
            )
        if not self.families and not self.columns:
            raise ValueError(
                "features.select must list at least one family or column "
                "(omit features.select — null — to train on all columns)"
            )
        return self


class ForecastWeatherConfig(FeatureLeaf):
    """``features.forecast.weather`` — weather forecasts for the target hour.

    Family ``forecast.weather`` (``forecastable``, target-aligned): per
    location of ``features.weather.locations`` the Open-Meteo Previous Runs
    value ``{variable}_previous_day{lead_days}`` of the pinned ``model`` —
    the value predicted ``lead_days`` × 24 h before the hour, so every hour
    of the delivery day was forecast before the 12:00 D−1 origin. Training
    and serving read the same field. ``wind_cube`` adds the cubed 10 m wind
    (needs ``wind_speed_10m``); ``solar_proxy`` adds clear-sky irradiance ×
    a cloud-cover factor (needs ``cloud_cover``).
    """

    model: ForecastWeatherModel = "jma_gsm"
    lead_days: Annotated[int, Field(ge=2, le=7)] = 2
    variables: list[ForecastWeatherVariable] = [
        "temperature_2m",
        "cloud_cover",
        "precipitation",
        "wind_speed_10m",
    ]
    wind_cube: bool = True
    solar_proxy: bool = True

    @field_validator("variables")
    @classmethod
    def _dedupe_sort(cls, v: list[Any]) -> list[Any]:
        """Dedupe and sort: the values are a set, order carries no meaning."""
        return _unique_sorted(v)

    @model_validator(mode="after")
    def _derived_need_their_variable(self) -> "ForecastWeatherConfig":
        """The wind cube needs the wind, the solar proxy the cloud cover."""
        if self.wind_cube and "wind_speed_10m" not in self.variables:
            raise ValueError("features.forecast.weather.wind_cube needs wind_speed_10m")
        if self.solar_proxy and "cloud_cover" not in self.variables:
            raise ValueError("features.forecast.weather.solar_proxy needs cloud_cover")
        return self


class ForecastLoadConfig(FeatureLeaf):
    """``features.forecast.load`` — the ENTSO-E day-ahead load forecast (6.1.B).

    Family ``forecast.load`` (``forecastable``, target-aligned): the forecast
    for the target hour, and its deviation from the actual load's mean over
    ``dev_window_hours`` ending ``dev_gap_hours`` before the hour (known at
    the origin; at least 24 h so the window never reaches past the cutoff).
    """

    dev_window_hours: PositiveInt = 168
    dev_gap_hours: Annotated[int, Field(ge=24)] = 48


class ForecastImpliedConfig(FeatureLeaf):
    """``features.forecast.implied`` — implied wind/solar generation forecast.

    Family ``forecast.implied`` (``forecastable``, target-aligned): the
    location-mean forecast wind cube and solar proxy of
    ``forecast.weather`` times a trailing **capacity factor** — observed
    wind/solar MW over the same forecast proxy, summed over
    ``cf_window_hours`` ending ``cf_gap_hours`` before the hour (known at
    the origin; dividing by past forecasts also absorbs the model's bias).
    Columns: implied wind and solar MW, both capacity factors, and the
    implied residual load (the ``forecast.load`` forecast, else the load one
    week earlier, minus implied wind and solar) as a deviation from the
    residual load's trailing mean (the ``forecast.load`` window and gap).
    """

    cf_window_hours: PositiveInt = 672
    cf_gap_hours: Annotated[int, Field(ge=24)] = 48


class ForecastConfig(_Strict):
    """``features.forecast`` — day-ahead forecasts for the target hour.

    The families are ``forecastable`` and target-aligned: a step reads the
    forecast for its own target hour. Only lead 0 (the first delivery day)
    is served, because a target-aligned value for ``D + 1`` would be a
    forecast made after the origin (:class:`PipelineConfig` validates the
    horizon). TODO: Stage 5 - lead-indexed vintages for longer horizons.
    """

    weather: ForecastWeatherConfig = ForecastWeatherConfig()
    load: ForecastLoadConfig = ForecastLoadConfig()
    implied: ForecastImpliedConfig = ForecastImpliedConfig()

    @property
    def enabled(self) -> bool:
        """Whether any forecast leaf is enabled."""
        return self.weather.enabled or self.load.enabled or self.implied.enabled

    @model_validator(mode="after")
    def _implied_needs_weather(self) -> "ForecastConfig":
        """The implied generation is built from the weather forecast proxies."""
        weather = self.weather
        if self.implied.enabled and not (
            weather.enabled and weather.wind_cube and weather.solar_proxy
        ):
            raise ValueError(
                "features.forecast.implied needs features.forecast.weather enabled "
                "with wind_cube and solar_proxy"
            )
        return self


#: Feature config keys that no longer exist, with where their content lives.
_LEGACY_FEATURE_KEYS: dict[str, str] = {
    "lags": "features.target.recent (hours) and features.target.rolling (windows)",
    "derivatives": "features.target.derivative",
    "generation_mix": "features.external.generation",
    "cross_border_flows": "features.external.cross_border",
    "availability_lags": (
        "availability_lag_hours on features.external.load / generation / cross_border"
    ),
}


class FeaturesConfig(_Strict):
    """``features`` — the feature tree: areas, and leaves that mirror families.

    Every ``features.<area>.<leaf>`` produces exactly one feature family
    ``<area>.<leaf>`` and defaults to *disabled*, so a minimal config yields
    no engineered features. The leaves define what the superset contains;
    ``select`` chooses what a run trains on.
    """

    calendar: CalendarConfig = CalendarConfig()
    weather: WeatherConfig = WeatherConfig()
    target: TargetConfig = TargetConfig()
    external: ExternalConfig = ExternalConfig()
    forecast: ForecastConfig = ForecastConfig()
    select: FeatureSelection | None = None

    @model_validator(mode="after")
    def _forecasts_need_actuals(self) -> "FeaturesConfig":
        """Forecast leaves compare with actuals the external leaves acquire."""
        forecast, external = self.forecast, self.external
        if (forecast.load.enabled or forecast.implied.enabled) and not (
            external.load.enabled
        ):
            raise ValueError(
                "features.forecast.load / implied need features.external.load "
                "enabled (the actual load of their deviation)"
            )
        if forecast.implied.enabled and not (
            external.generation.enabled
            and {"wind", "solar"} <= set(external.generation.sources)
        ):
            raise ValueError(
                "features.forecast.implied needs features.external.generation "
                "enabled with the wind and solar sources (its capacity factors)"
            )
        return self

    @model_validator(mode="before")
    @classmethod
    def _reject_legacy_keys(cls, data: Any) -> Any:
        """Point removed block keys to their place in the feature tree."""
        if isinstance(data, dict):
            legacy = sorted(set(data) & set(_LEGACY_FEATURE_KEYS))
            if legacy:
                hints = "; ".join(f"{k} -> {_LEGACY_FEATURE_KEYS[k]}" for k in legacy)
                raise ValueError(
                    f"features.{legacy[0]} is not supported — the feature "
                    f"config mirrors the feature families: {hints}"
                )
        return data


TargetTransformKind = Literal["asinh"]


class TargetTransformConfig(_Strict):
    """``model.target_transform`` — fit on a normalised target.

    The model is trained on ``asinh((y − median) / MAD)``, with the rolling
    median and MAD of the price over ``window_hours`` known at the origin
    (the ``features.target.scale`` columns, which must be selected). The price
    inputs are normalised the same way, and predictions are mapped back to
    EUR/MWh. ``scale_floor`` bounds the MAD from below (flat periods).
    Supported with every strategy; with ``native`` the sequence samples are
    normalised per delivery day (``training.target_transform``).
    """

    kind: TargetTransformKind = "asinh"
    window_hours: PositiveInt = 672
    scale_floor: Annotated[float, Field(gt=0)] = 1.0


class ModelConfig(_Strict):
    """``model`` — model class (dotted import path) and hyperparameters."""

    type: str
    model_type: str | None = None
    params: dict[str, Any] = {}
    target_transform: TargetTransformConfig | None = None

    @field_validator("type")
    @classmethod
    def _dotted_path(cls, v: str) -> str:
        """``model.type`` must be a dotted import path (at least one dot)."""
        parts = v.split(".")
        if len(parts) < 2 or not all(part and part.isidentifier() for part in parts):
            raise ValueError(
                f"model.type must be a dotted import path like "
                f"'xgboost.XGBRegressor', got {v!r}"
            )
        return v

    @model_validator(mode="after")
    def _model_type_default(self) -> "ModelConfig":
        """Derive ``model_type`` from ``model.type`` when not given.

        ``xgboost.XGBRegressor`` -> ``xgboost``; this short key doubles as
        the MLflow registered-model name (bare names are fine on our
        dedicated server).
        """
        if self.model_type is None:
            object.__setattr__(self, "model_type", self.type.split(".")[0])
        return self


class EvaluationDiagnosticsConfig(_Strict):
    """``evaluation.diagnostics`` — forecast diagnostics beyond the metric set.

    Logged as ``diag_{split}_*`` metrics plus artifacts for the val (train
    time) and test (evaluate) splits (``src/evaluation/diagnostics.py``).
    ``tail_quantile`` is the share of the split's highest and lowest prices
    that form the top and bottom regimes.
    """

    enabled: bool = True
    tail_quantile: Annotated[float, Field(gt=0, lt=0.5)] = 0.05


class EvaluationConfig(_Strict):
    """``evaluation`` — metrics, plots, and residual breakdown columns."""

    primary_metric: SupportedMetric = "mae"
    metrics: list[SupportedMetric] = ["mae", "rmse", "smape", "rmae", "r2"]
    generate_plots: bool = True
    residual_breakdown: list[str] = ["hour", "day_of_week", "month", "is_holiday"]
    # Residual-analysis controls (consumed by src/evaluation/analysis.py).
    residual_quantiles: int = 5
    sample_week: date | None = None
    run_analysis_after_train: bool = True
    # Seasonal period for rMAE/MASE and the seasonal-naive baseline.
    # None = per-resolution default (168 hourly / 7 daily / 1 weekly, see
    # training.loader.resolve_naive_period).
    naive_period: PositiveInt | None = None
    dm_test: bool = True
    # Fixed Diebold–Mariano reference run for `report --dm`.
    dm_reference_run_id: str | None = None
    # DM comparison mode: one-step errors (every run) or whole H-step
    # trajectories (multi-step runs with the same horizon); `--dm-mode`
    # overrides it per report.
    dm_mode: DMMode = "one_step"
    diagnostics: EvaluationDiagnosticsConfig = EvaluationDiagnosticsConfig()

    @field_validator("residual_quantiles")
    @classmethod
    def _quantiles_non_negative(cls, v: int) -> int:
        """``0`` disables price-quantile breakdowns; negatives are nonsense."""
        if v < 0:
            raise ValueError(
                f"evaluation.residual_quantiles must be >= 0 (0 disables), got {v}"
            )
        return v

    @model_validator(mode="after")
    def _primary_in_metrics(self) -> "EvaluationConfig":
        """The comparison metric must be among the computed metrics."""
        if self.primary_metric not in self.metrics:
            raise ValueError(
                f"evaluation.primary_metric ({self.primary_metric!r}) must be "
                f"listed in evaluation.metrics ({self.metrics})"
            )
        return self


#: Tags the pipeline assigns itself. A user-supplied ``mlflow.run_tags`` entry
#: with one of these keys never reaches MLflow — see the validator below. Owned
#: here (``config`` is a strict leaf that imports nothing from ``src``) and
#: *imported* by ``tracking.training_runs``, not duplicated.
RESERVED_RUN_TAGS = frozenset(
    {
        "stage",
        "params_hash",
        "git_commit",
        "manifest_sha256",
        "superset_path",
        "superset_materialisation_hash",
    }
)


class PromotionConfig(_Strict):
    """``mlflow.promotion`` — the challenger → champion gate of ``promote``.

    Both models are scored on the challenger's test window. The challenger
    is promoted when its MAE is lower (if ``require_lower_mae``) and the
    Diebold–Mariano test does not find it significantly worse at
    ``dm_alpha``.
    """

    dm_alpha: Annotated[float, Field(gt=0, lt=1)] = 0.05
    dm_mode: DMMode = "trajectory"
    require_lower_mae: bool = True


class MlflowConfig(_Strict):
    """``mlflow`` — tracking, experiment, registry, and promotion policy.

    Every newly registered non-baseline version gets ``challenger_alias``.
    ``promote_to_production: true`` also moves ``champion_alias`` at train
    time (the research setup); with ``false`` (the default, fail-safe) only
    ``python -m src promote`` moves it, through the ``promotion`` gate.
    """

    tracking_uri: str = "http://localhost:5000"
    experiment_name: str = "energy-forecast"
    supported_model_types: list[str] = ["xgboost"]
    champion_alias: str = "champion"
    challenger_alias: str = "challenger"
    promote_to_production: bool = False
    promotion: PromotionConfig = PromotionConfig()
    run_tags: dict[str, str] = {}

    @model_validator(mode="after")
    def _distinct_aliases(self) -> MlflowConfig:
        """The champion and challenger aliases must differ.

        Raises:
            ValueError: If both aliases have the same name.
        """
        if self.champion_alias == self.challenger_alias:
            raise ValueError(
                "mlflow.champion_alias and mlflow.challenger_alias must differ "
                f"(both are {self.champion_alias!r})"
            )
        return self

    @field_validator("run_tags")
    @classmethod
    def _run_tags_not_reserved(cls, v: dict[str, str]) -> dict[str, str]:
        """Reject a ``run_tags`` key the pipeline owns.

        ``run_tags`` and the pipeline-written tags are **disjoint namespaces**:
        the convention keys (``exp_id``, ``series``) live only in ``run_tags``
        — no code writes them — while the six reserved keys are written only by
        code, so a human entry under the same name can only be a forgery
        attempt or a typo. Rejecting at load time (this module's stated
        philosophy: *"typos fail at load time instead of mid-run"*) turns a
        failure *after a model was trained* into a pre-flight one.

        Args:
            v: The ``run_tags`` mapping from the config.

        Returns:
            The unchanged mapping.

        Raises:
            ValueError: If any key is reserved; the message names it.
        """
        overlap = sorted(set(v) & RESERVED_RUN_TAGS)
        if overlap:
            raise ValueError(
                f"mlflow.run_tags key(s) {overlap} are reserved for the "
                "pipeline and cannot be set in params.yaml. Reserved keys: "
                f"{sorted(RESERVED_RUN_TAGS)}. Use the convention keys "
                "(e.g. exp_id, series) instead."
            )
        return v


class ServingValidationConfig(_Strict):
    """Serving request limits and generic feature bounds."""

    max_rows: PositiveInt = 1000
    ranges: dict[str, tuple[float, float]] = {}

    @field_validator("ranges")
    @classmethod
    def _valid_ranges(
        cls, value: dict[str, tuple[float, float]]
    ) -> dict[str, tuple[float, float]]:
        """Require a non-empty name and ``(low, high)`` bounds with low <= high."""
        for name, bounds in value.items():
            if not name or len(bounds) != 2 or bounds[0] > bounds[1]:
                raise ValueError(
                    f"invalid serving validation range for {name!r}: {bounds!r}"
                )
        return value


#: Most days after today the Open-Meteo forecast API returns (it serves 16
#: days counting today).
MAX_WEATHER_FORECAST_DAYS = 15

#: Longest usable ``past_days`` of the Open-Meteo forecast API. The API
#: accepts 92, but values older than about 70 days come back null.
MAX_WEATHER_PAST_DAYS = 70


class ServingForecastConfig(_Strict):
    """``serving.forecast`` — inputs of the day-ahead ``/forecast`` endpoint.

    ``store_dir`` is the information store: every actual and forecast the
    server fetches, keyed by the hour it describes and the time it was
    learned (``src.store``). ``python -m src store fetch`` fills it with the
    ENTSO-E actuals of the feature lookback and the Open-Meteo forecast API's
    recent past (``weather_past_days``, ``null`` = derived from the lookback)
    plus ``weather_forecast_days`` days ahead (collected, not yet model
    inputs). ``inputs_dir`` holds the per-delivery-day input snapshots
    (``src.serving.inputs``): the information set a forecast was made from;
    ``log_dir`` the forecasts served from them (``src.serving.forecast``).
    ``max_stale_hours`` bounds how far a late observed series (an ENTSO-E
    actual or the weather) may be behind its cutoff before ``/forecast``
    refuses (it also widens the lookback). ``collect_entsoe_forecasts`` adds
    the ENTSO-E day-ahead load and wind/solar forecasts to ``store fetch``
    (collected as vintages, not yet model inputs). ``max_fill_hours`` and
    ``fill_method`` fill short gaps between known live values (a late or
    missing publication); training data is not imputed
    (``data.max_gap_periods``).
    """

    store_dir: str = "data/store/"
    inputs_dir: str = "data/serving/inputs/"
    log_dir: str = "data/serving/forecasts/"
    weather_past_days: Annotated[int, Field(ge=1, le=MAX_WEATHER_PAST_DAYS)] | None = (
        None
    )
    weather_forecast_days: Annotated[int, Field(ge=0, le=MAX_WEATHER_FORECAST_DAYS)] = 2
    max_stale_hours: NonNegativeInt = 6
    collect_entsoe_forecasts: bool = True
    max_fill_hours: NonNegativeInt = 2
    fill_method: FillMethod = "ffill"


class ServingConfig(_Strict):
    """``serving`` — HTTP API settings and request-validation policy.

    ``torch_threads`` is the CPU thread count of a served sequence model
    (process-wide in torch). The served alias is ``mlflow.champion_alias``.
    """

    port: PositiveInt = 8000
    default_model_type: str = "xgboost"
    torch_threads: Annotated[int, Field(ge=1, le=64)] = 2
    validation: ServingValidationConfig = ServingValidationConfig()
    forecast: ServingForecastConfig = ServingForecastConfig()


class MonitoringConfig(_Strict):
    """``monitoring`` — input-drift reports (``python -m src monitor``).

    The reference is the monitored run's training rows; the current window is
    the newest ``current_window_days`` delivery days of the superset. When a
    feature family's median share of current values outside the training
    [p1, p99] range reaches ``oor_share_fail`` (about 2 % without drift),
    ``monitor`` exits with code 2. Evidently's drifted-column share is logged
    but does not fail the check: over a multi-year reference it flags most
    columns in any four-week window. With ``run_after_train`` the train stage
    also monitors the run it just trained (logging only, never failing).
    """

    run_after_train: bool = False
    current_window_days: PositiveInt = 28
    oor_share_fail: Annotated[float, Field(gt=0, le=1)] = 0.15
    report_dir: str = "reports/monitoring/"


class LoggingConfig(_Strict):
    """``logging`` — level and optional log-file override."""

    level: LogLevel = "INFO"
    file: str | None = None

    @field_validator("level", mode="before")
    @classmethod
    def _level_case_insensitive(cls, v: object) -> object:
        """Accept ``debug``/``Debug``/... — normalize to the upper-case form."""
        if isinstance(v, str):
            return v.upper()
        return v


class PipelineConfig(_Strict):
    """Root of the validated configuration (mirrors ``params.yaml``)."""

    data: DataConfig
    temporal: TemporalConfig = TemporalConfig()
    features: FeaturesConfig = FeaturesConfig()
    model: ModelConfig
    evaluation: EvaluationConfig = EvaluationConfig()
    mlflow: MlflowConfig = MlflowConfig()
    serving: ServingConfig = ServingConfig()
    monitoring: MonitoringConfig = MonitoringConfig()
    logging: LoggingConfig = LoggingConfig()

    @model_validator(mode="before")
    @classmethod
    def _drop_serving_model_alias(cls, data: Any) -> Any:
        """Accept the deprecated ``serving.model_alias`` and drop it.

        Every alias reader uses ``mlflow.champion_alias``. Configs logged with
        older runs still carry ``serving.model_alias``; it is accepted only
        when it names the same alias, so a run's logged config keeps
        validating and no reader can be pointed at a different alias.

        TODO: Stage 5 - reject the key once no registered model's logged
        config carries it.

        Raises:
            ValueError: If ``serving.model_alias`` differs from
                ``mlflow.champion_alias``.
        """
        if not isinstance(data, dict):
            return data
        serving = data.get("serving")
        if not isinstance(serving, dict) or "model_alias" not in serving:
            return data
        mlflow_section = data.get("mlflow")
        champion = (
            mlflow_section.get("champion_alias", "champion")
            if isinstance(mlflow_section, dict)
            else "champion"
        )
        if serving["model_alias"] != champion:
            raise ValueError(
                f"serving.model_alias ({serving['model_alias']!r}) is deprecated "
                f"and must equal mlflow.champion_alias ({champion!r}): every "
                "reader uses mlflow.champion_alias — remove serving.model_alias"
            )
        serving = {key: value for key, value in serving.items() if key != "model_alias"}
        return {**data, "serving": serving}

    @model_validator(mode="after")
    def _load_weighted_needs_load(self) -> "PipelineConfig":
        """A load-weighted daily/weekly target needs the load to weight with.

        Checked on the effective aggregation, so hourly configs (where the
        setting has no effect) do not need load.
        """
        if (
            self.temporal.effective_target_aggregation == "load_weighted"
            and not self.features.external.load.enabled
        ):
            raise ValueError(
                f"temporal.target_aggregation: load_weighted (the default) at "
                f"{self.temporal.resolution} resolution requires "
                "features.external.load.enabled: true — the hourly load is the "
                "weight. Enable load, or set temporal.target_aggregation: mean "
                "for the plain time-weighted average."
            )
        return self

    @model_validator(mode="after")
    def _target_transform_supported(self) -> "PipelineConfig":
        """``model.target_transform`` needs its statistics.

        Raises:
            ValueError: Without ``features.target.scale``, or with a window
                mismatch.
        """
        transform = self.model.target_transform
        if transform is None:
            return self
        scale = self.features.target.scale
        if not scale.enabled:
            raise ValueError(
                "model.target_transform requires features.target.scale.enabled: "
                "true — its rolling median/MAD are the normalisation statistics"
            )
        if scale.window_hours != transform.window_hours:
            raise ValueError(
                f"model.target_transform.window_hours ({transform.window_hours}) "
                f"must equal features.target.scale.window_hours "
                f"({scale.window_hours})"
            )
        return self

    @model_validator(mode="after")
    def _forecast_features_lead_zero(self) -> "PipelineConfig":
        """Forecast features are served for the first delivery day only.

        A target-aligned forecast for ``D + 1`` would be read from a row whose
        forecast was made after the origin. The encoder rows of ``native``
        models hold the forecasts made for their own, earlier days, all known
        at the origin.

        Raises:
            ValueError: For a non-hourly resolution or a multi-step horizon
                beyond 24 hours.
        """
        if not self.features.forecast.enabled:
            return self
        temporal = self.temporal
        if temporal.resolution != "hourly":
            raise ValueError("features.forecast.* needs temporal.resolution: hourly")
        if temporal.strategy != "single_step" and temporal.horizon > 24:
            raise ValueError(
                f"features.forecast.* needs temporal.horizon <= 24 (got "
                f"{temporal.horizon}): a forecast for a later delivery day is "
                "not known at the origin in its target-aligned form"
            )
        return self
