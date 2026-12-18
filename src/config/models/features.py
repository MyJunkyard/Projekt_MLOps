"""config/models/features.py — the ``features`` section.

One leaf model per feature family (``features.<area>.<leaf>``), the
``features.select`` subset, and the column names the external leaves
produce.
"""

from __future__ import annotations

from typing import Annotated, Any, get_args

from pydantic import (
    Field,
    NonNegativeInt,
    PositiveInt,
    field_validator,
    model_validator,
)

from src.config.models.base import StrictModel
from src.config.models.vocabulary import (
    CrossBorderZone,
    ForecastWeatherModel,
    ForecastWeatherVariable,
    GenerationSource,
    WeatherVariable,
)


class FeatureLeaf(StrictModel):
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


class SeasonalConfig(StrictModel):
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


class _ObservedSeriesSettings(StrictModel):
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


class CalendarConfig(StrictModel):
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


class WeatherConfig(StrictModel):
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


class TargetConfig(StrictModel):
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


class ExternalConfig(StrictModel):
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


class FeatureSelection(StrictModel):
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


class ForecastConfig(StrictModel):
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


class FeaturesConfig(StrictModel):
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
