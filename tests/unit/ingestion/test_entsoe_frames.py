"""Unit tests for ingestion/entsoe_frames.py — canonical ENTSO-E shapes.

Synthetic frames in every shape entsoe-py returns (single-level, two-level,
tuple columns after a concat), hourly and quarter-hourly; no network. The
recorded real answers are tested in ``test_entsoe_golden.py``.
"""

import numpy as np
import pandas as pd
import pytest

from src.ingestion.entsoe_frames import (
    CONSUMPTION,
    GENERATION,
    SOURCE_PSR_TYPES,
    complete_hour_means,
    complete_hours,
    hourly_frame,
    map_generation_sources,
    psr_frame,
)

DAY = pd.Timestamp("2025-01-15", tz="UTC")


def _quarters(start=DAY, hours=4, value=1.0) -> pd.DatetimeIndex:
    return pd.date_range(start, periods=4 * hours, freq="15min")


def _hourly(start=DAY, hours=24) -> pd.DatetimeIndex:
    return pd.date_range(start, periods=hours, freq="h")


class TestPsrFrame:
    def test_single_level_is_generation(self):
        """Positive: plain type columns become (type, generation)."""
        raw = pd.DataFrame(
            {"Solar": [1.0], "Fossil Gas": [2.0]}, index=_hourly(hours=1)
        )
        frame = psr_frame(raw)
        assert set(frame.columns) == {("Solar", GENERATION), ("Fossil Gas", GENERATION)}

    def test_two_level_flows_are_named(self):
        """Positive: Aggregated / Consumption become generation / consumption."""
        raw = pd.DataFrame(
            [[5.0, 2.0]],
            index=_hourly(hours=1),
            columns=pd.MultiIndex.from_tuples(
                [
                    ("Hydro Pumped Storage", "Actual Aggregated"),
                    ("Hydro Pumped Storage", "Actual Consumption"),
                ]
            ),
        )
        frame = psr_frame(raw)
        assert frame[("Hydro Pumped Storage", GENERATION)].iloc[0] == 5.0
        assert frame[("Hydro Pumped Storage", CONSUMPTION)].iloc[0] == 2.0

    def test_tuple_columns_after_mixed_concat(self):
        """Positive: years with and without consumption concat into one shape."""
        plain = pd.DataFrame({"Hydro Pumped Storage": [3.0]}, index=_hourly(hours=1))
        later = pd.DataFrame(
            [[5.0, 2.0]],
            index=_hourly(DAY + pd.Timedelta(days=1), hours=1),
            columns=pd.MultiIndex.from_tuples(
                [
                    ("Hydro Pumped Storage", "Actual Aggregated"),
                    ("Hydro Pumped Storage", "Actual Consumption"),
                ]
            ),
        )
        joined = pd.concat([psr_frame(plain), psr_frame(later)])
        generation = joined[("Hydro Pumped Storage", GENERATION)]
        assert generation.tolist() == [3.0, 5.0]

    def test_old_spelling_is_accepted(self):
        """Positive: entsoe-py's former 'poundage' spelling maps to 'pondage'."""
        raw = pd.DataFrame(
            {"Hydro Run-of-river and poundage": [1.0]}, index=_hourly(hours=1)
        )
        assert ("Hydro Run-of-river and pondage", GENERATION) in psr_frame(raw).columns

    def test_naive_index_is_rejected(self):
        """Negative: a frame without timezone is never guessed."""
        raw = pd.DataFrame({"Solar": [1.0]}, index=pd.DatetimeIndex(["2025-01-15"]))
        with pytest.raises(ValueError, match="tz-aware"):
            psr_frame(raw)

    @pytest.mark.parametrize(
        "columns",
        [
            ["Banana power"],
            pd.MultiIndex.from_tuples([("Solar", "Actual Something")]),
        ],
    )
    def test_unknown_type_or_flow_raises(self, columns):
        """Negative: an unknown name fails loudly instead of being mapped."""
        raw = pd.DataFrame([[1.0]], index=_hourly(hours=1), columns=columns)
        with pytest.raises(ValueError, match="unknown"):
            psr_frame(raw)

    def test_mixed_shapes_in_one_answer_are_merged(self):
        """Positive: entsoe-py's concat of plain and tuple documents is merged.

        A year chunk queried one hour into 2025 holds plain columns for 2024
        and tuple columns for the first 2025 hour.
        """
        plain = pd.DataFrame({"Solar": [1.0, 2.0]}, index=_hourly(hours=2))
        later = pd.DataFrame(
            [[3.0, 0.5]],
            index=_hourly(DAY + pd.Timedelta(hours=2), hours=1),
            columns=pd.MultiIndex.from_tuples(
                [("Solar", "Actual Aggregated"), ("Solar", "Actual Consumption")]
            ),
        )
        raw = pd.concat([plain, later])
        assert any(isinstance(c, str) for c in raw.columns)
        frame = psr_frame(raw)
        assert frame.columns.is_unique
        assert frame[("Solar", GENERATION)].tolist() == [1.0, 2.0, 3.0]
        assert frame[("Solar", CONSUMPTION)].notna().sum() == 1

    def test_conflicting_duplicate_pair_raises(self):
        """Negative: the same (type, flow) with different values is ambiguous."""
        raw = pd.DataFrame(
            [[1.0, 2.0]],
            index=_hourly(hours=1),
            columns=pd.MultiIndex.from_tuples(
                [("Solar", "Actual Aggregated"), ("Solar", "Actual Aggregated")]
            ),
        )
        with pytest.raises(ValueError, match="conflicting"):
            psr_frame(raw)


class TestCompleteHourMeans:
    def test_quarter_hours_averaged(self):
        """Positive: four quarter-hours make an hour."""
        series = pd.Series([1.0, 2.0, 3.0, 4.0], index=_quarters(hours=1))
        assert complete_hour_means(series).tolist() == [2.5]

    def test_hourly_values_pass(self):
        """Positive: hourly data is complete hour by hour."""
        series = pd.Series([1.0, 2.0, 3.0], index=_hourly(hours=3))
        assert complete_hour_means(series).tolist() == [1.0, 2.0, 3.0]

    def test_hourly_with_a_missing_hour(self):
        """Positive: a gap in hourly data does not void its neighbours."""
        index = _hourly(hours=4).delete(1)
        series = pd.Series([1.0, 3.0, 4.0], index=index)
        assert complete_hour_means(series).tolist() == [1.0, 3.0, 4.0]

    def test_partial_hour_dropped(self):
        """Negative: two of four quarter-hours are no hour."""
        series = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], index=_quarters(hours=2)[:6])
        out = complete_hour_means(series)
        assert out.index.tolist() == [DAY]

    def test_lone_first_quarter_is_not_an_hourly_value(self):
        """Negative: ':00' alone after quarter-hours is a partly published hour."""
        series = pd.Series(np.arange(5.0), index=_quarters(hours=2)[:5])
        assert complete_hour_means(series).index.tolist() == [DAY]

    def test_missing_quarter_voids_the_hour(self):
        """Negative: a NaN quarter makes the hour incomplete."""
        values = np.arange(8.0)
        values[6] = np.nan
        series = pd.Series(values, index=_quarters(hours=2))
        assert complete_hour_means(series).index.tolist() == [DAY]

    def test_switch_inside_a_utc_day_keeps_both_parts(self):
        """Positive: hourly until 22:00 UTC, quarter-hourly after (2025-09-30)."""
        hourly = pd.date_range(
            "2025-09-30 00:00", "2025-09-30 21:00", freq="h", tz="UTC"
        )
        quarters = pd.date_range("2025-09-30 22:00", periods=8, freq="15min", tz="UTC")
        index = hourly.append(quarters)
        series = pd.Series(np.ones(len(index)), index=index)
        assert len(complete_hour_means(series)) == 24

    def test_duplicates_keep_the_last(self):
        """Negative: a repeated timestamp counts once (the later value)."""
        index = _hourly(hours=2)
        series = pd.Series([1.0, 9.0, 2.0], index=index.insert(1, index[0]))
        assert complete_hour_means(series).tolist() == [9.0, 2.0]

    def test_empty_series(self):
        """Negative: nothing in, nothing out."""
        empty = pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))
        assert complete_hour_means(empty).empty


class TestCompleteHoursFrame:
    def test_two_level_columns_kept(self):
        """Positive: canonical generation frames stay two-level."""
        raw = pd.DataFrame({"Solar": np.ones(8)}, index=_quarters(hours=2))
        hourly = complete_hours(psr_frame(raw))
        assert list(hourly.columns) == [("Solar", GENERATION)]
        assert len(hourly) == 2

    def test_hourly_frame_shape(self):
        """Positive: the ingest shape (``timestamp`` column) round-trips."""
        frame = pd.DataFrame({"timestamp": _quarters(hours=1), "x": [1.0, 2, 3, 4]})
        out = hourly_frame(frame)
        assert list(out.columns) == ["timestamp", "x"]
        assert out["x"].tolist() == [2.5]


def _generation(columns: dict, index: pd.DatetimeIndex, consumption=None):
    """An hourly canonical frame from ``{type: values}`` (+ consumption)."""
    raw = pd.DataFrame(columns, index=index)
    frame = psr_frame(raw)
    for name, values in (consumption or {}).items():
        frame[(name, CONSUMPTION)] = values
    return complete_hours(frame.sort_index(axis=1))


class TestMapGenerationSources:
    def test_coal_includes_coal_derived_gas_and_gas_does_not(self):
        """Positive: coal-derived gas counts once, as coal."""
        hourly = _generation(
            {
                "Fossil Hard coal": [100.0],
                "Fossil Brown coal/Lignite": [50.0],
                "Fossil Coal-derived gas": [7.0],
                "Fossil Gas": [30.0],
            },
            _hourly(hours=1),
        )
        mapped = map_generation_sources(hourly, ["coal", "gas"])
        assert mapped["coal_mw"].iloc[0] == 157.0
        assert mapped["gas_mw"].iloc[0] == 30.0

    def test_hydro_is_generation_only(self):
        """Positive: pumping consumption is neither added nor subtracted."""
        hourly = _generation(
            {
                "Hydro Pumped Storage": [500.0],
                "Hydro Run-of-river and pondage": [80.0],
                "Hydro Water Reservoir": [70.0],
            },
            _hourly(hours=1),
            consumption={"Hydro Pumped Storage": [400.0]},
        )
        mapped = map_generation_sources(hourly, ["hydro"])
        assert mapped["hydro_mw"].iloc[0] == 650.0

    def test_no_type_counted_twice(self):
        """Negative: every production type belongs to at most one source."""
        names = [name for types in SOURCE_PSR_TYPES.values() for name in types]
        assert len(names) == len(set(names))

    def test_wind_sums_onshore_and_offshore(self):
        """Positive: both wind types make wind_mw."""
        hourly = _generation(
            {"Wind Onshore": [10.0, 20.0], "Wind Offshore": [1.0, 2.0]},
            _hourly(hours=2),
        )
        assert map_generation_sources(hourly, ["wind"])["wind_mw"].tolist() == [11, 22]

    def test_type_missing_in_an_hour_voids_the_source(self):
        """Negative: an existing type without the hour leaves the source unknown."""
        hourly = _generation(
            {"Wind Onshore": [10.0, 20.0, 30.0], "Wind Offshore": [1.0, np.nan, 3.0]},
            _hourly(hours=3),
        )
        wind = map_generation_sources(hourly, ["wind"])["wind_mw"]
        assert wind.iloc[0] == 11.0
        assert np.isnan(wind.iloc[1])
        assert wind.iloc[2] == 33.0

    def test_type_not_built_yet_adds_zero(self):
        """Positive: before a type's first value it does not exist (0)."""
        hours = 72
        offshore = np.full(hours, np.nan)
        offshore[48:] = 5.0
        hourly = _generation(
            {"Wind Onshore": np.ones(hours), "Wind Offshore": offshore},
            _hourly(hours=hours),
        )
        wind = map_generation_sources(hourly, ["wind"])["wind_mw"]
        assert wind.iloc[0] == 1.0
        assert wind.iloc[-1] == 6.0

    def test_lagging_type_at_the_end_voids_recent_hours(self):
        """Negative: a type behind the others is not yet published, not 0."""
        coal = np.ones(24)
        lignite = np.ones(24)
        lignite[-3:] = np.nan
        hourly = _generation(
            {
                "Fossil Hard coal": coal,
                "Fossil Brown coal/Lignite": lignite,
                "Fossil Coal-derived gas": np.zeros(24),
            },
            _hourly(hours=24),
        )
        mapped = map_generation_sources(hourly, ["coal"])["coal_mw"]
        assert mapped.iloc[:21].tolist() == [2.0] * 21
        assert mapped.iloc[-3:].isna().all()

    def test_discontinued_type_adds_zero(self):
        """Positive: a type silent for over a week before the end has ended."""
        hours = 24 * 10
        reservoir = np.full(hours, np.nan)
        reservoir[:24] = 3.0
        hourly = _generation(
            {
                "Hydro Pumped Storage": np.ones(hours),
                "Hydro Run-of-river and pondage": np.zeros(hours),
                "Hydro Water Reservoir": reservoir,
            },
            _hourly(hours=hours),
        )
        hydro = map_generation_sources(hourly, ["hydro"])["hydro_mw"]
        assert hydro.iloc[0] == 4.0
        assert hydro.iloc[-1] == 1.0

    def test_existing_type_unpublished_at_the_start_is_missing(self):
        """Negative: Solar before its first value (PL: 2020-04-10) is unknown."""
        hours = 72
        solar = np.full(hours, np.nan)
        solar[48:] = 5.0
        hourly = _generation(
            {"Solar": solar, "Wind Onshore": np.ones(hours)}, _hourly(hours=hours)
        )
        mapped = map_generation_sources(hourly, ["solar"])["solar_mw"]
        assert mapped.iloc[:48].isna().all()
        assert mapped.iloc[48:].tolist() == [5.0] * 24

    def test_existing_type_absent_from_the_frame_is_missing(self):
        """Negative: a source missing one of its existing types is unknown."""
        hourly = _generation({"Fossil Hard coal": [100.0]}, _hourly(hours=1))
        assert map_generation_sources(hourly, ["coal"])["coal_mw"].isna().all()

    def test_absent_source_is_zero_with_a_warning(self, caplog):
        """Positive: PL has no nuclear — the column is 0, never all-NaN."""
        hourly = _generation({"Solar": [1.0]}, _hourly(hours=1))
        with caplog.at_level("WARNING"):
            mapped = map_generation_sources(hourly, ["nuclear", "solar"])
        assert mapped["nuclear_mw"].tolist() == [0.0]
        assert "nuclear" in caplog.text

    def test_unknown_source_raises(self):
        """Negative: a source without a type table entry is a config error."""
        hourly = _generation({"Solar": [1.0]}, _hourly(hours=1))
        with pytest.raises(ValueError, match="Unknown generation source"):
            map_generation_sources(hourly, ["banana"])

    def test_quarter_hours_then_sum(self):
        """Positive: each type is averaged over complete hours, then summed."""
        raw = pd.DataFrame(
            {"Wind Onshore": [1.0, 2.0, 3.0, 4.0], "Wind Offshore": [1.0] * 4},
            index=_quarters(hours=1),
        )
        hourly = complete_hours(psr_frame(raw))
        assert map_generation_sources(hourly, ["wind"])["wind_mw"].tolist() == [3.5]
