"""Unit tests for the features package — feature engineering and splitting."""

import numpy as np
import pandas as pd
import pytest

from src.common.schema import FeatureSchema
from src.common.superset import read_manifest, superset_paths
from src.config.models import FeaturesConfig
from src.features.calendar import (
    _get_holiday_dates,
    add_calendar_features,
    add_holiday_features,
    add_holiday_proximity_features,
    add_long_weekend_feature,
)
from src.features.derivatives import (
    add_derivative_features,
    add_derivative_features_for_columns,
)
from src.features.lags import TARGET_ORIGIN_OFFSET
from src.features.main import (
    _run_weather_derivative,
    build_features,
    load_raw_data,
    materialize_superset,
    save_reference_data,
    train_val_test_split,
)
from src.ingestion.weather import select_weather_columns


class TestLoadRawData:
    def test_loads_csv_with_timestamp(self, raw_csv_path, sample_df):
        df = load_raw_data(raw_csv_path)
        assert list(df.columns) == ["timestamp", "price_eur_mwh"]
        assert pd.api.types.is_datetime64_any_dtype(df["timestamp"])
        assert len(df) == len(sample_df)

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_raw_data(str(tmp_path / "nope.csv"))


class TestAddCalendarFeatures:
    def test_adds_expected_columns(self, sample_df):
        holidays = _get_holiday_dates(sample_df)
        df = add_calendar_features(sample_df.copy(), holidays)
        expected = {
            "hour",
            "day_of_week",
            "month",
            "week_of_year",
            "is_holiday",
            "is_workday",
        }
        assert expected.issubset(set(df.columns))

    def test_hour_range(self, sample_df):
        holidays = _get_holiday_dates(sample_df)
        df = add_calendar_features(sample_df.copy(), holidays)
        assert df["hour"].between(0, 23).all()

    def test_day_of_week_range(self, sample_df):
        holidays = _get_holiday_dates(sample_df)
        df = add_calendar_features(sample_df.copy(), holidays)
        assert df["day_of_week"].between(0, 6).all()

    def test_month_range(self, sample_df):
        holidays = _get_holiday_dates(sample_df)
        df = add_calendar_features(sample_df.copy(), holidays)
        assert df["month"].between(1, 12).all()

    def test_is_workday_weekday(self):
        # 2024-01-02 is a Tuesday, not a holiday
        df = pd.DataFrame(
            {"timestamp": pd.date_range("2024-01-02", periods=1, freq="h", tz="UTC")}
        )
        holidays = _get_holiday_dates(df)
        assert bool(add_calendar_features(df, holidays)["is_workday"].iloc[0])

    def test_is_workday_weekend(self):
        df = pd.DataFrame(
            {"timestamp": pd.date_range("2024-01-06", periods=1, freq="h", tz="UTC")}
        )
        holidays = _get_holiday_dates(df)
        assert not bool(add_calendar_features(df, holidays)["is_workday"].iloc[0])

    def test_missing_timestamp_raises(self):
        df = pd.DataFrame({"price_eur_mwh": [1.0, 2.0]})
        holidays = pd.DatetimeIndex([], tz="UTC")
        with pytest.raises(KeyError):
            add_calendar_features(df, holidays)


class TestGetHolidayDates:
    def test_sorted_and_deduplicated(self, sample_df):
        """Positive: calendar is sorted and contains no duplicate dates."""
        holidays = _get_holiday_dates(sample_df)
        assert holidays.is_monotonic_increasing
        assert len(holidays) == len(holidays.unique())

    def test_padded_one_year_each_side(self):
        """Positive: calendar covers years adjacent to the data's range."""
        df = pd.DataFrame(
            {"timestamp": pd.date_range("2024-06-01", periods=2, freq="h", tz="UTC")}
        )
        holidays = _get_holiday_dates(df)
        assert set(holidays.year.unique()) == {2023, 2024, 2025}

    def test_contains_known_2024_holidays(self, holiday_dates):
        """Positive: all known 2024 Polish holidays are in the calendar."""
        df = pd.DataFrame(
            {"timestamp": pd.date_range("2024-06-01", periods=1, freq="h", tz="UTC")}
        )
        holidays = _get_holiday_dates(df)
        for date_str in holiday_dates:
            assert pd.Timestamp(date_str, tz="UTC") in holidays

    def test_unsupported_country_raises(self, sample_df):
        """Negative: unknown country raises a clear ValueError."""
        with pytest.raises(ValueError, match="Unsupported"):
            _get_holiday_dates(sample_df, country="Atlantis")


class TestAddHolidayFeatures:
    def test_easter_monday_is_holiday(self):
        """Positive: 2024-04-01 is Easter Monday in Poland."""
        df = pd.DataFrame(
            {"timestamp": pd.date_range("2024-04-01", periods=1, freq="h", tz="UTC")}
        )
        result = add_holiday_features(df, _get_holiday_dates(df))
        assert bool(result["is_holiday"].iloc[0])

    def test_christmas_day_is_holiday(self):
        """Positive: 2024-12-25 is Christmas Day in Poland."""
        df = pd.DataFrame(
            {"timestamp": pd.date_range("2024-12-25", periods=1, freq="h", tz="UTC")}
        )
        result = add_holiday_features(df, _get_holiday_dates(df))
        assert bool(result["is_holiday"].iloc[0])

    def test_regular_day_not_holiday(self):
        """Positive: 2024-07-15 is not a Polish holiday."""
        df = pd.DataFrame(
            {"timestamp": pd.date_range("2024-07-15", periods=1, freq="h", tz="UTC")}
        )
        result = add_holiday_features(df, _get_holiday_dates(df))
        assert not bool(result["is_holiday"].iloc[0])

    @pytest.mark.parametrize(
        "date_str",
        [
            "2024-01-01",  # New Year
            "2024-04-01",  # Easter Monday
            "2024-05-01",  # Labour Day
            "2024-05-03",  # Constitution Day
            "2024-05-30",  # Corpus Christi
            "2024-08-15",  # Assumption
            "2024-11-01",  # All Saints
            "2024-11-11",  # Independence Day
            "2024-12-25",  # Christmas Day
            "2024-12-26",  # Second Day of Christmas
        ],
    )
    def test_all_polish_holidays_covered(self, date_str):
        """Positive: all major Polish public holidays are marked."""
        df = pd.DataFrame(
            {"timestamp": pd.date_range(date_str, periods=1, freq="h", tz="UTC")}
        )
        result = add_holiday_features(df, _get_holiday_dates(df))
        assert bool(result["is_holiday"].iloc[0])


class TestAddHolidayProximityFeatures:
    def test_days_to_next_holiday(self):
        """Positive: day before a holiday has days_to_next_holiday=1."""
        # 2024-04-30 is the day before Labour Day (2024-05-01)
        df = pd.DataFrame(
            {"timestamp": pd.date_range("2024-04-30", periods=1, freq="h", tz="UTC")}
        )
        result = add_holiday_proximity_features(df, _get_holiday_dates(df))
        assert result["days_to_next_holiday"].iloc[0] == 1

    def test_days_since_last_holiday(self):
        """Positive: day after a holiday has days_since_last_holiday=1."""
        # 2024-01-02 is the day after New Year (2024-01-01)
        df = pd.DataFrame(
            {"timestamp": pd.date_range("2024-01-02", periods=1, freq="h", tz="UTC")}
        )
        result = add_holiday_proximity_features(df, _get_holiday_dates(df))
        assert result["days_since_last_holiday"].iloc[0] == 1

    def test_on_holiday_days_to_next_is_zero(self):
        """Positive: on a holiday, days_to_next_holiday=0."""
        df = pd.DataFrame(
            {"timestamp": pd.date_range("2024-05-01", periods=1, freq="h", tz="UTC")}
        )
        result = add_holiday_proximity_features(df, _get_holiday_dates(df))
        assert result["days_to_next_holiday"].iloc[0] == 0

    def test_on_holiday_days_since_last_is_zero(self):
        """Positive: on a holiday, days_since_last_holiday=0."""
        df = pd.DataFrame(
            {"timestamp": pd.date_range("2024-05-01", periods=1, freq="h", tz="UTC")}
        )
        result = add_holiday_proximity_features(df, _get_holiday_dates(df))
        assert result["days_since_last_holiday"].iloc[0] == 0

    def test_late_evening_before_holiday(self):
        """Regression: 23:00 before a holiday gives 1, not 0.

        Counting with Timedelta.days would truncate 23 hours down to 0 —
        indistinguishable from being on the holiday.
        """
        df = pd.DataFrame(
            {"timestamp": [pd.Timestamp("2024-04-30 23:00", tz="UTC")]}
        )
        result = add_holiday_proximity_features(df, _get_holiday_dates(df))
        assert result["days_to_next_holiday"].iloc[0] == 1

    @pytest.mark.parametrize("hour", range(24))
    def test_all_hours_of_pre_holiday_day(self, hour):
        """Every hour of the day before a holiday has days_to_next_holiday=1."""
        df = pd.DataFrame(
            {"timestamp": [pd.Timestamp(f"2024-04-30 {hour:02d}:00", tz="UTC")]}
        )
        result = add_holiday_proximity_features(df, _get_holiday_dates(df))
        assert result["days_to_next_holiday"].iloc[0] == 1

    @pytest.mark.parametrize("hour", range(24))
    def test_all_hours_of_post_holiday_day(self, hour):
        """Every hour of the day after a holiday has days_since_last_holiday=1."""
        df = pd.DataFrame(
            {"timestamp": [pd.Timestamp(f"2024-05-02 {hour:02d}:00", tz="UTC")]}
        )
        result = add_holiday_proximity_features(df, _get_holiday_dates(df))
        assert result["days_since_last_holiday"].iloc[0] == 1

    def test_year_end_uses_next_year_calendar(self):
        """Positive: Dec 31 sees next year's New Year via the padded calendar."""
        df = pd.DataFrame(
            {"timestamp": pd.date_range("2024-12-31", periods=1, freq="h", tz="UTC")}
        )
        result = add_holiday_proximity_features(df, _get_holiday_dates(df))
        assert result["days_to_next_holiday"].iloc[0] == 1

    def test_unsorted_timestamps_supported(self):
        """Positive: row order does not affect the computed values."""
        df = pd.DataFrame(
            {
                "timestamp": [
                    pd.Timestamp("2024-04-30 12:00", tz="UTC"),
                    pd.Timestamp("2024-04-28 06:00", tz="UTC"),
                    pd.Timestamp("2024-05-02 18:00", tz="UTC"),
                ]
            }
        )
        result = add_holiday_proximity_features(df, _get_holiday_dates(df))
        # Apr 30 → next: May 1 (1 day); last: Easter Monday Apr 1 (29 days)
        # Apr 28 → next: May 1 (3 days); last: Easter Monday Apr 1 (27 days)
        # May 2  → next: May 3 (1 day); last: Labour Day May 1 (1 day)
        assert result["days_to_next_holiday"].tolist() == [1, 3, 1]
        assert result["days_since_last_holiday"].tolist() == [29, 27, 1]

    def test_no_holidays_in_range_returns_nan(self):
        """Boundary: empty calendar gives NaN, not an ambiguous 0."""
        df = pd.DataFrame(
            {"timestamp": pd.date_range("2024-07-15", periods=3, freq="h", tz="UTC")}
        )
        result = add_holiday_proximity_features(df, pd.DatetimeIndex([], tz="UTC"))
        assert result["days_to_next_holiday"].isna().all()
        assert result["days_since_last_holiday"].isna().all()

    def test_proximity_columns_are_nullable_int(self):
        """Positive: proximity columns use the nullable Int64 dtype."""
        df = pd.DataFrame(
            {"timestamp": pd.date_range("2024-04-30", periods=2, freq="h", tz="UTC")}
        )
        result = add_holiday_proximity_features(df, _get_holiday_dates(df))
        assert str(result["days_to_next_holiday"].dtype) == "Int64"
        assert str(result["days_since_last_holiday"].dtype) == "Int64"


class TestAddLongWeekendFeature:
    """``is_long_weekend``: a run of >= 3 days off, bridge days included."""

    @staticmethod
    def _flags(start: str, end: str) -> pd.Series:
        """Per-day flag (Polish holidays) for the hourly range ``start..end``."""
        df = pd.DataFrame(
            {"timestamp": pd.date_range(start, end, freq="h", tz="UTC")}
        )
        out = add_long_weekend_feature(df, _get_holiday_dates(df))
        per_day = out.groupby(out["timestamp"].dt.date)["is_long_weekend"]
        assert (per_day.nunique() == 1).all()  # every hour of a day agrees
        return per_day.first().rename(index=str)

    def test_plain_weekend_is_not_long(self):
        """Negative: an ordinary two-day weekend is not a long weekend."""
        flags = self._flags("2023-05-05", "2023-05-08 23:00")  # Fri..Mon
        assert not flags.any()

    def test_friday_holiday(self):
        """Positive: Fri 11 Nov 2022 + weekend = three days off."""
        flags = self._flags("2022-11-10", "2022-11-14 23:00")
        assert flags.to_dict() == {
            "2022-11-10": False,
            "2022-11-11": True,
            "2022-11-12": True,
            "2022-11-13": True,
            "2022-11-14": False,
        }

    def test_monday_holiday(self):
        """Positive: weekend + Easter Monday 10 Apr 2023."""
        flags = self._flags("2023-04-07", "2023-04-11 23:00")
        assert flags.to_dict() == {
            "2023-04-07": False,
            "2023-04-08": True,
            "2023-04-09": True,
            "2023-04-10": True,
            "2023-04-11": False,
        }

    def test_thursday_holiday_bridges_friday(self):
        """Positive: Corpus Christi Thu 8 Jun 2023 + bridge Fri = Thu..Sun."""
        flags = self._flags("2023-06-07", "2023-06-12 23:00")
        assert flags.to_dict() == {
            "2023-06-07": False,
            "2023-06-08": True,
            "2023-06-09": True,  # bridge day: a workday, but off in practice
            "2023-06-10": True,
            "2023-06-11": True,
            "2023-06-12": False,
        }

    def test_bridge_between_two_holidays(self):
        """Positive: Tue 2 May 2023 between the 1 May and 3 May holidays."""
        flags = self._flags("2023-04-28", "2023-05-04 23:00")
        assert flags["2023-05-02"]
        assert flags[["2023-04-29", "2023-05-01", "2023-05-03"]].all()
        assert not flags[["2023-04-28", "2023-05-04"]].any()

    def test_midweek_holiday_is_not_long(self):
        """Negative: Wed 1 Nov 2023 has workdays on both sides."""
        flags = self._flags("2023-10-30", "2023-11-03 23:00")
        assert not flags.any()

    def test_run_at_data_edge_measured_completely(self):
        """Positive: a run reaching past the first row still counts (padding)."""
        flags = self._flags("2022-11-13", "2022-11-14 23:00")  # Sun, Mon
        assert flags["2022-11-13"]  # part of Fri 11 .. Sun 13

    def test_bridge_day_is_still_a_legal_workday(self):
        """Positive: is_workday keeps its legal meaning on a bridge day."""
        df = pd.DataFrame(
            {"timestamp": pd.date_range("2023-06-09", periods=24, freq="h", tz="UTC")}
        )
        holidays = _get_holiday_dates(df)
        out = add_long_weekend_feature(add_calendar_features(df, holidays), holidays)
        assert out["is_workday"].all() and out["is_long_weekend"].all()


class TestAddDerivativeFeatures:
    def test_first_derivative_correct(self):
        """Positive: first derivative = diff(1) of the known (shifted) target."""
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=5, freq="h", tz="UTC"),
                "price_eur_mwh": [1.0, 2.0, 3.0, 4.0, 5.0],
            }
        )
        result = add_derivative_features(
            df, "price_eur_mwh", order=[1], smooth_windows=[1]
        )
        # Known target (shift 1) = [NaN, 1, 2, 3, 4]; no smoothing;
        # diff(1) = [NaN, NaN, 1, 1, 1]
        col = "price_eur_mwh_diff_1_w1"
        assert result[col].iloc[:2].isna().all()
        assert result[col].iloc[2] == pytest.approx(1.0)
        assert result[col].iloc[4] == pytest.approx(1.0)

    def test_second_derivative_correct(self):
        """Positive: second derivative = diff(2) of the known (shifted) target."""
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=5, freq="h", tz="UTC"),
                "price_eur_mwh": [1.0, 2.0, 4.0, 8.0, 16.0],
            }
        )
        result = add_derivative_features(
            df, "price_eur_mwh", order=[2], smooth_windows=[1]
        )
        # Known target = [NaN, 1, 2, 4, 8]; diff(2) = [NaN, NaN, NaN, 3, 6]
        col = "price_eur_mwh_diff_2_w1"
        assert result[col].iloc[:3].isna().all()
        assert result[col].iloc[3] == pytest.approx(3.0)
        assert result[col].iloc[4] == pytest.approx(6.0)

    def test_smoothing_applied(self):
        """Positive: smoothing window is applied before differencing."""
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=5, freq="h", tz="UTC"),
                "price_eur_mwh": [1.0, 2.0, 3.0, 4.0, 5.0],
            }
        )
        result = add_derivative_features(
            df, "price_eur_mwh", order=[1], smooth_windows=[3]
        )
        # Known target = [NaN, 1, 2, 3, 4]; smoothed (w=3) = [NaN, 1, 1.5, 2, 3]
        # diff(1) = [NaN, NaN, 0.5, 0.5, 1]
        col = "price_eur_mwh_diff_1_w3"
        assert result[col].iloc[2] == pytest.approx(0.5)
        assert result[col].iloc[4] == pytest.approx(1.0)

    def test_row_never_sees_its_own_target(self):
        """Negative: changing y_t leaves every derivative at row t unchanged."""
        values = [1.0, 2.0, 4.0, 3.0, 5.0, 8.0]
        frames = []
        for last in (8.0, 1000.0):
            df = pd.DataFrame({"price_eur_mwh": [*values[:-1], last]})
            frames.append(
                add_derivative_features(
                    df, "price_eur_mwh", order=[1, 2], smooth_windows=[1, 3]
                )
            )
        derived = [c for c in frames[0].columns if c != "price_eur_mwh"]
        pd.testing.assert_frame_equal(frames[0][derived], frames[1][derived])

    def test_equals_linear_combination_of_lags(self):
        """Positive: diff_1_w3 of row t = (y_{t-1} - y_{t-4}) / 3."""
        y = pd.Series(np.random.default_rng(1).normal(50.0, 10.0, 20))
        out = add_derivative_features(
            pd.DataFrame({"price_eur_mwh": y}), "price_eur_mwh",
            order=[1], smooth_windows=[3],
        )
        expected = (y.shift(1) - y.shift(4)) / 3
        pd.testing.assert_series_equal(
            out["price_eur_mwh_diff_1_w3"].iloc[4:],
            expected.iloc[4:],
            check_names=False,
        )

    def test_one_column_per_order_window_pair(self):
        """Positive: each (order, window) pair yields exactly one column."""
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=8, freq="h", tz="UTC"),
                "price_eur_mwh": np.linspace(1.0, 8.0, num=8),
            }
        )
        result = add_derivative_features(
            df, "price_eur_mwh", order=[1, 2], smooth_windows=[3, 6]
        )
        new_cols = [
            c
            for c in result.columns
            if c not in ("timestamp", "price_eur_mwh")
        ]
        assert sorted(new_cols) == [
            "price_eur_mwh_diff_1_w3",
            "price_eur_mwh_diff_1_w6",
            "price_eur_mwh_diff_2_w3",
            "price_eur_mwh_diff_2_w6",
        ]

    def test_unsuffixed_columns_are_not_produced(self):
        """Negative: unsuffixed derivative names must never appear."""
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=5, freq="h", tz="UTC"),
                "price_eur_mwh": [1.0, 2.0, 3.0, 4.0, 5.0],
            }
        )
        result = add_derivative_features(
            df, "price_eur_mwh", order=[1], smooth_windows=[1]
        )
        assert "price_eur_mwh_diff_1" not in result.columns



def _weather_features(**derivative) -> FeaturesConfig:
    """Weather area with level on and the given derivative leaf settings."""
    return FeaturesConfig.model_validate(
        {
            "weather": {
                "variables": ["temperature_2m", "wind_speed_100m"],
                "locations": ["warsaw", "gdansk"],
                "level": {"enabled": True},
                "derivative": {"enabled": True, **derivative},
            }
        }
    )


def _weather_inputs(n: int = 12) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """A raw price frame and per-location weather frames over the same hours."""
    timestamps = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    raw = pd.DataFrame(
        {"timestamp": timestamps, "price_eur_mwh": np.linspace(40.0, 60.0, n)}
    )
    weather = {
        location: pd.DataFrame(
            {
                "timestamp": timestamps,
                "temperature_2m": np.arange(n, dtype=float) * scale,
                "wind_speed_100m": np.arange(n, dtype=float) ** 2,
            }
        )
        for location, scale in (("warsaw", 1.0), ("gdansk", 2.0))
    }
    return raw, weather


class TestAddDerivativeFeaturesForColumns:
    def test_known_sequence_per_column(self):
        """Positive: each column gets its own smoothed difference."""
        df = pd.DataFrame(
            {"a": [1.0, 2.0, 3.0, 4.0, 5.0], "b": [1.0, 2.0, 4.0, 8.0, 16.0]}
        )
        out = add_derivative_features_for_columns(
            df, ["a", "b"], order=[1, 2], smooth_windows=[1]
        )
        assert out["a_diff_1_w1"].tolist()[1:] == [1.0, 1.0, 1.0, 1.0]
        assert out["b_diff_2_w1"].tolist()[2:] == [3.0, 6.0, 12.0]

    def test_target_wrapper_output_unchanged(self):
        """Regression: the target wrapper = shift-smooth-diff of the target."""
        rng = np.random.default_rng(0)
        df = pd.DataFrame({"price_eur_mwh": rng.normal(50.0, 10.0, 48)})
        out = add_derivative_features(
            df.copy(), "price_eur_mwh", order=[1, 2], smooth_windows=[3, 6]
        )
        for window in (3, 6):
            known = df["price_eur_mwh"].shift(TARGET_ORIGIN_OFFSET)
            smoothed = known.rolling(window, min_periods=1).mean()
            for n in (1, 2):
                pd.testing.assert_series_equal(
                    out[f"price_eur_mwh_diff_{n}_w{window}"],
                    smoothed.diff(n),
                    check_names=False,
                )
        assert list(out.columns)[1:] == [
            "price_eur_mwh_diff_1_w3",
            "price_eur_mwh_diff_2_w3",
            "price_eur_mwh_diff_1_w6",
            "price_eur_mwh_diff_2_w6",
        ]

    def test_shift_moves_the_source_back(self):
        """Positive: ``shift`` differentiates the column shifted back."""
        df = pd.DataFrame({"a": [1.0, 2.0, 4.0, 8.0, 16.0]})
        out = add_derivative_features_for_columns(
            df, ["a"], order=[1], smooth_windows=[1], shift=2
        )
        assert out["a_diff_1_w1"].iloc[:3].isna().all()
        assert out["a_diff_1_w1"].iloc[3:].tolist() == [1.0, 2.0]

    def test_missing_column_raises(self):
        """Negative: a missing source column fails instead of skipping."""
        with pytest.raises(ValueError, match="nope"):
            add_derivative_features_for_columns(
                pd.DataFrame({"a": [1.0]}), ["nope"], order=[1], smooth_windows=[1]
            )


class TestWeatherDerivatives:
    def test_every_location_and_variable_gets_columns(self):
        """Positive: variables × locations × orders × windows, own family."""
        raw, weather = _weather_inputs()
        features = _weather_features(
            variables=["wind_speed_100m", "temperature_2m"],
            order=[1, 2],
            smooth_windows=[3],
        )
        out, schema = build_features(
            raw, features, "price_eur_mwh", weather=weather, drop_na=False
        )
        expected = {
            f"{loc}__{var}_diff_{n}_w3"
            for loc in ("warsaw", "gdansk")
            for var in ("wind_speed_100m", "temperature_2m")
            for n in (1, 2)
        }
        assert set(schema.select(family="weather.derivative")) == expected
        assert expected <= set(out.columns)
        assert all(
            schema.columns[c].availability == "forecastable" for c in expected
        )

    def test_values_follow_the_level_column(self):
        """Positive: derivative of a linear level series is its slope."""
        raw, weather = _weather_inputs()
        features = _weather_features(
            variables=["temperature_2m"], order=[1], smooth_windows=[1]
        )
        out, _ = build_features(
            raw, features, "price_eur_mwh", weather=weather, drop_na=False
        )
        assert out["warsaw__temperature_2m_diff_1_w1"].iloc[1:].eq(1.0).all()
        assert out["gdansk__temperature_2m_diff_1_w1"].iloc[1:].eq(2.0).all()

    def test_level_family_excludes_derivatives(self):
        """No-leakage: a weather.level selection never picks up derivatives."""
        raw, weather = _weather_inputs()
        features = _weather_features(variables=["wind_speed_100m"])
        out, schema = build_features(
            raw, features, "price_eur_mwh", weather=weather, drop_na=False
        )
        level = schema.select(family="weather.level")
        assert level and not any("_diff_" in c for c in level)
        assert select_weather_columns(out, variable="wind_speed_100m") == [
            "warsaw__wind_speed_100m",
            "gdansk__wind_speed_100m",
        ]

    def test_disabled_leaf_adds_nothing(self):
        """Negative: derivative off → no weather.derivative columns."""
        raw, weather = _weather_inputs()
        features = _weather_features(enabled=False)
        _, schema = build_features(
            raw, features, "price_eur_mwh", weather=weather, drop_na=False
        )
        assert schema.select(family="weather.derivative") == []

    def test_missing_level_column_raises_actionable_error(self):
        """Negative: a configured variable absent from the frame fails fast."""
        features = _weather_features(variables=["wind_speed_100m"])
        df = pd.DataFrame({"warsaw__wind_speed_100m": [1.0, 2.0]})
        with pytest.raises(ValueError, match="gdansk__wind_speed_100m.*make ingest"):
            _run_weather_derivative(df, features, {})


class TestTrainValTestSplit:
    def test_splits_are_disjoint_and_cover_all(self, sample_df, sample_config):
        train, val, test = train_val_test_split(sample_df, sample_config.data)
        assert len(train) + len(val) + len(test) == len(sample_df)

    def test_split_preserves_order(self, sample_df, sample_config):
        train, val, test = train_val_test_split(sample_df, sample_config.data)
        assert train["timestamp"].is_monotonic_increasing
        assert val["timestamp"].is_monotonic_increasing
        assert test["timestamp"].is_monotonic_increasing

    def test_returns_copies(self, sample_df, sample_config):
        train, val, test = train_val_test_split(sample_df, sample_config.data)
        train.loc[0, "price_eur_mwh"] = -999.0
        assert sample_df.loc[0, "price_eur_mwh"] != -999.0


class TestSaveReferenceData:
    def test_writes_reference_parquet(self, tmp_path, sample_df):
        """Positive: reference file is created under its directory."""
        reference = tmp_path / "reference" / "reference.parquet"
        save_reference_data(sample_df, str(reference))
        assert reference.exists()

    def test_reference_contains_exactly_train_rows(self, tmp_path, sample_df):
        """Positive: the train split is written verbatim (no concatenation)."""
        reference = tmp_path / "reference.parquet"
        save_reference_data(sample_df, str(reference))
        ref = pd.read_parquet(reference)
        assert len(ref) == len(sample_df)
        assert list(ref.columns) == list(sample_df.columns)

    def test_no_features_parquet_written(self, tmp_path, sample_df):
        """Negative: no whole-pipeline features.parquet is written."""
        reference = tmp_path / "reference.parquet"
        save_reference_data(sample_df, str(reference))
        siblings = {p.name for p in tmp_path.iterdir()}
        assert "features.parquet" not in siblings
        assert siblings == {"reference.parquet"}


class TestMaterializeSuperset:
    """The superset is the artifact; NaNs are retained by design."""

    def _frame(self, config) -> tuple[pd.DataFrame, object]:
        """Build a small superset frame + schema for the given config."""
        raw = pd.DataFrame(
            {
                "timestamp": pd.date_range(
                    "2024-01-01", periods=30, freq="h", tz="UTC"
                ),
                "price_eur_mwh": np.linspace(40.0, 60.0, num=30),
            }
        )
        return build_features(
            raw,
            config.features,
            config.data.target_col,
            weather=None,
            drop_na=False,
        )

    def _materialize(self, tmp_path, config, **overrides):
        """Point the config at a temp superset dir and materialise into it.

        Writes a real (throwaway) params file so the manifest's provenance
        hash is exercised rather than short-circuited.

        Returns:
            The :class:`SupersetPaths` written to disk.
        """
        config.data.superset_dir = str(tmp_path / "superset") + "/"
        config_file = tmp_path / "params.yaml"
        config_file.write_text("target: test\n", encoding="utf-8")
        df, schema = self._frame(config)
        return materialize_superset(
            df, schema, config, config_path=str(config_file), **overrides
        )

    def test_writes_all_three_artifacts(self, tmp_path, sample_config):
        """Positive: parquet + schema sidecar + manifest.json all appear."""
        paths = self._materialize(tmp_path, sample_config)

        assert paths.parquet.exists()
        assert paths.schema.exists()
        assert paths.manifest.exists()
        assert paths.parquet.name == "features_hourly.parquet"

    def test_sidecar_matches_frame(self, tmp_path, sample_config):
        """Positive: sidecar passes the drift guard against the parquet."""
        paths = self._materialize(tmp_path, sample_config)

        loaded = FeatureSchema.from_file(paths.schema)
        loaded.assert_matches_dataframe(pd.read_parquet(paths.parquet))

    def test_warmup_nan_rows_are_retained(self, tmp_path, sample_config):
        """Positive: the superset keeps NaN rows (that is its purpose)."""
        paths = self._materialize(tmp_path, sample_config)

        written = pd.read_parquet(paths.parquet)
        assert written.isna().any().any()

    def test_manifest_records_provenance(self, tmp_path, sample_config):
        """Positive: manifest carries row/column counts and hashes."""
        df, schema = self._frame(sample_config)
        self._materialize(tmp_path, sample_config)

        manifest = read_manifest(superset_paths(sample_config))
        assert manifest is not None
        assert manifest.n_rows == len(df)
        assert manifest.n_columns == df.shape[1]
        assert manifest.resolution == sample_config.temporal.resolution
        assert len(manifest.materialisation_hash) == 64
        assert manifest.params_hash != "unknown"

    def test_empty_frame_raises(self, tmp_path, sample_config):
        """Negative: materialising an empty frame is a hard error."""
        config = sample_config
        config.data.superset_dir = str(tmp_path / "superset") + "/"
        df, schema = self._frame(config)
        empty = df.iloc[0:0].copy()
        with pytest.raises(ValueError, match="empty"):
            materialize_superset(
                empty, schema, config, config_path=str(tmp_path / "p.yaml")
            )
