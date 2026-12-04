"""features/calendar.py — Calendar and holiday features.

Every field is derived from a **wall-clock local time** column: the featurise
pipeline passes the local delivery date plus slot of each target period
(``features.main``), so ``hour`` is the local delivery hour and holidays fall
on local calendar days. A tz-aware column is read as its wall-clock time in
its own zone (the tz is dropped, not converted).
"""

import numpy as np
import pandas as pd

#: Default name of the time column the calendar functions read.
DEFAULT_TIME_COL = "timestamp"


def _wall_clock(df: pd.DataFrame, time_col: str) -> pd.Series:
    """Return ``df[time_col]`` as naive wall-clock datetimes."""
    times = pd.to_datetime(df[time_col])
    if times.dt.tz is not None:
        return times.dt.tz_localize(None)
    return times


def add_calendar_features(
    df: pd.DataFrame,
    holidays: pd.DatetimeIndex,
    time_col: str = DEFAULT_TIME_COL,
) -> pd.DataFrame:
    """Add calendar-based features from timestamp column.

    Features added:
    - hour: 0-23
    - day_of_week: 0=Monday, 6=Sunday
    - month: 1-12
    - week_of_year: 1-53
    - is_holiday: True for Polish public holidays
    - is_workday: not weekend AND not holiday

    Args:
        df: DataFrame with a wall-clock time column ``time_col``.
        holidays: Sorted naive holiday midnights from ``_get_holiday_dates``.
        time_col: Name of the time column.

    Returns:
        The same DataFrame (mutated in place and returned) with the
        calendar feature columns ``hour``, ``day_of_week``, ``month``,
        ``week_of_year``, ``is_holiday``, ``is_workday`` added.
    """
    timestamp = _wall_clock(df, time_col)
    df["hour"] = timestamp.dt.hour.to_numpy()
    df["day_of_week"] = timestamp.dt.dayofweek.to_numpy()
    df["month"] = timestamp.dt.month.to_numpy()
    df["week_of_year"] = timestamp.dt.isocalendar().week.astype(int).to_numpy()

    # Polish public holidays
    df = add_holiday_features(df, holidays, time_col)

    # Workday = weekday (Mon-Fri) and not a holiday
    df["is_workday"] = (df["day_of_week"] < 5) & (~df["is_holiday"])

    return df


def _get_holiday_dates(
    df: pd.DataFrame, country: str = "Poland", time_col: str = DEFAULT_TIME_COL
) -> pd.DatetimeIndex:
    """Build a sorted DatetimeIndex of public holiday midnights (naive, local).

    The calendar covers the data's year range padded by one year on each
    side, so proximity features are correct for timestamps at the very
    start/end of the data (e.g. Dec 31 needs the next year's New Year).

    This is the single place where the holiday calendar is built; all
    holiday feature functions receive it precomputed.

    Args:
        df: DataFrame with a time column (its year range, padded ±1 year,
            defines the calendar span).
        country: Country name for the holiday calendar (default: "Poland").
        time_col: Name of the time column.

    Returns:
        Sorted, deduplicated naive ``DatetimeIndex`` of holiday midnights.

    Raises:
        ValueError: If the country has no supported holiday calendar.
    """
    from workalendar.europe import Poland

    calendars = {"Poland": Poland}
    if country not in calendars:
        raise ValueError(f"Unsupported holiday calendar country: {country!r}")
    cal = calendars[country]()

    years = _wall_clock(df, time_col).dt.year
    holiday_dates: set = set()
    for year in range(years.min() - 1, years.max() + 2):
        for date, _ in cal.holidays(year):
            holiday_dates.add(date)

    return pd.DatetimeIndex([pd.Timestamp(d) for d in sorted(holiday_dates)])


def add_holiday_features(
    df: pd.DataFrame,
    holidays: pd.DatetimeIndex,
    time_col: str = DEFAULT_TIME_COL,
) -> pd.DataFrame:
    """Add a public holiday flag using a precomputed holiday calendar.

    Holidays include: New Year, Easter Monday, Labour Day, Constitution Day,
    Corpus Christi, Assumption, All Saints, Independence Day, Christmas Day,
    and Second Day of Christmas.

    Args:
        df: DataFrame with a wall-clock time column ``time_col``.
        holidays: Sorted naive holiday midnights from ``_get_holiday_dates``.
        time_col: Name of the time column.

    Returns:
        The same DataFrame (mutated in place and returned) with the
        boolean ``is_holiday`` column added.
    """
    days = _wall_clock(df, time_col).dt.normalize()
    df["is_holiday"] = days.isin(holidays).to_numpy()

    return df


def add_holiday_proximity_features(
    df: pd.DataFrame,
    holidays: pd.DatetimeIndex,
    time_col: str = DEFAULT_TIME_COL,
) -> pd.DataFrame:
    """Add holiday proximity features using a precomputed holiday calendar.

    Features added:
    - days_to_next_holiday: integer days until the next upcoming holiday
    - days_since_last_holiday: integer days since the most recent past holiday

    Both are computed on whole calendar days, so every hour of a day gets
    the same value (e.g. 23:00 on the day before a holiday gives 1, not 0).
    On a holiday itself both are 0. If there is no holiday
    in range at all, the value is NaN rather than an ambiguous 0.

    These capture price spikes that often appear in the days before a long
    weekend.

    Args:
        df: DataFrame with a wall-clock time column ``time_col``.
        holidays: Sorted naive holiday midnights from ``_get_holiday_dates``.
        time_col: Name of the time column.

    Returns:
        The same DataFrame (mutated in place and returned) with nullable
        integer columns ``days_to_next_holiday`` and
        ``days_since_last_holiday`` added (NaN when no holiday is in
        range).
    """
    # Whole calendar days as proleptic Gregorian ordinals — immune to the
    # Timedelta.days truncation that affects sub-day remainders.
    ts_days = np.array(
        [d.toordinal() for d in _wall_clock(df, time_col).dt.date], dtype=np.int64
    )
    holiday_days = np.array([d.toordinal() for d in holidays.date], dtype=np.int64)

    # Vectorised binary search: O(n log m) instead of a full scan per
    # timestamp. side="right" - 1 gives the last holiday
    # on or before ts; side="left" gives the first holiday on or after ts.
    # On a holiday both point at the holiday itself, yielding 0 by
    # construction.
    last_idx = np.searchsorted(holiday_days, ts_days, side="right") - 1
    next_idx = np.searchsorted(holiday_days, ts_days, side="left")

    days_since = np.full(len(df), np.nan)
    has_last = last_idx >= 0
    days_since[has_last] = ts_days[has_last] - holiday_days[last_idx[has_last]]

    days_to_next = np.full(len(df), np.nan)
    has_next = next_idx < len(holiday_days)
    days_to_next[has_next] = holiday_days[next_idx[has_next]] - ts_days[has_next]

    df["days_to_next_holiday"] = pd.Series(days_to_next, index=df.index).astype(
        "Int64"
    )
    df["days_since_last_holiday"] = pd.Series(days_since, index=df.index).astype(
        "Int64"
    )

    return df


#: Minimum run of consecutive days off that makes a long weekend.
LONG_WEEKEND_MIN_DAYS = 3


def add_long_weekend_feature(
    df: pd.DataFrame,
    holidays: pd.DatetimeIndex,
    time_col: str = DEFAULT_TIME_COL,
) -> pd.DataFrame:
    """Add ``is_long_weekend``: the day sits in a run of >= 3 days off.

    A day is *off* when it is a Saturday, a Sunday or a public holiday. A
    *bridge day* — a weekday with a day off on both sides (e.g. the Friday
    after a Thursday holiday) — also counts as off: on real Polish data such
    days behave like a Saturday (load ≈ 0.87, price ≈ 0.89 of a plain
    Tuesday–Thursday; Saturday 0.885 / 0.877), because many people take it
    as leave. ``is_workday`` keeps the legal meaning, so a bridge day is
    still a workday there.

    Computed on whole calendar days (every hour of a day gets the same
    value). The day range is padded by a week on each side so a run that
    starts before the first row, or ends after the last, is measured
    completely.

    Args:
        df: DataFrame with a wall-clock time column ``time_col``.
        holidays: Sorted naive holiday midnights from ``_get_holiday_dates``.
        time_col: Name of the time column.

    Returns:
        The same DataFrame (mutated in place and returned) with the boolean
        ``is_long_weekend`` column added.
    """
    days = _wall_clock(df, time_col).dt.normalize()
    pad = pd.Timedelta(days=7)
    calendar = pd.date_range(days.min() - pad, days.max() + pad, freq="D")
    off = pd.Series(
        (calendar.dayofweek >= 5) | calendar.isin(holidays), index=calendar
    )
    bridge = ~off & off.shift(1, fill_value=False) & off.shift(-1, fill_value=False)
    off = off | bridge
    # Label each run of consecutive values, then measure the off runs.
    run_id = (off != off.shift()).cumsum()
    run_length = off.groupby(run_id).transform("size")
    long_weekend = off & (run_length >= LONG_WEEKEND_MIN_DAYS)
    df["is_long_weekend"] = days.map(long_weekend).astype(bool).to_numpy()
    return df
