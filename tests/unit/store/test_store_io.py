"""Unit tests for store/model.py and store/io.py — the information store."""

import pandas as pd
import pytest

from src.store import (
    KIND_ACTUAL,
    KIND_FORECAST,
    STORE_COLUMNS,
    InformationStore,
    to_records,
    validate_records,
)
from src.store.io import FETCH_LOG_COLUMNS

T0 = pd.Timestamp("2026-12-08 09:00", tz="UTC")


def _hours(start: str, n: int) -> pd.DatetimeIndex:
    return pd.date_range(start, periods=n, freq="h", tz="UTC")


def _actuals(values: dict[str, list[float]], start: str, knowledge: pd.Timestamp):
    """Actual records of ``entsoe`` from a column -> values mapping."""
    n = len(next(iter(values.values())))
    frame = pd.DataFrame({"timestamp": _hours(start, n), **values})
    return to_records(frame, KIND_ACTUAL, "entsoe", knowledge)


class TestRecordsContract:
    """``to_records`` / ``validate_records``."""

    def test_wide_frame_becomes_long_without_nan(self):
        """Positive: one row per non-missing value, store columns and UTC times."""
        frame = pd.DataFrame(
            {
                "timestamp": _hours("2026-12-08", 3),
                "load_mw": [1.0, None, 3.0],
                "wind_mw": [4.0, 5.0, 6.0],
            }
        )
        records = to_records(frame, KIND_ACTUAL, "entsoe", T0)
        assert list(records.columns) == STORE_COLUMNS
        assert len(records) == 5
        assert str(records["valid_time"].dt.tz) == "UTC"
        assert records["knowledge_time"].eq(T0).all()
        assert records["issue_time"].isna().all()

    def test_unknown_kind_rejected(self):
        """Negative: only actual and forecast are kinds."""
        frame = pd.DataFrame({"timestamp": _hours("2026-12-08", 1), "x": [1.0]})
        with pytest.raises(ValueError, match="unknown store kind"):
            to_records(frame, "guess", "entsoe", T0)

    def test_repeated_version_key_rejected(self):
        """Negative: the same value version cannot appear twice."""
        records = _actuals({"load_mw": [1.0]}, "2026-12-08", T0)
        with pytest.raises(ValueError, match="repeat"):
            validate_records(pd.concat([records, records]))

    def test_missing_column_rejected(self):
        """Negative: a record frame without the contract columns fails."""
        with pytest.raises(ValueError, match="lack column"):
            validate_records(pd.DataFrame({"series": ["x"]}))


class TestAppendAndAsOf:
    """Diff-based actuals, whole forecast vintages, as-of reads."""

    def test_overlapping_actuals_store_only_new_and_changed(self, tmp_path):
        """Positive: a refetch stores the new hour and the revision only."""
        store = InformationStore(tmp_path / "store")
        assert store.append(_actuals({"load_mw": [1.0, 2.0]}, "2026-12-08", T0)) == 2
        later = T0 + pd.Timedelta(hours=1)
        refetch = _actuals({"load_mw": [1.0, 2.5, 3.0]}, "2026-12-08", later)
        assert store.append(refetch) == 2  # 01:00 revised, 02:00 new
        assert len(store.read(kind=KIND_ACTUAL)) == 4

    def test_identical_refetch_writes_nothing(self, tmp_path):
        """Negative: the same values again are no new version (no file)."""
        store = InformationStore(tmp_path / "store")
        store.append(_actuals({"load_mw": [1.0, 2.0]}, "2026-12-08", T0))
        again = _actuals(
            {"load_mw": [1.0, 2.0]}, "2026-12-08", T0 + pd.Timedelta(1, "h")
        )
        assert store.append(again) == 0
        assert len(list((tmp_path / "store").rglob("*.parquet"))) == 1

    def test_as_of_returns_what_was_known_then(self, tmp_path):
        """Positive: the version known at t, not a later revision."""
        store = InformationStore(tmp_path / "store")
        store.append(_actuals({"load_mw": [1.0]}, "2026-12-08", T0))
        revised_at = T0 + pd.Timedelta(hours=2)
        store.append(_actuals({"load_mw": [9.0]}, "2026-12-08", revised_at))
        then = store.as_of(T0 + pd.Timedelta(hours=1), kind=KIND_ACTUAL)
        now = store.as_of(None, kind=KIND_ACTUAL)
        assert then["value"].tolist() == [1.0]
        assert now["value"].tolist() == [9.0]

    def test_as_of_before_anything_is_empty(self, tmp_path):
        """Negative: nothing is known before the first fetch."""
        store = InformationStore(tmp_path / "store")
        store.append(_actuals({"load_mw": [1.0]}, "2026-12-08", T0))
        assert store.as_of(T0 - pd.Timedelta(seconds=1)).empty

    def test_forecast_vintages_coexist_and_as_of_picks_latest(self, tmp_path):
        """Positive: two vintages of the same hour are both kept."""
        store = InformationStore(tmp_path / "store")
        hour = pd.DataFrame({"timestamp": _hours("2026-12-09", 1), "warsaw__t": [1.0]})
        first = to_records(hour, KIND_FORECAST, "openmeteo_forecast", T0)
        second_at = T0 + pd.Timedelta(hours=1)
        second = to_records(
            hour.assign(warsaw__t=[2.0]), KIND_FORECAST, "openmeteo_forecast", second_at
        )
        store.append(first)
        store.append(second)
        assert len(store.read(kind=KIND_FORECAST)) == 2
        assert store.as_of(T0, kind=KIND_FORECAST)["value"].tolist() == [1.0]
        assert store.as_of(second_at, kind=KIND_FORECAST)["value"].tolist() == [2.0]

    def test_kinds_never_mix(self, tmp_path):
        """Negative: a forecast of a series is not returned as its actual."""
        store = InformationStore(tmp_path / "store")
        hour = pd.DataFrame({"timestamp": _hours("2026-12-08", 1), "load_mw": [5.0]})
        store.append(to_records(hour, KIND_FORECAST, "entsoe", T0))
        assert store.as_of(None, kind=KIND_ACTUAL).empty

    def test_read_filters_valid_range_and_series(self, tmp_path):
        """Positive: inclusive valid-time bounds and a series filter."""
        store = InformationStore(tmp_path / "store")
        store.append(
            _actuals(
                {"load_mw": [1.0, 2.0, 3.0], "wind_mw": [4, 5, 6]}, "2026-12-08", T0
            )
        )
        part = store.read(
            series=["load_mw"],
            valid_start="2026-12-08 01:00Z",
            valid_end="2026-12-08 02:00Z",
        )
        assert part["value"].tolist() == [2.0, 3.0]

    def test_same_knowledge_time_twice_gets_a_new_file(self, tmp_path):
        """Positive: two writes at the same instant both survive."""
        store = InformationStore(tmp_path / "store")
        store.append(_actuals({"load_mw": [1.0]}, "2026-12-08", T0))
        store.append(_actuals({"wind_mw": [2.0]}, "2026-12-08", T0))
        assert len(store.read()) == 2


class TestFirstSeen:
    """First-seen times: the publication statistic."""

    def test_first_seen_is_the_earliest_knowledge_time(self, tmp_path):
        """Positive: a revision does not move an hour's first-seen time."""
        store = InformationStore(tmp_path / "store")
        store.append(_actuals({"load_mw": [1.0]}, "2026-12-08", T0))
        later = T0 + pd.Timedelta(hours=1)
        store.append(_actuals({"load_mw": [2.0, 3.0]}, "2026-12-08", later))
        seen = store.first_seen(series=["load_mw"]).set_index("valid_time")
        assert seen.loc[pd.Timestamp("2026-12-08 00:00Z"), "first_seen"] == T0
        assert seen.loc[pd.Timestamp("2026-12-08 01:00Z"), "first_seen"] == later

    def test_empty_store_has_no_first_seen(self, tmp_path):
        """Negative: nothing stored, nothing seen."""
        assert InformationStore(tmp_path / "none").first_seen().empty


class TestFetchLog:
    """The fetch log."""

    def _entries(self, status: str = "ok") -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "fetch_time": T0,
                    "knowledge_time": T0,
                    "source": "entsoe",
                    "group": "prices",
                    "status": status,
                    "rows_received": 3,
                    "rows_written": 3,
                    "valid_end": T0,
                    "error": "",
                }
            ]
        )

    def test_round_trip(self, tmp_path):
        """Positive: entries written are read back."""
        store = InformationStore(tmp_path / "store")
        store.log_fetch(self._entries())
        store.log_fetch(self._entries("error"))
        log = store.read_fetch_log()
        assert list(log.columns) == FETCH_LOG_COLUMNS
        assert log["status"].tolist() == ["ok", "error"]

    def test_missing_column_rejected(self, tmp_path):
        """Negative: a malformed entry is refused."""
        with pytest.raises(ValueError, match="lack column"):
            InformationStore(tmp_path).log_fetch(self._entries().drop(columns="error"))

    def test_fetch_log_is_not_read_as_records(self, tmp_path):
        """Negative: log files never appear among the stored values."""
        store = InformationStore(tmp_path / "store")
        store.log_fetch(self._entries())
        assert store.read().empty
