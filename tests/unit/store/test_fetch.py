"""Unit tests for store/fetch.py — hour completeness, the window and a run.

The network is never touched: the request groups are replaced by stubs, and
the ENTSO-E / Open-Meteo downloaders are mocked.
"""

from unittest import mock

import numpy as np
import pandas as pd
import pytest

from src.config.models import PipelineConfig
from src.ingestion.entsoe import ApiKeyConfigError, MissingApiKeyError
from src.ingestion.entsoe_frames import psr_frame
from src.store import KIND_ACTUAL, KIND_FORECAST, InformationStore
from src.store import fetch as store_fetch
from src.store.fetch import (
    FetchGroup,
    complete_hours,
    fetch_groups,
    fetch_window,
    run_fetch,
)

NOW = pd.Timestamp("2026-12-08 10:00", tz="UTC")  # 11:00 local (CET)


def _merge(base: dict, updates: dict) -> dict:
    """``base`` with ``updates`` merged in recursively."""
    out = dict(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def _with_features(cfg: PipelineConfig, features: dict) -> PipelineConfig:
    """``cfg`` with feature-tree overrides, re-validated."""
    raw = _merge(cfg.model_dump(), {"features": features})
    return PipelineConfig.model_validate(raw)


def _clock(start: pd.Timestamp = NOW):
    """A clock that advances one second per reading."""
    ticks = iter(range(10_000))
    return lambda: start + pd.Timedelta(seconds=next(ticks))


class TestCompleteHours:
    """Only complete hours are kept, never partial averages."""

    def test_quarter_hours_need_all_four(self):
        """Positive: a full hour is averaged, a partial hour is left out."""
        index = pd.date_range("2026-12-08 08:00", periods=6, freq="15min", tz="UTC")
        frame = pd.DataFrame({"load_mw": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]}, index=index)
        hourly = complete_hours(frame)
        assert hourly.index.tolist() == [pd.Timestamp("2026-12-08 08:00Z")]
        assert hourly["load_mw"].tolist() == [2.5]

    def test_hourly_data_passes_through(self):
        """Positive: hourly values are complete hours."""
        index = pd.date_range("2026-12-08", periods=3, freq="h", tz="UTC")
        hourly = complete_hours(pd.DataFrame({"x": [1.0, 2.0, 3.0]}, index=index))
        assert hourly["x"].tolist() == [1.0, 2.0, 3.0]

    def test_microsecond_index_is_read_correctly(self):
        """Negative: a ``datetime64[us]`` index must not shrink the step."""
        index = pd.date_range(
            "2026-12-08", periods=8, freq="15min", tz="UTC", unit="us"
        )
        hourly = complete_hours(pd.DataFrame({"x": np.arange(8.0)}, index=index))
        assert len(hourly) == 2

    def test_missing_quarter_inside_an_hour_drops_it(self):
        """Negative: a quarter-hour gap makes that hour unknown."""
        index = pd.date_range("2026-12-08", periods=8, freq="15min", tz="UTC")
        values = np.arange(8.0)
        values[5] = np.nan
        hourly = complete_hours(pd.DataFrame({"x": values}, index=index))
        first_hour = pd.Timestamp("2026-12-08", tz="UTC")
        assert hourly["x"].dropna().index.tolist() == [first_hour]

    def test_empty_frame(self):
        """Negative: nothing in, an empty hourly frame out."""
        empty = pd.DataFrame({"x": []}, index=pd.DatetimeIndex([], tz="UTC"))
        assert complete_hours(empty).empty


class TestFetchWindow:
    """The window of a run."""

    def test_lookback_window_for_tomorrow(self, sample_config):
        """Positive: tomorrow's day, prices to its end, history before it."""
        window = fetch_window(sample_config, NOW)
        assert window.delivery_date == pd.Timestamp("2026-12-09")
        # End of 2026-12-09 local (CET) = 22:00 UTC.
        assert window.end == pd.Timestamp("2026-12-09 22:00Z")
        assert window.start < NOW - pd.Timedelta(days=1)
        assert window.weather_past_days >= 1
        # ENTSO-E forecasts from the start of today (local) = 23:00 UTC before.
        assert window.forecast_start == pd.Timestamp("2026-12-07 23:00Z")

    def test_days_override(self, sample_config):
        """Positive: the probe asks for the last N days only."""
        window = fetch_window(sample_config, NOW, days=2)
        assert window.start == NOW - pd.Timedelta(days=2)
        assert window.weather_past_days == 2

    def test_context_widens_every_window(self, sample_config):
        """Positive: a 7-day encoder moves every start back, not the end.

        The ENTSO-E forecasts too: the encoder rows read the forecasts made
        for their own days.
        """
        sample_config.features.weather.level.enabled = True
        base = fetch_window(sample_config, NOW)
        wide = fetch_window(sample_config, NOW, context_hours=168)
        assert base.start - wide.start == pd.Timedelta(days=7)
        assert wide.weather_past_days == base.weather_past_days + 7
        assert wide.end == base.end
        assert base.forecast_start - wide.forecast_start == pd.Timedelta(days=7)

    def test_days_override_ignores_the_context(self, sample_config):
        """Negative: the probe window stays as asked."""
        window = fetch_window(sample_config, NOW, days=2, context_hours=168)
        assert window == fetch_window(sample_config, NOW, days=2)

    def test_non_positive_days_rejected(self, sample_config):
        """Negative: a window of zero days makes no sense."""
        with pytest.raises(ValueError, match="days"):
            fetch_window(sample_config, NOW, days=0)


class TestFetchGroups:
    """Groups follow the enabled leaves."""

    def test_groups_of_a_full_config(self, sample_config):
        """Positive: prices, generation, one group per neighbour and location."""
        cfg = _with_features(
            sample_config,
            {
                "external": {
                    "generation": {"enabled": True},
                    "cross_border": {"enabled": True, "neighbours": ["CZ", "SK"]},
                },
                "weather": {
                    "locations": ["warsaw", "gdansk"],
                    "level": {"enabled": True},
                },
            },
        )
        names = [g.name for g in fetch_groups(cfg)]
        assert names[0].startswith("prices")
        assert "generation" in names
        assert {"cross_border:CZ", "cross_border:SK"} <= set(names)
        assert {"weather:warsaw", "weather:gdansk"} <= set(names)
        assert names[-2:] == ["forecast:load", "forecast:wind_solar"]
        assert [
            g.name for g in fetch_groups(cfg, weather=False, forecasts=False)
        ] == names[:4]

    def test_entsoe_forecasts_are_forecast_kind(self, sample_config):
        """Positive: the forecasts are stored as vintages, never as actuals."""
        groups = {g.name: g for g in fetch_groups(sample_config)}
        for name in ("forecast:load", "forecast:wind_solar"):
            assert (groups[name].kind, groups[name].source) == (
                KIND_FORECAST,
                "entsoe",
            )

    def test_entsoe_forecasts_can_be_left_out(self, sample_config):
        """Negative: --forecasts off, or collection disabled in the config."""
        names = [g.name for g in fetch_groups(sample_config, forecasts=False)]
        assert not any(name.startswith("forecast:") for name in names)
        sample_config.serving.forecast.collect_entsoe_forecasts = False
        names = [g.name for g in fetch_groups(sample_config)]
        assert not any(name.startswith("forecast:") for name in names)

    def test_disabled_leaves_have_no_groups(self, sample_config):
        """Negative: no weather group without weather.level."""
        names = [g.name for g in fetch_groups(sample_config)]
        assert not any(name.startswith(("weather", "cross_border")) for name in names)


def _stub_group(name: str, kind: str, frame: pd.DataFrame | Exception) -> FetchGroup:
    def download(_window):
        if isinstance(frame, Exception):
            raise frame
        return frame

    return FetchGroup(name, kind, "stub", download)


class TestRunFetch:
    """A run stores what is new and logs every group."""

    def _frame(self, values: list[float]) -> pd.DataFrame:
        hours = pd.date_range(
            "2026-12-08 05:00", periods=len(values), freq="h", tz="UTC"
        )
        return pd.DataFrame({"timestamp": hours, "load_mw": values})

    def test_one_failing_group_does_not_stop_the_others(self, sample_config, tmp_path):
        """Negative: an error is logged (redacted), the other group is stored."""
        store = InformationStore(tmp_path / "store")
        groups = [
            _stub_group(
                "broken",
                KIND_ACTUAL,
                ValueError("bad url ?securityToken=SECRET123&x=1"),
            ),
            _stub_group("ok", KIND_ACTUAL, self._frame([1.0, 2.0])),
        ]
        summary = run_fetch(
            sample_config, store, groups, clock=_clock(), retry_pause_seconds=0
        )
        assert summary.failed
        log = store.read_fetch_log().set_index("group")
        assert log.loc["broken", "status"] == "error"
        assert "SECRET123" not in log.loc["broken", "error"]
        assert log.loc["ok", "rows_written"] == 2
        assert len(store.read(kind=KIND_ACTUAL)) == 2

    def test_knowledge_time_is_after_the_download(self, sample_config, tmp_path):
        """Positive: records carry the clock reading after their group."""
        store = InformationStore(tmp_path / "store")
        groups = [
            _stub_group("a", KIND_ACTUAL, self._frame([1.0])),
            _stub_group("w", KIND_FORECAST, self._frame([5.0])),
        ]
        summary = run_fetch(
            sample_config, store, groups, clock=_clock(), retry_pause_seconds=0
        )
        assert not summary.failed
        times = store.read().groupby("kind")["knowledge_time"].first()
        assert times[KIND_ACTUAL] == NOW + pd.Timedelta(seconds=1)
        assert times[KIND_FORECAST] == NOW + pd.Timedelta(seconds=2)

    def test_refetch_is_diff_based(self, sample_config, tmp_path):
        """Positive: a second run stores only the new hour."""
        store = InformationStore(tmp_path / "store")
        run_fetch(
            sample_config,
            store,
            [_stub_group("a", KIND_ACTUAL, self._frame([1.0]))],
            clock=_clock(),
        )
        summary = run_fetch(
            sample_config,
            store,
            [_stub_group("a", KIND_ACTUAL, self._frame([1.0, 2.0]))],
            clock=_clock(NOW + pd.Timedelta(minutes=15)),
            retry_pause_seconds=0,
        )
        assert summary.log["rows_written"].tolist() == [1]


class TestMissingApiKey:
    """A missing or misconfigured key is a configuration error, not a failed group."""

    @pytest.mark.parametrize("error", [MissingApiKeyError, ApiKeyConfigError])
    def test_raised_after_every_group_is_logged(self, sample_config, tmp_path, error):
        """Negative: not retried, the other group still stored, then raised."""
        calls = []

        def no_key(_window):
            calls.append(1)
            raise error("no key")

        hours = pd.date_range("2026-12-08 05:00", periods=1, freq="h", tz="UTC")
        store = InformationStore(tmp_path / "store")
        groups = [
            FetchGroup("prices", KIND_ACTUAL, "stub", no_key),
            _stub_group(
                "weather", KIND_FORECAST, pd.DataFrame({"timestamp": hours, "t": [1.0]})
            ),
        ]
        with pytest.raises(error):
            run_fetch(
                sample_config, store, groups, clock=_clock(), retry_pause_seconds=0
            )
        assert calls == [1]
        log = store.read_fetch_log().set_index("group")
        assert log.loc["prices", "status"] == "error"
        assert log.loc["weather", "rows_written"] == 1


class _Flaky:
    """A download that fails ``failures`` times, then returns ``frame``."""

    def __init__(self, failures: int, frame: pd.DataFrame) -> None:
        self.failures, self.frame, self.calls = failures, frame, 0

    def __call__(self, _window):
        self.calls += 1
        if self.calls <= self.failures:
            raise ValueError("599 Server Error")
        return self.frame


class TestRetry:
    """A transient ENTSO-E error is retried once."""

    def _frame(self):
        hours = pd.date_range("2026-12-08 05:00", periods=2, freq="h", tz="UTC")
        return pd.DataFrame({"timestamp": hours, "load_mw": [1.0, 2.0]})

    def test_one_failure_then_success(self, sample_config, tmp_path):
        """Positive: the second attempt stores the data."""
        flaky = _Flaky(1, self._frame())
        group = FetchGroup("flows", KIND_ACTUAL, "stub", flaky)
        summary = run_fetch(
            sample_config,
            InformationStore(tmp_path / "store"),
            [group],
            clock=_clock(),
            retry_pause_seconds=0,
        )
        assert not summary.failed
        assert flaky.calls == 2
        assert summary.log["rows_written"].tolist() == [2]

    def test_persistent_failure_is_logged(self, sample_config, tmp_path):
        """Negative: after the last attempt the group is an error."""
        flaky = _Flaky(5, self._frame())
        group = FetchGroup("flows", KIND_ACTUAL, "stub", flaky)
        summary = run_fetch(
            sample_config,
            InformationStore(tmp_path / "store"),
            [group],
            clock=_clock(),
            attempts=3,
            retry_pause_seconds=0,
        )
        assert summary.failed
        assert flaky.calls == 3
        assert "599" in summary.log["error"].iloc[0]

    def test_empty_answer_still_logs_its_knowledge_time(self, sample_config, tmp_path):
        """Positive: a group with no rows still records when it was fetched."""
        group = FetchGroup(
            "empty", KIND_ACTUAL, "stub", lambda _w: pd.DataFrame(columns=["timestamp"])
        )
        summary = run_fetch(
            sample_config,
            InformationStore(tmp_path / "store"),
            [group],
            clock=_clock(),
            retry_pause_seconds=0,
        )
        assert summary.log["knowledge_time"].notna().all()


class TestDownloadGroups:
    """The real groups with mocked downloaders."""

    def test_flow_group_nets_complete_hours(self, sample_config):
        """Positive: import − export per complete hour; incomplete hour dropped."""
        cfg = _with_features(
            sample_config,
            {"external": {"cross_border": {"enabled": True, "neighbours": ["CZ"]}}},
        )
        index = pd.date_range("2026-12-08 08:00", periods=6, freq="15min", tz="UTC")
        imports = pd.DataFrame({0: np.full(6, 100.0)}, index=index)
        exports = pd.DataFrame({0: np.full(6, 30.0)}, index=index)
        group = [g for g in fetch_groups(cfg) if g.name == "cross_border:CZ"][0]
        with mock.patch.object(
            store_fetch, "download_flow_direction", side_effect=[imports, exports]
        ):
            frame = group.download(fetch_window(cfg, NOW))
        assert frame["flow_cz_mw"].tolist() == [70.0]

    def test_generation_group_needs_every_production_type(self, sample_config):
        """Negative: an hour with a missing production type is not stored."""
        cfg = _with_features(
            sample_config,
            {"external": {"generation": {"enabled": True, "sources": ["wind"]}}},
        )
        index = pd.date_range("2026-12-08 08:00", periods=2, freq="h", tz="UTC")
        psr = pd.DataFrame(
            {"Wind Onshore": [10.0, 20.0], "Wind Offshore": [1.0, np.nan]},
            index=index,
        )
        group = [g for g in fetch_groups(cfg) if g.name == "generation"][0]
        with mock.patch.object(
            store_fetch, "download_generation_psr", return_value=psr_frame(psr)
        ):
            frame = group.download(fetch_window(cfg, NOW))
        assert frame.set_index("timestamp")["wind_mw"].dropna().tolist() == [11.0]

    def test_load_forecast_group_keeps_complete_hours(self, sample_config):
        """Positive: quarter-hourly forecast -> hourly means of complete hours."""
        index = pd.date_range("2026-12-08 23:00", periods=6, freq="15min", tz="UTC")
        raw = pd.DataFrame({"load_mw": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]}, index=index)
        group = [g for g in fetch_groups(sample_config) if g.name == "forecast:load"]
        window = fetch_window(sample_config, NOW)
        with mock.patch.object(
            store_fetch, "download_load_forecast", return_value=raw
        ) as download:
            frame = group[0].download(window)
        download.assert_called_once_with(
            sample_config.data.entsoe, window.forecast_start, window.end
        )
        assert frame["load_mw"].tolist() == [2.5]

    def test_wind_solar_forecast_group_maps_sources(self, sample_config):
        """Positive: wind = onshore + offshore, an hour missing one type dropped."""
        index = pd.date_range("2026-12-08 23:00", periods=2, freq="h", tz="UTC")
        psr = pd.DataFrame(
            {
                "Solar": [0.0, 5.0],
                "Wind Onshore": [10.0, 20.0],
                "Wind Offshore": [1.0, np.nan],
            },
            index=index,
        )
        group = [
            g for g in fetch_groups(sample_config) if g.name == "forecast:wind_solar"
        ]
        with mock.patch.object(
            store_fetch, "download_wind_solar_forecast", return_value=psr_frame(psr)
        ):
            frame = group[0].download(fetch_window(sample_config, NOW))
        frame = frame.set_index("timestamp")
        assert frame["wind_mw"].dropna().tolist() == [11.0]
        assert frame["solar_mw"].tolist() == [0.0, 5.0]
