"""``src/common/retry.py`` — the one retry loop of external calls."""

import pytest

from src.common import retry
from src.common.errors import ConfigError, ExternalServiceError
from src.common.retry import is_transient, retry_call


class _Calls:
    """A callable that raises the given errors in turn, then returns ``"ok"``."""

    def __init__(self, *errors: Exception) -> None:
        self.errors, self.count = list(errors), 0

    def __call__(self) -> str:
        self.count += 1
        if self.errors:
            raise self.errors.pop(0)
        return "ok"


def _transient() -> ExternalServiceError:
    return ExternalServiceError("503", transient=True)


class TestRetryCall:
    """Attempts, pauses and which errors are retried."""

    def test_succeeds_after_transient_errors(self):
        """Positive: transient errors are retried with a growing pause."""
        sleeps: list[float] = []
        call = _Calls(_transient(), _transient())
        result = retry_call(
            call,
            attempts=3,
            pause_seconds=1.0,
            backoff=2.0,
            label="x",
            sleep=sleeps.append,
        )
        assert result == "ok"
        assert call.count == 3
        assert sleeps == [1.0, 2.0]

    def test_gives_up_after_the_last_attempt(self):
        """Negative: the last error propagates unchanged."""
        error = _transient()
        call = _Calls(_transient(), _transient(), error)
        with pytest.raises(ExternalServiceError) as raised:
            retry_call(
                call, attempts=3, pause_seconds=0, label="x", sleep=lambda _: None
            )
        assert raised.value is error
        assert call.count == 3

    @pytest.mark.parametrize(
        "error",
        [
            ExternalServiceError("400", transient=False),
            ConfigError("no key"),
            ValueError("bug"),
        ],
        ids=["not-transient", "config", "other"],
    )
    def test_non_retryable_errors_raise_at_once(self, error):
        """Negative: only transient errors earn another try."""
        sleeps: list[float] = []
        call = _Calls(error)
        with pytest.raises(type(error)):
            retry_call(
                call, attempts=5, pause_seconds=1, label="x", sleep=sleeps.append
            )
        assert call.count == 1
        assert sleeps == []

    def test_custom_predicate(self):
        """Positive: ``retry_on`` decides for errors outside the hierarchy."""
        call = _Calls(KeyError("a"))
        result = retry_call(
            call,
            attempts=2,
            pause_seconds=0,
            label="x",
            retry_on=lambda exc: isinstance(exc, KeyError),
            sleep=lambda _: None,
        )
        assert result == "ok"

    def test_default_sleep_is_looked_up_at_call_time(self, monkeypatch):
        """Edge: patching ``time.sleep`` reaches the default pause."""
        sleeps: list[float] = []
        monkeypatch.setattr(retry.time, "sleep", sleeps.append)
        retry_call(_Calls(_transient()), attempts=2, pause_seconds=3, label="x")
        assert sleeps == [3]

    def test_describe_hides_secrets_in_the_log(self, caplog):
        """Negative: the log shows the described error, not the raw one."""
        call = _Calls(ExternalServiceError("token=SECRET", transient=True))
        retry_call(
            call,
            attempts=2,
            pause_seconds=0,
            label="x",
            describe=lambda exc: "redacted",
            sleep=lambda _: None,
        )
        assert "SECRET" not in caplog.text
        assert "redacted" in caplog.text


class TestIsTransient:
    """``is_transient`` follows the error kinds."""

    def test_transient_external_error(self):
        """Positive: a transient service error is retried."""
        assert is_transient(_transient())

    def test_other_errors(self):
        """Negative: config errors, permanent service errors and bugs are not."""
        assert not is_transient(ConfigError("x"))
        assert not is_transient(ExternalServiceError("x", transient=False))
        assert not is_transient(RuntimeError("x"))
