"""The pipeline's exception hierarchy (``src/common/errors.py``) and its users."""

import pytest
import requests
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import (
    INVALID_PARAMETER_VALUE,
    PERMISSION_DENIED,
    RESOURCE_DOES_NOT_EXIST,
)

from src.common.errors import (
    ConfigError,
    DataUnavailableError,
    ExternalServiceError,
    PipelineError,
    SyntheticDataRefusedError,
)
from src.common.mlflow_errors import is_not_found, unavailable
from src.ingestion.entsoe import (
    ApiKeyConfigError,
    EntsoeRequestError,
    InvalidBiddingZoneError,
    MissingApiKeyError,
    _request_failed,
)
from src.ingestion.weather.openmeteo import OpenMeteoError, is_transient_request_error
from src.serving.inputs import MissingInputsError
from src.serving.registry import ModelDependencyError


def _http_error(status: int) -> requests.HTTPError:
    response = requests.Response()
    response.status_code = status
    return requests.HTTPError(f"{status} error", response=response)


class TestHierarchy:
    """Each concrete error has its kind and keeps its built-in base."""

    @pytest.mark.parametrize(
        "error, kind, builtin",
        [
            (MissingApiKeyError("x"), ConfigError, ValueError),
            (ApiKeyConfigError("x"), ConfigError, ValueError),
            (InvalidBiddingZoneError("x"), ConfigError, ValueError),
            (SyntheticDataRefusedError("x"), ConfigError, RuntimeError),
            (ModelDependencyError("x"), ConfigError, RuntimeError),
            (EntsoeRequestError("x", transient=True), ExternalServiceError, ValueError),
            (OpenMeteoError("x", transient=False), ExternalServiceError, RuntimeError),
            (MissingInputsError({"a": "b"}), DataUnavailableError, RuntimeError),
        ],
        ids=lambda value: type(value).__name__ if isinstance(value, Exception) else "",
    )
    def test_kind_and_builtin_base(self, error, kind, builtin):
        """Positive: new kind for callers, old base for existing excepts."""
        assert isinstance(error, kind)
        assert isinstance(error, builtin)
        assert isinstance(error, PipelineError)

    def test_external_errors_need_the_transient_flag(self):
        """Negative: an external error cannot be raised without saying if it is
        transient."""
        with pytest.raises(TypeError):
            ExternalServiceError("x")  # type: ignore[call-arg]

    def test_config_error_is_not_external(self):
        """Negative: the kinds are disjoint."""
        assert not isinstance(MissingApiKeyError("x"), ExternalServiceError)


class TestEntsoeRequestError:
    """``_request_failed`` classifies HTTP and network failures."""

    @pytest.mark.parametrize(
        "exc, transient",
        [
            (requests.ConnectionError("down"), True),
            (requests.Timeout("slow"), True),
            (_http_error(503), True),
            (_http_error(599), True),
            (_http_error(400), False),
            (_http_error(401), False),
        ],
        ids=["connection", "timeout", "503", "599", "400", "401"],
    )
    def test_transient_flag(self, exc, transient):
        """Positive/Negative: network and 5xx retry; 4xx do not."""
        error = _request_failed("prices", "PL", exc)
        assert isinstance(error, EntsoeRequestError)
        assert error.transient is transient

    def test_message_has_no_token(self):
        """Negative: the API key in a failing URL never reaches the error."""
        exc = requests.ConnectionError(
            "GET https://web-api.tp.entsoe.eu/api?securityToken=SECRET&x=1"
        )
        assert "SECRET" not in str(_request_failed("prices", "PL", exc))


class TestOpenMeteoTransient:
    """``is_transient_request_error`` for the Open-Meteo client."""

    def test_network_and_5xx_are_transient(self):
        """Positive: worth retrying."""
        assert is_transient_request_error(requests.ConnectionError("down"))
        assert is_transient_request_error(_http_error(502))

    def test_4xx_is_not_transient(self):
        """Negative: a bad request stays bad."""
        assert not is_transient_request_error(_http_error(400))


class TestMlflowErrors:
    """``common.mlflow_errors``: absent vs unavailable."""

    @pytest.mark.parametrize(
        "exc",
        [
            FileNotFoundError("x"),
            MlflowException("gone", error_code=RESOURCE_DOES_NOT_EXIST),
            MlflowException(
                "Registered model alias champion not found.",
                error_code=INVALID_PARAMETER_VALUE,
            ),
        ],
        ids=["file", "resource", "alias"],
    )
    def test_not_found(self, exc):
        """Positive: what the registry says when an object does not exist."""
        assert is_not_found(exc)

    @pytest.mark.parametrize(
        "exc",
        [
            MlflowException("API request to http://mlflow:5000 failed"),
            MlflowException("bad value", error_code=INVALID_PARAMETER_VALUE),
            RuntimeError("x"),
        ],
        ids=["request-failed", "other-invalid-parameter", "other"],
    )
    def test_not_not_found(self, exc):
        """Negative: an outage or a bad request is not "absent"."""
        assert not is_not_found(exc)

    def test_unavailable_is_transient_for_server_errors(self):
        """Positive: a failed request may succeed later; a 403 not."""
        assert unavailable(MlflowException("down"), "x").transient
        denied = MlflowException("no", error_code=PERMISSION_DENIED)
        assert not unavailable(denied, "x").transient
