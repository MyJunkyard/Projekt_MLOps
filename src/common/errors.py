"""common/errors.py — The pipeline's exception hierarchy.

Every error the pipeline raises on purpose belongs to one of three kinds, and
the kind decides what a caller (the CLI's exit code, a retry loop, a
scheduler) does with it:

- :class:`ConfigError` — the configuration or the environment is wrong (an
  invalid setting, a missing API key or extra). Retrying cannot help.
- :class:`ExternalServiceError` — a data source or service failed. Its
  ``transient`` flag says whether a retry can succeed (a network error or a
  5xx answer) or not (a 4xx answer, an unusable response).
- :class:`DataUnavailableError` — the data a step needs does not exist yet
  (e.g. the inputs of a forecast are not published). A later run can
  succeed.

Concrete errors also keep the built-in base they always had (``ValueError``,
``RuntimeError``), so existing ``except`` clauses keep matching them.
"""


class PipelineError(Exception):
    """Base of every error the pipeline raises on purpose."""


class ConfigError(PipelineError):
    """The configuration or the environment is wrong; a retry cannot help."""


class ExternalServiceError(PipelineError):
    """A data source or service failed.

    Args:
        message: What failed, without secrets.
        transient: Whether a retry can succeed (network error, 5xx answer).
    """

    def __init__(self, message: str, *, transient: bool) -> None:
        super().__init__(message)
        self.transient = transient


class TrackingUnavailableError(ExternalServiceError):
    """The MLflow tracking server or registry did not answer usefully.

    Never read as "the run / alias does not exist": an outage must not look
    like an empty registry (e.g. a promotion without a champion).
    """


class DataUnavailableError(PipelineError):
    """The data a step needs does not exist yet; a later run can succeed."""


class SyntheticDataRefusedError(ConfigError, RuntimeError):
    """Synthetic data would be used although the config does not allow it."""
