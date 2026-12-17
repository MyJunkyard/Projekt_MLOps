"""Unit tests for serving/registry.py — loading a model with its provenance.

MLflow is mocked: the alias lookup, the logged config, the schema artifact
and the model loader.
"""

import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import yaml
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import (
    RESOURCE_DOES_NOT_EXIST,
)

from src.common.errors import TrackingUnavailableError
from src.common.schema import ColumnRole, ColumnSpec, FeatureSchema
from src.modeling.horizon import HORIZON_STEP_COL
from src.serving import registry
from src.serving.registry import ModelDependencyError, load_served_model
from src.tracking import runs
from src.tracking.runs import RunConfigError, load_run_config


def _raw_config() -> dict:
    return {
        "data": {
            "target_col": "price_eur_mwh",
            "train_end": "2024-01-01",
            "val_end": "2024-02-01",
        },
        "temporal": {"strategy": "single_step"},
        "model": {"type": "sklearn.dummy.DummyRegressor"},
    }


def _schema() -> FeatureSchema:
    def spec(name: str, family: str) -> ColumnSpec:
        return ColumnSpec(
            name=name, role=ColumnRole.FEATURE, family=family, alignment="origin"
        )

    return FeatureSchema(
        columns={
            "price_eur_mwh_recent_0h": spec("price_eur_mwh_recent_0h", "target.recent"),
            HORIZON_STEP_COL: ColumnSpec(
                name=HORIZON_STEP_COL,
                role=ColumnRole.FEATURE,
                family="horizon",
                alignment="target",
            ),
        }
    )


class TestLoadRunConfig:
    """The run's logged config."""

    def test_valid_config(self):
        """Positive: the logged YAML validates into a PipelineConfig."""
        with mock.patch.object(
            runs.mlflow.artifacts,
            "load_text",
            return_value=yaml.safe_dump(_raw_config()),
        ):
            cfg = load_run_config("r1")
        assert cfg.data.target_col == "price_eur_mwh"

    def test_outdated_config(self):
        """Negative: a key the current schema no longer knows -> retrain."""
        raw = _raw_config()
        raw["data"]["removed_key"] = 1
        with (
            mock.patch.object(
                runs.mlflow.artifacts, "load_text", return_value=yaml.safe_dump(raw)
            ),
            pytest.raises(RunConfigError, match="retrain"),
        ):
            load_run_config("r1")

    def test_missing_artifact(self):
        """Negative: an absent artifact is a RunConfigError, not a crash."""
        missing = MlflowException(
            "Failed to download artifacts", error_code=RESOURCE_DOES_NOT_EXIST
        )
        with (
            mock.patch.object(
                runs.mlflow.artifacts, "load_text", side_effect=missing
            ),
            pytest.raises(RunConfigError, match="no readable"),
        ):
            load_run_config("r1")

    def test_unreachable_server_is_not_a_missing_config(self):
        """Negative: an outage stays retryable instead of "retrain the model"."""
        with (
            mock.patch.object(
                runs.mlflow.artifacts,
                "load_text",
                side_effect=MlflowException("API request failed"),
            ),
            pytest.raises(TrackingUnavailableError),
        ):
            load_run_config("r1")


class TestLoadServedModel:
    """Alias -> run -> model, config, schema, strategy."""

    def _patches(self, sample_config, schema):
        client = mock.MagicMock()
        client.get_model_version_by_alias.return_value = SimpleNamespace(
            version=5, run_id="run-5", tags={"output_horizon": "24"}
        )
        return (
            mock.patch.object(registry, "connect", return_value=client),
            mock.patch.object(registry, "load_run_config", return_value=sample_config),
            mock.patch.object(
                registry, "get_run_temporal", return_value=("shared", 24)
            ),
            mock.patch.object(registry, "read_feature_schema", return_value=schema),
            mock.patch.object(
                registry, "load_model_from_registry", return_value="model"
            ),
            client,
        )

    def test_champion_with_its_provenance(self, sample_config):
        """Positive: run params set the strategy; horizon_step leaves the schema."""
        *patches, client = self._patches(sample_config, _schema())
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            served = load_served_model(sample_config, "xgboost")
        client.get_model_version_by_alias.assert_called_once_with("xgboost", "champion")
        assert (served.version, served.run_id, served.model) == ("5", "run-5", "model")
        assert (served.strategy, served.horizon) == ("shared", 24)
        assert served.feature_cols == ["price_eur_mwh_recent_0h", HORIZON_STEP_COL]
        assert served.base_cols == ["price_eur_mwh_recent_0h"]
        assert HORIZON_STEP_COL not in served.schema.columns
        assert served.tags == {"output_horizon": "24"}

    def test_by_run_id_skips_the_alias(self, sample_config):
        """Positive: a backfill can load any run."""
        *patches, client = self._patches(sample_config, _schema())
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            served = load_served_model(sample_config, run_id="run-9")
        client.get_model_version_by_alias.assert_not_called()
        assert (served.version, served.run_id) == (None, "run-9")

    def test_missing_schema(self, sample_config):
        """Negative: without its schema the features cannot be rebuilt."""
        *patches, _ = self._patches(sample_config, None)
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            with pytest.raises(ValueError, match="feature schema"):
                load_served_model(sample_config, "xgboost")


class _Sequence:
    """A sequence-model stand-in that records ``prepare``."""

    requires_context = True
    native_horizon = True
    encoder_length = 168

    def __init__(self, error: Exception | None = None) -> None:
        self.prepared = 0
        self.error = error

    def prepare(self) -> None:
        if self.error is not None:
            raise self.error
        self.prepared += 1


class TestSequenceModelLoad:
    """A sequence model is prepared at load; a missing extra fails there."""

    def _load(self, sample_config, model=None, load_error=None):
        patches = TestLoadServedModel()._patches(sample_config, _schema())[:4]
        loader = mock.patch.object(
            registry,
            "load_model_from_registry",
            return_value=model,
            side_effect=load_error,
        )
        with patches[0], patches[1], patches[2], patches[3], loader:
            return load_served_model(sample_config, "lstm")

    def test_prepared_once_with_the_thread_count(self, sample_config):
        """Positive: torch threads from the config, then prepare()."""
        sample_config.serving.torch_threads = 3
        torch = mock.MagicMock()
        model = _Sequence()
        with mock.patch.dict(sys.modules, {"torch": torch}):
            served = self._load(sample_config, model)
        torch.set_num_threads.assert_called_once_with(3)
        assert model.prepared == 1
        assert (served.encoder_length, served.context_hours) == (168, 168)

    def test_tabular_model_is_not_prepared(self, sample_config):
        """Negative: no torch for a tabular model."""
        with mock.patch.dict(sys.modules, {"torch": None}):
            served = self._load(sample_config, "model")
        assert served.context_hours == 0

    def test_unpickling_without_the_extra(self, sample_config):
        """Negative: torch missing at unpickle -> permanent, explained error."""
        with pytest.raises(ModelDependencyError, match="EXTRAS=models,deep"):
            self._load(sample_config, load_error=ModuleNotFoundError("torch"))

    def test_prepare_without_the_extra(self, sample_config):
        """Negative: pytorch-forecasting missing at prepare."""
        model = _Sequence(ImportError("pytorch_forecasting"))
        with (
            mock.patch.dict(sys.modules, {"torch": mock.MagicMock()}),
            pytest.raises(ModelDependencyError, match="pytorch_forecasting"),
        ):
            self._load(sample_config, model)
