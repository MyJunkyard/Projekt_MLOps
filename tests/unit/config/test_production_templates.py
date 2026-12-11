"""The three production templates (xgboost, lstm, tft) share one feature tree.

One ingest + featurise serves all three model types, so the templates must
agree on everything that decides the superset and the serving inputs.
"""

from pathlib import Path

import pytest
import yaml

from src.common.superset import compute_materialisation_hash
from src.config.models import PipelineConfig

ROOT = Path(__file__).resolve().parents[3]
TEMPLATES = {
    kind: ROOT / "configs" / f"production{suffix}.example.yaml"
    for kind, suffix in (("xgboost", ""), ("lstm", "_lstm"), ("tft", "_tft"))
}


def _load(kind: str) -> PipelineConfig:
    raw = yaml.safe_load(TEMPLATES[kind].read_text(encoding="utf-8"))
    return PipelineConfig.model_validate(raw)


@pytest.fixture(scope="module")
def configs() -> dict[str, PipelineConfig]:
    return {kind: _load(kind) for kind in TEMPLATES}


@pytest.mark.parametrize("kind", ["lstm", "tft"])
class TestSequenceTemplates:
    def test_same_data_and_serving(self, configs, kind):
        """Positive: one ingest, one serving setup."""
        base, other = configs["xgboost"], configs[kind]
        assert other.data.model_dump() == base.data.model_dump()
        assert other.serving.model_dump() == base.serving.model_dump()
        assert other.monitoring.model_dump() == base.monitoring.model_dump()

    def test_same_features_except_select(self, configs, kind):
        """Positive: the feature tree (lags included) is production's."""
        base = configs["xgboost"].features.model_dump(exclude={"select"})
        assert configs[kind].features.model_dump(exclude={"select"}) == base

    def test_same_superset(self, configs, kind):
        """Positive: the superset of production.yaml serves this model too."""
        assert compute_materialisation_hash(configs[kind]) == (
            compute_materialisation_hash(configs["xgboost"])
        )

    def test_native_model_of_its_type(self, configs, kind):
        """Positive: strategy native, H = 24, registered as its own type."""
        cfg = configs[kind]
        assert (cfg.temporal.strategy, cfg.temporal.horizon) == ("native", 24)
        assert cfg.model.model_type == kind
        assert kind in cfg.mlflow.supported_model_types


def test_entsoe_lags_are_three_hours(configs):
    """Positive: every ENTSO-E actual at the provisional 3 h production lag."""
    for cfg in configs.values():
        leaves = cfg.features.external.leaves()
        lags = {leaf.availability_lag_hours for leaf in leaves.values() if leaf.enabled}
        assert lags == {3}
        assert cfg.serving.forecast.max_stale_hours == 3
