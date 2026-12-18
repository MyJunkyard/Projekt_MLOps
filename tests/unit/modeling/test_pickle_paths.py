"""Stored models keep unpickling after ``src.modeling`` took the baselines."""

import pickle

import src.modeling.baselines as modeling_baselines
import src.training.baselines as legacy_baselines
from src.modeling.baselines import PersistenceModel


class TestLegacyBaselinePath:
    def test_old_path_names_the_same_classes(self):
        """Positive: the old module path resolves to the moved classes."""
        assert legacy_baselines.PersistenceModel is modeling_baselines.PersistenceModel
        assert (
            legacy_baselines.SeasonalNaiveModel is modeling_baselines.SeasonalNaiveModel
        )

    def test_pickle_with_the_old_path_loads(self):
        """Positive: a pickle that names ``src.training.baselines`` still loads."""
        model = PersistenceModel(resolution="hourly", publication_lag_hours=3)
        legacy = pickle.dumps(model).replace(
            b"src.modeling.baselines", b"src.training.baselines"
        )
        assert b"src.training.baselines" in legacy
        loaded = pickle.loads(legacy)
        assert type(loaded) is PersistenceModel
        assert vars(loaded) == vars(model)
