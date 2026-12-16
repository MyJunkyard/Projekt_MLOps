"""training/baselines.py — import path of the naive baselines in stored pickles.

Registered baseline models were pickled as
``src.training.baselines.PersistenceModel`` / ``SeasonalNaiveModel``; this
module keeps that path loadable. Code imports :mod:`src.modeling.baselines`.

TODO: Stage 5 - drop after every registered model is retrained.
"""

from src.modeling.baselines import PersistenceModel, SeasonalNaiveModel

__all__ = ["PersistenceModel", "SeasonalNaiveModel"]
