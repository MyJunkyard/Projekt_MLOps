"""training/wrappers/catboost_categorical.py — CatBoost with native categoricals.

``CatBoostCategoricalRegressor`` (EXP-019) lets CatBoost treat chosen
feature columns (e.g. ``hour``, ``day_of_week``, ``month``) as categories
instead of numbers. Columns are named in config (``model.params.cat_features``)
and resolved to positions at fit time:

- the pipeline's matrices are plain float arrays, and CatBoost rejects float
  values in a categorical column, so the wrapper casts the named columns to
  integers before every ``fit`` and ``predict``;
- ``predict`` accepts the same plain array (columns in fit order) or a frame
  with the fit-time column names (serving);
- a categorical column must hold whole numbers without NaN — anything else
  raises instead of being silently truncated;
- CatBoost's on-disk training logs (``catboost_info/`` in the working
  directory) are off unless ``allow_writing_files`` is set in config.

The fitted CatBoost model is held as ``model_`` (composition, not a subclass):
CatBoost's own pickling only keeps its native state, so attributes of a
subclass would be lost when MLflow saves the model.

Requires the ``[models]`` extra; imported lazily by ``training.wrappers``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor


class CatBoostCategoricalRegressor:
    """CatBoost regressor whose ``cat_features`` are given by column name.

    Args:
        cat_features: Names of the feature columns to treat as categories.
        **params: Any other ``CatBoostRegressor`` constructor argument.
    """

    #: Library family for the early-stopping dispatch (``training.fitting``).
    model_family = "catboost"
    #: ``fit`` needs the feature names (the matrices carry none).
    needs_feature_names = True

    def __init__(self, cat_features: Sequence[str] = (), **params: Any) -> None:
        self.cat_features = list(cat_features)
        self.params = {"allow_writing_files": False, **params}

    # -- sklearn-style parameter access -------------------------------------

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Constructor arguments (``cat_features`` plus the CatBoost params)."""
        return {"cat_features": list(self.cat_features), **self.params}

    def set_params(self, **params: Any) -> CatBoostCategoricalRegressor:
        """Update constructor arguments (applied at the next ``fit``)."""
        if "cat_features" in params:
            self.cat_features = list(params.pop("cat_features"))
        self.params.update(params)
        return self

    # -- fit / predict -------------------------------------------------------

    def fit(
        self,
        X: Any,
        y: Any,
        *,
        feature_names: Sequence[str] | None = None,
        eval_set: tuple[Any, Any] | None = None,
        **fit_kwargs: Any,
    ) -> CatBoostCategoricalRegressor:
        """Fit CatBoost with the named columns as native categoricals.

        Args:
            X: Training features (array with ``feature_names``, or a frame).
            y: Training target.
            feature_names: Column names of ``X``; required for an array.
            eval_set: Optional ``(X_val, y_val)``, encoded the same way.
            **fit_kwargs: Passed to ``CatBoostRegressor.fit``
                (``early_stopping_rounds``, ``verbose``, ...).

        Returns:
            ``self``.

        Raises:
            ValueError: If the names are missing or do not match ``X``, a
                categorical name is not a feature, or a categorical column
                holds NaN or non-whole values.
        """
        names = _column_names(X, feature_names)
        unknown = sorted(set(self.cat_features) - set(names))
        if unknown:
            raise ValueError(
                f"model.params.cat_features {unknown} are not among the "
                f"selected features — remove them or select their family"
            )
        self.feature_names_in_ = names
        self.cat_feature_indices_ = [names.index(c) for c in self.cat_features]
        self.model_ = CatBoostRegressor(
            **self.params, cat_features=self.cat_feature_indices_
        )
        if eval_set is not None:
            X_val, y_val = eval_set
            fit_kwargs["eval_set"] = (self._encode(X_val), y_val)
        self.model_.fit(self._encode(X), y, **fit_kwargs)
        return self

    def predict(self, X: Any) -> np.ndarray:
        """Predict from an array in fit column order, or a named frame."""
        return np.asarray(self.model_.predict(self._encode(X)), dtype=float)

    def _encode(self, X: Any) -> pd.DataFrame:
        """``X`` as a frame in fit column order, categorical columns as int."""
        if isinstance(X, pd.DataFrame):
            missing = sorted(set(self.feature_names_in_) - set(X.columns))
            if missing:
                raise ValueError(f"Missing feature columns: {missing}")
            frame = X.loc[:, self.feature_names_in_].copy()
        else:
            values = np.asarray(X)
            if values.ndim != 2 or values.shape[1] != len(self.feature_names_in_):
                raise ValueError(
                    f"Expected {len(self.feature_names_in_)} feature columns, "
                    f"got shape {values.shape}"
                )
            frame = pd.DataFrame(values, columns=self.feature_names_in_)
        for column in self.cat_features:
            frame[column] = _as_categorical_ints(frame[column], column)
        return frame

    # -- fitted-model accessors used by the pipeline -------------------------

    @property
    def feature_importances_(self) -> np.ndarray:
        """CatBoost feature importances, in fit column order."""
        return np.asarray(self.model_.feature_importances_, dtype=float)

    def get_evals_result(self) -> dict[str, Any]:
        """CatBoost evaluation history (early stopping learning curve)."""
        result: dict[str, Any] = self.model_.get_evals_result()
        return result

    def get_best_iteration(self) -> int | None:
        """Best early-stopping iteration."""
        best: int | None = self.model_.get_best_iteration()
        return best

    def get_best_score(self) -> dict[str, Any]:
        """Best validation scores per metric."""
        scores: dict[str, Any] = self.model_.get_best_score()
        return scores


def _column_names(X: Any, feature_names: Sequence[str] | None) -> list[str]:
    """Feature names from the frame or the explicit list (they must agree)."""
    if isinstance(X, pd.DataFrame):
        names = [str(c) for c in X.columns]
        if feature_names is not None and list(feature_names) != names:
            raise ValueError("feature_names do not match the frame's columns")
        return names
    if feature_names is None:
        raise ValueError(
            "CatBoostCategoricalRegressor.fit needs feature_names for an array "
            "input (categorical columns are configured by name)"
        )
    names = list(feature_names)
    width = np.asarray(X).shape[1]
    if len(names) != width:
        raise ValueError(f"{len(names)} feature_names for {width} columns")
    return names


def _as_categorical_ints(values: pd.Series, column: str) -> pd.Series:
    """Whole-number values as ``int64``; NaN or fractions raise."""
    numeric = pd.to_numeric(values, errors="raise")
    if numeric.isna().any():
        raise ValueError(f"Categorical feature {column!r} contains NaN")
    as_int = numeric.astype("int64")
    if not np.array_equal(as_int.to_numpy(), numeric.to_numpy()):
        raise ValueError(f"Categorical feature {column!r} has non-whole values")
    return as_int
