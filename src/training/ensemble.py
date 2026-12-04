"""training/ensemble.py — ``DirectEnsemble``: the ``direct`` strategy's model.

``direct`` trains one model per horizon step. ``DirectEnsemble`` wraps the H
models in a plain sklearn-like object, so it goes through
``mlflow.sklearn.log_model`` like every other model: registered, versioned,
promotable, loadable.

**Cloudpickle caveat:** pickled by reference — its module path is part of
the pickle (same as ``training.baselines``).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt


class DirectEnsemble:
    """H independently fitted models, model ``h`` predicting step ``h``.

    Args:
        models: Fitted models, ``models[h - 1]`` predicts step ``h``.
        best_iterations: Optional per-step early-stopping best iterations.
    """

    def __init__(
        self,
        models: Sequence[Any],
        best_iterations: Sequence[int | None] | None = None,
    ) -> None:
        if not models:
            raise ValueError("DirectEnsemble needs at least one model")
        self.models = list(models)
        self.best_iterations_ = list(best_iterations or [None] * len(self.models))

    @property
    def horizon(self) -> int:
        """Number of steps H."""
        return len(self.models)

    def predict(self, X: npt.ArrayLike) -> np.ndarray:
        """All steps from one feature matrix: ``(n_samples, H)``.

        Column ``h - 1`` is step ``h``. Use :meth:`predict_steps` when each
        step has its own features (the day-ahead ``(origin, step)`` rows).
        """
        return np.column_stack(
            [np.asarray(m.predict(X), dtype=float) for m in self.models]
        )

    def predict_steps(self, X_steps: Sequence[npt.ArrayLike]) -> np.ndarray:
        """All steps, model ``h`` on its own features ``X_steps[h - 1]``.

        Args:
            X_steps: H feature matrices with the same number of rows.

        Returns:
            ``(n_samples, H)`` predictions.

        Raises:
            ValueError: If the number of matrices differs from H.
        """
        if len(X_steps) != self.horizon:
            raise ValueError(
                f"expected {self.horizon} step matrices, got {len(X_steps)}"
            )
        return np.column_stack(
            [
                np.asarray(m.predict(X), dtype=float)
                for m, X in zip(self.models, X_steps, strict=True)
            ]
        )

    def predict_step(self, X: npt.ArrayLike, h: int) -> np.ndarray:
        """One step: ``(n_samples,)`` from model ``h`` (1-based).

        Raises:
            ValueError: If ``h`` is outside ``1..H``.
        """
        if not 1 <= h <= self.horizon:
            raise ValueError(f"h must be in 1..{self.horizon}, got {h}")
        return np.asarray(self.models[h - 1].predict(X), dtype=float)

    @property
    def feature_importances_(self) -> np.ndarray:
        """Mean importance over the members that expose importances."""
        parts = [
            np.asarray(m.feature_importances_, dtype=float)
            for m in self.models
            if hasattr(m, "feature_importances_")
            and len(getattr(m, "feature_importances_", [])) > 0
        ]
        if not parts:
            return np.array([])
        return np.mean(np.vstack(parts), axis=0)
