"""config/models/training.py — ``model``, ``evaluation`` and ``mlflow``."""

from __future__ import annotations

from datetime import date
from typing import Annotated, Any, Literal

from pydantic import Field, PositiveInt, field_validator, model_validator

from src.config.models.base import StrictModel
from src.config.models.vocabulary import DMMode, SupportedMetric

TargetTransformKind = Literal["asinh"]


class TargetTransformConfig(StrictModel):
    """``model.target_transform`` — fit on a normalised target.

    The model is trained on ``asinh((y − median) / MAD)``, with the rolling
    median and MAD of the price over ``window_hours`` known at the origin
    (the ``features.target.scale`` columns, which must be selected). The price
    inputs are normalised the same way, and predictions are mapped back to
    EUR/MWh. ``scale_floor`` bounds the MAD from below (flat periods).
    Supported with every strategy; with ``native`` the sequence samples are
    normalised per delivery day (``training.target_transform``).
    """

    kind: TargetTransformKind = "asinh"
    window_hours: PositiveInt = 672
    scale_floor: Annotated[float, Field(gt=0)] = 1.0


class ModelConfig(StrictModel):
    """``model`` — model class (dotted import path) and hyperparameters."""

    type: str
    model_type: str | None = None
    params: dict[str, Any] = {}
    target_transform: TargetTransformConfig | None = None

    @field_validator("type")
    @classmethod
    def _dotted_path(cls, v: str) -> str:
        """``model.type`` must be a dotted import path (at least one dot)."""
        parts = v.split(".")
        if len(parts) < 2 or not all(part and part.isidentifier() for part in parts):
            raise ValueError(
                f"model.type must be a dotted import path like "
                f"'xgboost.XGBRegressor', got {v!r}"
            )
        return v

    @model_validator(mode="after")
    def _model_type_default(self) -> "ModelConfig":
        """Derive ``model_type`` from ``model.type`` when not given.

        ``xgboost.XGBRegressor`` -> ``xgboost``; this short key doubles as
        the MLflow registered-model name (bare names are fine on our
        dedicated server).
        """
        if self.model_type is None:
            object.__setattr__(self, "model_type", self.type.split(".")[0])
        return self


class EvaluationDiagnosticsConfig(StrictModel):
    """``evaluation.diagnostics`` — forecast diagnostics beyond the metric set.

    Logged as ``diag_{split}_*`` metrics plus artifacts for the val (train
    time) and test (evaluate) splits (``src/evaluation/diagnostics.py``).
    ``tail_quantile`` is the share of the split's highest and lowest prices
    that form the top and bottom regimes.
    """

    enabled: bool = True
    tail_quantile: Annotated[float, Field(gt=0, lt=0.5)] = 0.05


class EvaluationConfig(StrictModel):
    """``evaluation`` — metrics, plots, and residual breakdown columns."""

    primary_metric: SupportedMetric = "mae"
    metrics: list[SupportedMetric] = ["mae", "rmse", "smape", "rmae", "r2"]
    generate_plots: bool = True
    residual_breakdown: list[str] = ["hour", "day_of_week", "month", "is_holiday"]
    # Residual-analysis controls (consumed by src/evaluation/analysis.py).
    residual_quantiles: int = 5
    sample_week: date | None = None
    run_analysis_after_train: bool = True
    # Seasonal period for rMAE/MASE and the seasonal-naive baseline.
    # None = per-resolution default (168 hourly / 7 daily / 1 weekly, see
    # training.loader.resolve_naive_period).
    naive_period: PositiveInt | None = None
    dm_test: bool = True
    # Fixed Diebold–Mariano reference run for `report --dm`.
    dm_reference_run_id: str | None = None
    # DM comparison mode: one-step errors (every run) or whole H-step
    # trajectories (multi-step runs with the same horizon); `--dm-mode`
    # overrides it per report.
    dm_mode: DMMode = "one_step"
    diagnostics: EvaluationDiagnosticsConfig = EvaluationDiagnosticsConfig()

    @field_validator("residual_quantiles")
    @classmethod
    def _quantiles_non_negative(cls, v: int) -> int:
        """``0`` disables price-quantile breakdowns; negatives are nonsense."""
        if v < 0:
            raise ValueError(
                f"evaluation.residual_quantiles must be >= 0 (0 disables), got {v}"
            )
        return v

    @model_validator(mode="after")
    def _primary_in_metrics(self) -> "EvaluationConfig":
        """The comparison metric must be among the computed metrics."""
        if self.primary_metric not in self.metrics:
            raise ValueError(
                f"evaluation.primary_metric ({self.primary_metric!r}) must be "
                f"listed in evaluation.metrics ({self.metrics})"
            )
        return self


#: Tags the pipeline assigns itself. A user-supplied ``mlflow.run_tags`` entry
#: with one of these keys never reaches MLflow — see the validator below. Owned
#: here (``config`` is a strict leaf that imports nothing from ``src``) and
#: *imported* by ``tracking.training_runs``, not duplicated.
RESERVED_RUN_TAGS = frozenset(
    {
        "stage",
        "params_hash",
        "git_commit",
        "manifest_sha256",
        "superset_path",
        "superset_materialisation_hash",
    }
)


class PromotionConfig(StrictModel):
    """``mlflow.promotion`` — the challenger → champion gate of ``promote``.

    Both models are scored on the challenger's test window. The challenger
    is promoted when its MAE is lower (if ``require_lower_mae``) and the
    Diebold–Mariano test does not find it significantly worse at
    ``dm_alpha``.
    """

    dm_alpha: Annotated[float, Field(gt=0, lt=1)] = 0.05
    dm_mode: DMMode = "trajectory"
    require_lower_mae: bool = True


class MlflowConfig(StrictModel):
    """``mlflow`` — tracking, experiment, registry, and promotion policy.

    Every newly registered non-baseline version gets ``challenger_alias``.
    ``promote_to_production: true`` also moves ``champion_alias`` at train
    time (the research setup); with ``false`` (the default, fail-safe) only
    ``python -m src promote`` moves it, through the ``promotion`` gate.
    """

    tracking_uri: str = "http://localhost:5000"
    experiment_name: str = "energy-forecast"
    supported_model_types: list[str] = ["xgboost"]
    champion_alias: str = "champion"
    challenger_alias: str = "challenger"
    promote_to_production: bool = False
    promotion: PromotionConfig = PromotionConfig()
    run_tags: dict[str, str] = {}

    @model_validator(mode="after")
    def _distinct_aliases(self) -> MlflowConfig:
        """The champion and challenger aliases must differ.

        Raises:
            ValueError: If both aliases have the same name.
        """
        if self.champion_alias == self.challenger_alias:
            raise ValueError(
                "mlflow.champion_alias and mlflow.challenger_alias must differ "
                f"(both are {self.champion_alias!r})"
            )
        return self

    @field_validator("run_tags")
    @classmethod
    def _run_tags_not_reserved(cls, v: dict[str, str]) -> dict[str, str]:
        """Reject a ``run_tags`` key the pipeline owns.

        ``run_tags`` and the pipeline-written tags are **disjoint namespaces**:
        the convention keys (``exp_id``, ``series``) live only in ``run_tags``
        — no code writes them — while the six reserved keys are written only by
        code, so a human entry under the same name can only be a forgery
        attempt or a typo. Rejecting at load time (the config package's stated
        philosophy: *"typos fail at load time instead of mid-run"*) turns a
        failure *after a model was trained* into a pre-flight one.

        Args:
            v: The ``run_tags`` mapping from the config.

        Returns:
            The unchanged mapping.

        Raises:
            ValueError: If any key is reserved; the message names it.
        """
        overlap = sorted(set(v) & RESERVED_RUN_TAGS)
        if overlap:
            raise ValueError(
                f"mlflow.run_tags key(s) {overlap} are reserved for the "
                "pipeline and cannot be set in params.yaml. Reserved keys: "
                f"{sorted(RESERVED_RUN_TAGS)}. Use the convention keys "
                "(e.g. exp_id, series) instead."
            )
        return v
