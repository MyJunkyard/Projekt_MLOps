"""Config of the drift-robust leaves and ``model.target_transform``."""

import pytest
from pydantic import ValidationError

from src.config.models import ExternalConfig, PipelineConfig


def _pipeline(strategy="shared", scale=None, transform=None):
    target = {}
    if scale is not None:
        target["scale"] = scale
    model = {"type": "xgboost.XGBRegressor"}
    if transform is not None:
        model["target_transform"] = transform
    return PipelineConfig.model_validate(
        {
            "data": {
                "target_col": "price_eur_mwh",
                "train_end": "2024-01-01",
                "val_end": "2024-06-01",
            },
            "temporal": {"strategy": strategy, "horizon": 24},
            "features": {"target": target},
            "model": model,
        }
    )


class TestDerivedExternalLeaves:
    def test_defaults_disabled(self):
        """Positive: new leaves default to disabled with the 28-day window."""
        external = ExternalConfig()
        assert not external.relative.enabled and external.relative.windows == [672]
        assert not external.residual.enabled

    def test_relative_needs_an_acquisition_leaf(self):
        """Negative: relative without load/generation/cross_border."""
        with pytest.raises(ValidationError, match="external.relative requires"):
            ExternalConfig.model_validate({"relative": {"enabled": True}})

    def test_relative_with_load(self):
        """Positive: one acquisition leaf suffices."""
        cfg = ExternalConfig.model_validate(
            {"load": {"enabled": True}, "relative": {"enabled": True}}
        )
        assert cfg.relative.enabled

    def test_residual_needs_load_wind_solar(self):
        """Negative: residual without generation wind/solar names what is missing."""
        with pytest.raises(ValidationError, match=r"\['solar'\]"):
            ExternalConfig.model_validate(
                {
                    "load": {"enabled": True},
                    "generation": {"enabled": True, "sources": ["wind", "coal"]},
                    "residual": {"enabled": True},
                }
            )

    def test_residual_lag_is_the_later_cutoff(self):
        """Edge: the residual series wait for the slower publication."""
        cfg = ExternalConfig.model_validate(
            {
                "load": {"enabled": True, "availability_lag_hours": 1},
                "generation": {"enabled": True, "availability_lag_hours": 3},
                "residual": {"enabled": True},
            }
        )
        assert cfg.residual_lag_hours == 3

    def test_residual_relative_needs_residual(self):
        """Negative: residual_relative rescales the residual features."""
        with pytest.raises(ValidationError, match="residual_relative requires"):
            ExternalConfig.model_validate(
                {
                    "load": {"enabled": True},
                    "generation": {"enabled": True},
                    "residual_relative": {"enabled": True},
                }
            )

    def test_residual_relative_defaults(self):
        """Positive: disabled by default with the 28-day window."""
        leaf = ExternalConfig().residual_relative
        assert not leaf.enabled and leaf.window_hours == 672


class TestTargetTransform:
    def test_valid_with_scale(self):
        """Positive: shared + target.scale with the same window."""
        cfg = _pipeline(
            scale={"enabled": True, "window_hours": 336},
            transform={"window_hours": 336},
        )
        assert cfg.model.target_transform.kind == "asinh"
        assert cfg.model.target_transform.scale_floor == 1.0

    def test_default_is_off(self):
        """Positive: no transform unless configured."""
        assert _pipeline().model.target_transform is None

    @pytest.mark.parametrize("strategy", ["direct", "native"])
    def test_rejected_for_direct_and_native(self, strategy):
        """Negative: only single_step and shared are supported."""
        with pytest.raises(ValidationError, match="single_step or shared"):
            _pipeline(
                strategy=strategy,
                scale={"enabled": True},
                transform={},
            )

    def test_needs_scale_leaf(self):
        """Negative: the statistics come from features.target.scale."""
        with pytest.raises(ValidationError, match="target.scale.enabled"):
            _pipeline(transform={})

    def test_window_mismatch(self):
        """Negative: transform and scale windows must agree."""
        with pytest.raises(ValidationError, match="must equal"):
            _pipeline(
                scale={"enabled": True, "window_hours": 672},
                transform={"window_hours": 168},
            )

    def test_floor_must_be_positive(self):
        """Negative: a zero floor would allow division by zero."""
        with pytest.raises(ValidationError):
            _pipeline(scale={"enabled": True}, transform={"scale_floor": 0})
