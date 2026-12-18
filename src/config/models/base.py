"""config/models/base.py — base model of every config section."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class StrictModel(BaseModel):
    """Base for all config models: unknown keys are rejected.

    A typo in ``params.yaml`` (e.g. ``raw_pat``) must fail validation at
    load time, not silently disappear. Adding a key to ``params.yaml``
    therefore requires adding the field here in the same change — the
    model is the source of truth for the configuration shape.
    """

    model_config = ConfigDict(extra="forbid")
