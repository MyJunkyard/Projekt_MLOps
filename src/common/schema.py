"""common/schema.py — Column metadata registry (``ColumnSpec``/``FeatureSchema``).

The structured counterpart to flat column names. Feature-engineering
blocks *declare* what they produce as ``ColumnSpec`` records; the
resulting ``FeatureSchema`` travels alongside the DataFrame (saved as
``features_schema.json`` next to ``features.parquet``) so downstream
consumers (training loader, serving validation, plots, contract tests)
can ask questions like "which columns are availability-lagged generation
features?" **without parsing name patterns**.

Design rules:

- **Flat names stay opaque identifiers.** Nothing in this module
  interprets name structure; semantics live in the metadata fields
  (``role``, ``family``, ``availability``, ``alignment``,
  ``availability_lag_hours``, ``derived_from``).
- **Families come from one registry.** ``family`` must be registered in
  ``common/families.py``; ``availability`` is filled from the registry (an
  explicit value must agree with it), so the selection unit and the
  known-future/observed split can never drift apart per column.
- **Strict leaf.** Imports only stdlib + pydantic (and the stdlib-only
  family registry) — same layering as ``config/models.py``; every package
  may depend on it.
- **Drift guard.** :meth:`FeatureSchema.assert_matches_dataframe` pins
  the schema to the actual frame columns, so a block that adds a column
  without declaring it (or declares one it fails to add) fails fast.

Pydantic v2 preserves ``dict`` insertion order, so ``columns`` doubles
as the canonical column order.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from enum import Enum
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.common.atomic import write_text_atomic
from src.common.columns import (
    DELIVERY_DATE_COL,
    DST_FILLED_COL,
    IS_IMPUTED_COL,
    SLOT_COL,
    TIMESTAMP_COL,
)
from src.common.families import Availability, availability_of

MODULE_LOGGER_NAME = "src.common.schema"
logger = logging.getLogger(MODULE_LOGGER_NAME)


#: How a feature value moves when a later target period is forecast from an
#: earlier origin (multi-period horizons, ``modeling.horizon``):
#:
#: - ``origin``: a property of the origin (values known at it, the freshest
#:   same-slot value); taken from the origin's own period.
#: - ``target``: a property of the target period (calendar); taken from it.
#: - ``weekly``: the same slot one or more weeks before the target period;
#:   taken from the latest week still known at the origin.
Alignment = Literal["origin", "target", "weekly"]


class ColumnRole(str, Enum):
    """Semantic role of a column in a pipeline DataFrame."""

    IDENTIFIER = "identifier"  # row key (timestamp) — never a feature
    TARGET = "target"  # prediction target — never a feature
    FEATURE = "feature"  # model input
    META = "meta"  # bookkeeping (e.g. is_imputed) — excluded from X


class ColumnSpec(BaseModel):
    """Metadata for one column of a pipeline DataFrame.

    Attributes:
        name: Column name (the flat string used in the DataFrame).
        role: Semantic role (see :class:`ColumnRole`).
        family: Registered family (``common/families.py``), e.g.
            ``"calendar.basic"``, ``"target.seasonal"``, ``"external.load"``;
            non-feature columns use ``"base"``, ``"target"`` or ``"meta"``.
            The unit of ``features.select.families``.
        availability: When the value is known relative to the forecast
            origin. Filled from the family registry; ``None`` for
            non-feature families.
        dtype: Pandas/numpy dtype string of the column values.
        alignment: How the value is re-anchored for later target periods
            (see :data:`Alignment`); ``None`` for non-feature columns.
        availability_lag_hours: Publication delay of the underlying
            measurement in hours (time between the end of a period and its
            value being known; 0 for prices and calendar).
        derived_from: Names of the raw/source columns this column was
            computed from (empty for base columns).
        description: Human-readable explanation (optional).
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    role: ColumnRole
    family: str = "base"
    availability: Availability | None = None
    alignment: Alignment | None = None
    dtype: str = "float64"
    availability_lag_hours: int = Field(default=0, ge=0)
    derived_from: list[str] = Field(default_factory=list)
    description: str = ""

    @model_validator(mode="after")
    def _availability_from_registry(self) -> "ColumnSpec":
        """Fill ``availability`` from the family registry and check it.

        Raises:
            ValueError: If the family is unregistered, an explicit
                availability disagrees with the registry, or a FEATURE
                column sits in a non-feature family.
        """
        expected = availability_of(self.family)
        if self.availability is None:
            self.availability = expected
        elif self.availability != expected:
            raise ValueError(
                f"column {self.name!r}: availability {self.availability!r} "
                f"disagrees with family {self.family!r} ({expected!r})"
            )
        if self.role == ColumnRole.FEATURE and expected is None:
            raise ValueError(
                f"feature column {self.name!r} is in non-feature family "
                f"{self.family!r} — declare it in a feature family"
            )
        return self


class FeatureSchema(BaseModel):
    """Ordered registry of :class:`ColumnSpec` for one DataFrame.

    The single source of truth for "what is in ``features.parquet`` and
    what does each column mean". Saved next to the parquet as
    ``features_schema.json`` and logged to MLflow with every training
    run so serving-time validation can key on metadata instead of name
    patterns.
    """

    model_config = ConfigDict(extra="forbid")

    columns: dict[str, ColumnSpec]

    # -- lookups ----------------------------------------------------------

    def names(self) -> list[str]:
        """All column names in canonical order."""
        return list(self.columns)

    def feature_names(self) -> list[str]:
        """Names of columns with role ``FEATURE`` (the model matrix X)."""
        return [
            name
            for name, spec in self.columns.items()
            if spec.role == ColumnRole.FEATURE
        ]

    def select(
        self,
        role: ColumnRole | None = None,
        family: str | None = None,
        availability: str | None = None,
    ) -> list[str]:
        """Names matching the given role, family and availability (AND).

        Args:
            role: Restrict to this role (``None`` = any).
            family: Restrict to this exact family (``None`` = any).
            availability: Restrict to this availability (``None`` = any).

        Returns:
            Matching column names in canonical order.
        """
        return [
            name
            for name, spec in self.columns.items()
            if (role is None or spec.role == role)
            and (family is None or spec.family == family)
            and (availability is None or spec.availability == availability)
        ]

    def families(self, role: ColumnRole | None = ColumnRole.FEATURE) -> list[str]:
        """Distinct families present, sorted.

        Args:
            role: Only count columns of this role (``None`` = any).

        Returns:
            Sorted family names.
        """
        return sorted(
            {
                spec.family
                for spec in self.columns.values()
                if role is None or spec.role == role
            }
        )

    # -- drift guard -------------------------------------------------------

    def assert_matches_dataframe(self, df: pd.DataFrame) -> None:
        """Raise unless the schema and the frame agree on columns.

        The runtime drift guard: every schema column must exist in the
        frame (a declared-but-absent column means a block lied about its
        output) and every frame column must be declared (an undeclared
        column would silently escape the metadata registry).

        Args:
            df: The DataFrame the schema describes.

        Raises:
            ValueError: Listing exactly which columns are missing from
                the frame vs. undeclared in the schema.
        """
        frame_cols = set(df.columns)
        schema_cols = set(self.columns)
        missing = sorted(schema_cols - frame_cols)
        undeclared = sorted(frame_cols - schema_cols)
        if missing or undeclared:
            raise ValueError(
                "FeatureSchema does not match the DataFrame — "
                f"declared but absent from frame: {missing}; "
                f"present in frame but undeclared: {undeclared}. "
                "Fix the feature block that produced the mismatch."
            )

    # -- persistence --------------------------------------------------------

    def save(self, path: str | Path) -> Path:
        """Write the schema as JSON; returns the written path."""
        path_obj = write_text_atomic(self.model_dump_json(indent=2), path)
        logger.info("Feature schema written to %s", path_obj)
        return path_obj

    @classmethod
    def from_file(cls, path: str | Path) -> "FeatureSchema":
        """Load a schema from a JSON file written by :meth:`save`.

        Raises:
            FileNotFoundError: If the file does not exist.
            pydantic.ValidationError: If the JSON does not match the model.
        """
        path_obj = Path(path)
        return cls.model_validate_json(path_obj.read_text(encoding="utf-8"))

    def subset(self, names: list[str]) -> "FeatureSchema":
        """Filter the schema to ``names``, in canonical (this schema's) order.

        The subset schema describes a resolved experiment selection: it is
        what training logs to MLflow and what serving/evaluate resolve
        against, so a model instance is pinned to the exact columns it was
        fitted on.

        Ordering follows the superset schema, not the ``names`` argument:
        ``params.yaml`` lists selections in an arbitrary order, and a
        run's schema must be reproducible regardless of how the selection
        was written.

        Args:
            names: Column names to keep (may include non-FEATURE roles).

        Returns:
            A new :class:`FeatureSchema` covering exactly ``names``, in
            canonical column order.

        Raises:
            ValueError: If any name is not in the schema.
        """
        requested = set(names)
        unknown = requested - set(self.columns)
        if unknown:
            raise ValueError(
                f"unknown column(s) {sorted(unknown)} not in schema "
                f"(available: {sorted(self.columns)})"
            )
        return FeatureSchema(
            columns={
                name: spec for name, spec in self.columns.items() if name in requested
            }
        )

    def to_json(self) -> str:
        """Serialize to a JSON string (``model_dump_json`` alias)."""
        return self.model_dump_json(indent=2)


#: Identifier columns of a superset besides the timestamp.
_KEY_COLUMNS: dict[str, str] = {DELIVERY_DATE_COL: "datetime64[ns]", SLOT_COL: "int64"}

#: Families whose values describe the target period (``alignment="target"``).
_TARGET_ALIGNED_FAMILIES = frozenset(
    {"calendar.basic", "calendar.holiday_adjacent", "horizon"}
)


def default_alignment(family: str) -> Alignment:
    """The alignment a feature family has unless declared otherwise.

    Calendar and the forecast step describe the target period; every other
    family is a value known at the origin.
    """
    return "target" if family in _TARGET_ALIGNED_FAMILIES else "origin"


def schema_from_dataframe(
    df: pd.DataFrame,
    *,
    target_col: str,
    families: Mapping[str, str],
    timestamp_col: str = TIMESTAMP_COL,
    meta_cols: tuple[str, ...] = (IS_IMPUTED_COL, DST_FILLED_COL),
    alignments: Mapping[str, Alignment] | None = None,
) -> FeatureSchema:
    """Build a schema for a hand-made frame (tests, bootstrapping).

    Declares the identifiers (``timestamp`` and, when present,
    ``delivery_date`` / ``slot``), the target, known meta columns, and every
    other column as a feature of the family given in ``families``. Production
    frames are declared by the feature runners in
    ``features.build.build_features``.

    Args:
        df: The DataFrame to describe.
        target_col: Name of the target column.
        families: ``{feature column: registered feature family}`` for every
            column that is not an identifier, the target or a meta column.
        timestamp_col: Name of the timestamp identifier column.
        meta_cols: Column names to declare as ``META`` when present.
        alignments: Optional ``{feature column: alignment}``; other features
            get :func:`default_alignment` of their family.

    Returns:
        A :class:`FeatureSchema` covering exactly ``df.columns``.

    Raises:
        ValueError: If a feature column has no family in ``families`` (or
            its family is not a registered feature family).
    """
    columns: dict[str, ColumnSpec] = {}
    columns[timestamp_col] = ColumnSpec(
        name=timestamp_col,
        role=ColumnRole.IDENTIFIER,
        family="base",
        dtype="datetime64[ns, UTC]",
    )
    for key, dtype in _KEY_COLUMNS.items():
        if key in df.columns:
            columns[key] = ColumnSpec(
                name=key, role=ColumnRole.IDENTIFIER, family="base", dtype=dtype
            )
    columns[target_col] = ColumnSpec(
        name=target_col, role=ColumnRole.TARGET, family="target", dtype="float64"
    )
    for col in meta_cols:
        if col in df.columns:
            columns[col] = ColumnSpec(
                name=col, role=ColumnRole.META, family="meta", dtype="bool"
            )
    unmapped = [c for c in df.columns if c not in columns and c not in families]
    if unmapped:
        raise ValueError(
            f"schema_from_dataframe: no family given for feature column(s) "
            f"{unmapped}"
        )
    explicit = dict(alignments or {})
    for col in df.columns:
        if col not in columns:
            family = families[col]
            columns[col] = ColumnSpec(
                name=col,
                role=ColumnRole.FEATURE,
                family=family,
                alignment=explicit.get(col, default_alignment(family)),
            )
    return FeatureSchema(columns=columns)


def load_schema_or_none(path: str | Path) -> FeatureSchema | None:
    """Load a schema file, returning ``None`` (with a WARNING) on failure.

    Graceful-read helper for consumers that can operate without the
    schema (e.g. parquets written without a sidecar): a missing or
    malformed file must never crash the caller.

    Args:
        path: Candidate ``features_schema.json`` path.

    Returns:
        The loaded :class:`FeatureSchema`, or ``None`` if the file is
        missing or invalid.
    """
    path_obj = Path(path)
    if not path_obj.exists():
        return None
    try:
        return FeatureSchema.from_file(path_obj)
    except (ValueError, json.JSONDecodeError) as exc:
        logger.warning(
            "Feature schema file %s is invalid (%s) — ignoring it",
            path_obj,
            exc,
        )
        return None
