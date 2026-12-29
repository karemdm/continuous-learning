"""The answer models of the measure of versions split by group."""

from typing import Any

from pydantic import BaseModel, ConfigDict


class SizesOut(BaseModel):
    """The cut-offs of the grouping by size, as a share of the image."""

    names: list[str]
    small_below: float
    large_from: float


class GroupRowOut(BaseModel):
    """One group of a measure: its counts and status; the metric of the version is an extra key.

    The metric is ``macro_f1``, ``map50``, ``mask_map50`` or ``auroc`` and only a measured group has it.
    """

    model_config = ConfigDict(extra="allow")

    group: str | None
    n: int
    images: int
    status: str
    much_worse: bool = False
    one_side: bool | None = None
    vs_normal: bool | None = None
    reason: str | None = None
    value_of: str | None = None
    rest: Any = None
    errors: int | None = None
    error_ids: list[str] | None = None


class GroupsOut(BaseModel):
    """Answer of ``GET .../models/{n}/groups``: the measure of a version by group."""

    model: int
    by: str
    metric: str
    unit: str
    measured: int
    similar_to_example: int
    floor: int
    resamples: int
    seed: int
    groups: list[GroupRowOut]
    same_as_classes: bool = False
    sizes: SizesOut | None = None


class CompareRowOut(BaseModel):
    """One group of a comparison: its counts, its status and, when both versions have a number, the metric."""

    group: str | None
    n: int
    images: int
    status: str
    change: str | None
    one_side: bool | None = None
    vs_normal: bool | None = None
    reason: str | None = None
    a: dict[str, Any] | None = None
    b: dict[str, Any] | None = None
    difference: dict[str, Any] | None = None
    blocked: Any = None
    discordant: Any = None
    value_of: str | None = None


class CompareGroupsOut(BaseModel):
    """Answer of ``GET .../models/compare/groups``: two versions compared by group."""

    a: int
    b: int
    by: str
    metric: str
    unit: str
    measured: int
    similar_to_example: int
    floor: int
    resamples: int
    seed: int
    groups: list[CompareRowOut]
    sizes: SizesOut | None = None
