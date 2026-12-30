"""The request and answer models of learning: its options, its state and the versions of a project."""

from typing import Any, Literal

from pydantic import BaseModel

from continuous_learning.ml.envs.devices import AUTO
from continuous_learning.ml.learning.learn import FAMILY_ID
from continuous_learning.web.api.models.auto_learn_state import AutoOut
from continuous_learning.web.api.projects.projects_api import Strict

HeadName = Literal["auto", "prototype", "ridge", "knn"]


class LearnIn(Strict):
    """Body of ``POST .../learn``; everything has a default.

    ``consent`` must be true when the weights are not downloaded yet and some images must be embedded:
    the answer is then 409 ``weights_consent_required`` with the size (``mb``) and the licence to show
    first.
    ``no_orientation`` is for images that have no up (textures, parts, microscopy): the embedding of each
    image is the mean over its ``symmetries`` (4 rotations, or 8 with the mirror images); the two variants
    are cached side by side.
    ``family`` is the ``memory`` classification family (``cls-memory-dinov2`` by default,
    ``cls-memory-siglip2`` or ``cls-memory-timm``); ``variant`` is a variant of the family, which names
    its backbone (``convnext-t`` or ``efficientnet-b0``), or of the backbone; without a variant the backbone
    is the first component of the family, unless ``component`` names another one.
    ``params`` are the parameters of an anomaly family the person changed (``steps``, ``coreset_ratio``,
    ``shots``...); they are checked against its schema, and ``size`` is the ``resolution`` among them.
    ``again`` learns even when no label changed since the newest version of the same family and head (409
    ``nothing_new`` otherwise, so a click never adds a copy by mistake).
    """

    consent: bool = False
    family: str = FAMILY_ID
    component: str | None = None
    variant: str | None = None
    device: str = AUTO
    size: int | None = None
    params: dict[str, Any] | None = None
    head: HeadName = "auto"
    no_orientation: bool = False
    symmetries: Literal[4, 8] = 4
    again: bool = False


class LearnStateOut(BaseModel):
    """What a type can do now: whether it can learn, and how many examples came after its last model."""

    support: int
    per_class: dict[str, int]
    classes_ready: int
    can_learn: bool
    latest: int | None
    new_since_last: int
    unit: str
    min_classes: int
    reason: str | None = None
    needed: int | None = None
    detection_ready: bool = False
    class_names: dict[str, str] = {}
    min_per_class: int = 1
    advice: dict[str, Any] | None = None
    auto: AutoOut | None = None
    derived: dict[str, Any] | None = None
    default_family: str | None = None


class ModelsOut(BaseModel):
    """Answer of ``GET .../models``: the cards, newest first, the state of the type and the current version.

    ``current`` is the number of the version a person made current, or None while none was (then the newest
    version is the one that writes the suggestions). ``suggesting`` is the version the suggestions on the
    images come from (``versions.suggesting_version``), or None when they come from none.
    """

    models: list[dict[str, Any]]
    state: LearnStateOut
    current: int | None = None
    suggesting: int | None = None


class TopOut(BaseModel):
    """One of the best classes of a suggestion (``score`` is null on an image kept to measure)."""

    class_id: str
    score: float | None


class NearOut(BaseModel):
    """A labelled example that looks like the image."""

    image_id: str
    class_id: str
    similarity: float
