"""The family a learning from examples runs for and the backbone component it embeds with."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from continuous_learning.core.errors_ml import FamilyNotMemory
from continuous_learning.ml.catalog.families import Families, Family

MEMORY = "memory"
CLASSIFICATION_FUNCTIONALITY = "classification"


@dataclass(frozen=True)
class MemoryFamily:
    """The family a learning runs for and the backbone component it embeds with.

    Attributes:
        id: the family id (``cls-memory-siglip2``).
        version: its ``family_version``.
        component: the component id of its backbone.
        variant: the variant of that component a variant of the family names (``convnext-t`` of
            ``cls-memory-timm`` is ``tiny`` of ``convnext``), the variant asked for when the family names
            none, or None for the default of the device.
        licence: the licence block of the manifest of the family, which the card of a version records (left
            out of the comparison: it says nothing about which learning runs).
    """

    id: str
    version: int
    component: str
    variant: str | None = None
    licence: Mapping[str, Any] = field(default_factory=dict, compare=False)


def memory_family(
    families: Families, family_id: str, component_id: str | None = None, variant_id: str | None = None
) -> MemoryFamily:
    """Resolve the family of a learning, its backbone and the variant of the backbone.

    A family with several backbones (``cls-memory-timm``: ConvNeXt or EfficientNet) names the component of
    each of its variants (``component_variant``); a variant of the family then chooses the backbone.

    Args:
        families: the family catalogue.
        family_id: the family asked for.
        component_id: a component that replaces the backbone of the family (tests and advanced use), or None
            for the backbone of the variant, else the first component of the family.
        variant_id: a variant of the family or of its component, or None for the default of the device.

    Returns:
        The family id, its version, the component to embed with and its variant.

    Raises:
        FamilyNotFound: if the family does not exist.
        FamilyNotMemory: if it is not a ``memory`` classification family with a backbone.
    """
    family: Family = families.get(family_id)
    if (
        family.approach != MEMORY
        or family.functionality != CLASSIFICATION_FUNCTIONALITY
        or not family.components
    ):
        raise FamilyNotMemory(family.id)
    if component_id is None:
        named = next((item for item in family.variants if item["id"] == variant_id), {})
        component, _, variant = str(named.get("component_variant", "")).partition(":")
        if component and variant:
            return MemoryFamily(family.id, family.version, component, variant, family.licence)
    return MemoryFamily(
        family.id, family.version, component_id or family.components[0], variant_id, family.licence
    )
