"""The source of a family that derives boxes from the region maps of another model (``det-derived-regions``).

A family with ``approach: derived`` learns nothing: it runs a version of a region family (``produces:
region_probs``, ``sem-*``) of the same project on the images and turns the connected components of its maps
into boxes (docs/models/detection.md). This module chooses and describes that **source**:

- the version is the current one of the segmentation type, or else its newest version of a region family;
- a class of the boxes is derived from the region class of the same name (ignoring case); a class with no
  namesake gets no box;
- the version of a derived family records the source (``card["source"]``: type, version, family, variant and
  the class map) and inherits its licences; it is *stale* when the segmentation type has a newer source
  version than the one it recorded (``stale``). Nothing is promoted by that: the person decides.

NumPy-free and torch-free: only the catalogue, the cards and the project are read.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from continuous_learning.core.errors_ml import DerivedSourceMissing, FamilyNotFound, ModelNotFound
from continuous_learning.core.storage import JsonObject
from continuous_learning.ml.components import Component, Components, Variant, variant_parts
from continuous_learning.ml.devices import Probe
from continuous_learning.ml.families import Families, Family, check_ready
from continuous_learning.ml.finetune import version_card
from continuous_learning.ml.models import list_cards, version_dir
from continuous_learning.ml.versions import read_current
from continuous_learning.projects.project_models import SEGMENTATION, Project

DERIVED = "derived"  # the approach of a family computed from the output of another functionality
SOURCE_TYPE = SEGMENTATION  # the annotation type whose versions give the region maps
REGION_OUTPUT = "region_probs"
BOXES = "boxes"

NO_VERSION = "no_version"
NO_COMMON_CLASS = "no_common_class"
SOURCE_DELETED = "source_deleted"


@dataclass(frozen=True)
class Source:
    """A version of a region family that a derived family reads the maps of.

    Attributes:
        number: the version of the source.
        card: its card.
        family: its family.
        variant: its variant of the manifest.
        params: its resolved parameters.
        classes: its class ids, in the order of its planes.
        class_map: the class id of the boxes to the class id of the regions it is derived from.
        parts: the networks of its variant.
        weights: the file of its artefact, in the folder of the version.
    """

    number: int
    card: JsonObject
    family: Family
    variant: dict[str, Any]
    params: dict[str, Any]
    classes: list[str]
    class_map: dict[str, str]
    parts: tuple[tuple[Component, Variant], ...]
    weights: Path

    def describe(self) -> JsonObject:
        """Describe the source for the card of a version.

        Returns:
            ``{type, model, family, variant, class_map}``: enough to find it again.
        """
        return {
            "type": SOURCE_TYPE,
            "model": self.number,
            "family": self.family.id,
            "variant": str(self.variant["id"]),
            "class_map": dict(self.class_map),
        }


def is_derived(family: Family) -> bool:
    """Tell whether a family derives its boxes from the maps of another model.

    Args:
        family: the family.

    Returns:
        True for ``approach: derived`` with boxes as output.
    """
    return family.approach == DERIVED and BOXES in family.produces


def class_map(project: Project, box_type: str) -> dict[str, str]:
    """Pair the classes of the boxes with the region classes of the same name.

    Args:
        project: the project.
        box_type: the annotation type of boxes.

    Returns:
        Class id of the boxes to class id of the regions (names compared ignoring case).
    """
    regions = {item.name.casefold(): item.id for item in project.classes_of(SOURCE_TYPE)}
    return {
        item.id: regions[item.name.casefold()]
        for item in project.classes_of(box_type)
        if item.name.casefold() in regions
    }


def latest_region_version(project_dir: Path, families: Families) -> int | None:
    """Pick the version the maps are taken from: the current one, else the newest of a region family.

    Args:
        project_dir: the project folder.
        families: the family catalogue.

    Returns:
        The number, or None when the segmentation type has no usable version.
    """
    current = read_current(project_dir, SOURCE_TYPE)
    cards = {int(card["number"]): card for card in list_cards(project_dir, SOURCE_TYPE)}
    if current is not None and current in cards and usable(cards[current], families):
        return current
    ordered = [number for number in sorted(cards, reverse=True) if usable(cards[number], families)]
    return ordered[0] if ordered else None


def usable(card: Mapping[str, Any], families: Families) -> bool:
    """Tell whether a card is a version of a region family that can still predict.

    Args:
        card: the card of a version of the segmentation type.
        families: the family catalogue.

    Returns:
        True when its family is in the catalogue, produces region maps and the version kept an artefact.
    """
    try:
        family = families.get(str(card.get("family")))
    except FamilyNotFound:  # a family that left the catalogue is simply not usable
        return False
    return REGION_OUTPUT in family.produces and bool(card.get("artefact", {}).get("files"))


def open_source(
    project: Project,
    project_dir: Path,
    families: Families,
    components: Components,
    box_type: str,
    probe: Probe,
    device: str,
    number: int | None,
    mapped: Mapping[str, str] | None = None,
) -> Source:
    """Read a source version and check it can run on the device.

    Args:
        project: the project.
        project_dir: the project folder.
        families: the family catalogue.
        components: the component catalogue.
        box_type: the annotation type of boxes.
        probe: the device probe answer.
        device: the resolved device id.
        number: the source version, or None for the one ``latest_region_version`` picks.
        mapped: the class map to keep (a version being predicted again); None works it out from the names.

    Returns:
        The source.

    Raises:
        DerivedSourceMissing: if the project has no usable region version, it was deleted or no class of the
            boxes shares a name with a region class.
        FamilyNotInstalled: if the source family lacks a module.
        FamilyDeviceNotSupported: if the source family does not run on the device.
        WeightsConsentRequired: if the networks of the source are not downloaded.
    """
    found = latest_region_version(project_dir, families) if number is None else number
    if found is None:
        raise DerivedSourceMissing(NO_VERSION)
    try:
        card = version_card(project_dir, SOURCE_TYPE, found)
    except ModelNotFound as error:
        raise DerivedSourceMissing(SOURCE_DELETED) from error
    if not usable(card, families):
        raise DerivedSourceMissing(SOURCE_DELETED)
    family = families.get(str(card["family"]))
    classes_of = dict(mapped) if mapped is not None else class_map(project, box_type)
    if not classes_of:
        raise DerivedSourceMissing(NO_COMMON_CLASS)
    check_ready(family, probe, device)
    variant = next(
        (item for item in family.variants if item["id"] == card["variant"]), {"id": card["variant"]}
    )
    parts = variant_parts(components, variant) if family.components else ()
    return Source(
        found,
        card,
        family,
        variant,
        dict(card["params"]),
        [str(name) for name in card["classes"]],
        classes_of,
        parts,
        version_dir(project_dir, found) / str(card["artefact"]["files"][0]),
    )


def stale(project_dir: Path, families: Families, card: Mapping[str, Any]) -> bool:
    """Tell whether a derived version no longer follows its source.

    Args:
        project_dir: the project folder.
        families: the family catalogue.
        card: the card of a version of boxes.

    Returns:
        True when the card records a source and the segmentation type has since a different source version
        (a newer one, or none); False for a card with no source.
    """
    source = card.get("source")
    if not isinstance(source, dict):
        return False
    return latest_region_version(project_dir, families) != source.get("model")


def availability(project: Project, project_dir: Path, families: Families, box_type: str) -> JsonObject:
    """Say whether a family that derives boxes can be offered now, for the picker.

    Args:
        project: the project.
        project_dir: the project folder.
        families: the family catalogue.
        box_type: the annotation type of boxes.

    Returns:
        ``{available, reason, model}``: ``available`` is true when there is a region version and a class of
        the boxes that has a namesake among its classes; otherwise ``reason`` is ``no_version`` or
        ``no_common_class``. ``model`` is the version that would be followed (None without one).
    """
    number = latest_region_version(project_dir, families)
    if number is None:
        return {"available": False, "reason": NO_VERSION, "model": None}
    if not class_map(project, box_type):
        return {"available": False, "reason": NO_COMMON_CLASS, "model": number}
    return {"available": True, "reason": None, "model": number}
