"""The source of a family that derives boxes from the maps of another model (``det-derived-regions``).

A family with ``approach: derived`` learns nothing: it runs a version of a region family (``produces:
region_probs``, ``sem-*``) or of an anomaly family (``produces: anomaly_maps``, ``ano-*``) of the same
project on the images and turns the connected components of its maps into boxes (docs/models/detection.md).
This module chooses and describes that **source**:

- the version is the current one of the segmentation type, or else its newest version of a region family; when
  there is none (or the parameter ``source`` says ``anomaly``) it is the current version of the anomaly
  type, or else its newest one with a threshold; the map of an anomaly version is put on the scale of its
  score map, where 0.5 is its threshold, so the same region threshold works for both;
- a class of the boxes is derived from the region class of the same name (ignoring case), or, for an anomaly
  source, from the defect class of the same name (the reserved class Normal is never a source); a class with
  no namesake gets no box;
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
from continuous_learning.ml.catalog.component_types import Component, Variant
from continuous_learning.ml.catalog.components import Components, variant_parts
from continuous_learning.ml.catalog.families import Families, Family, check_ready
from continuous_learning.ml.envs.devices import Probe
from continuous_learning.ml.versions.models import list_cards, version_card, version_dir
from continuous_learning.ml.versions.versions import read_current
from continuous_learning.projects.project_models import ANOMALY, SEGMENTATION, Project

DERIVED = "derived"  # the approach of a family computed from the output of another functionality
SOURCE_TYPE = SEGMENTATION  # the annotation type whose versions give the region maps
REGION_OUTPUT = "region_probs"
ANOMALY_OUTPUT = "anomaly_maps"
ABNORMAL = "abnormal"  # the one plane of an anomaly source
AUTO = "auto"  # the ``source`` parameter: regions when there is a usable version, else anomaly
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
        kind: the annotation type of the source (``segmentation`` or ``anomaly``).
        scale: ``(median, threshold)`` of an anomaly source: the scale its maps are put on (None for regions).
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
    kind: str = SOURCE_TYPE
    scale: tuple[float, float] | None = None

    def describe(self) -> JsonObject:
        """Describe the source for the card of a version.

        Returns:
            ``{type, model, family, variant, class_map}``: enough to find it again.
        """
        return {
            "type": self.kind,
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


def class_map(project: Project, box_type: str, kind: str = SOURCE_TYPE) -> dict[str, str]:
    """Pair the classes of the boxes with the classes of the source of the same name.

    Args:
        project: the project.
        box_type: the annotation type of boxes.
        kind: the annotation type of the source (``segmentation`` or ``anomaly``).

    Returns:
        Class id of the boxes to class id of the regions (names compared ignoring case); for an anomaly source
        the value is ``ABNORMAL`` and only a defect class of the anomaly type can be the namesake.
    """
    named = {
        item.name.casefold(): (ABNORMAL if kind == ANOMALY else item.id)
        for item in project.classes_of(kind)
        if not (kind == ANOMALY and item.reserved)
    }
    return {
        item.id: named[item.name.casefold()]
        for item in project.classes_of(box_type)
        if item.name.casefold() in named
    }


def latest_region_version(project_dir: Path, families: Families, kind: str = SOURCE_TYPE) -> int | None:
    """Pick the version the maps are taken from: the current one, else the newest usable one.

    Args:
        project_dir: the project folder.
        families: the family catalogue.
        kind: the annotation type of the source (``segmentation`` or ``anomaly``).

    Returns:
        The number, or None when the type has no usable version.
    """
    current = read_current(project_dir, kind)
    cards = {int(card["number"]): card for card in list_cards(project_dir, kind)}
    if current is not None and current in cards and usable(cards[current], families):
        return current
    ordered = [number for number in sorted(cards, reverse=True) if usable(cards[number], families)]
    return ordered[0] if ordered else None


def usable(card: Mapping[str, Any], families: Families) -> bool:
    """Tell whether a card is a version of a region or an anomaly family that can still predict.

    Args:
        card: the card of a version of the segmentation or the anomaly type.
        families: the family catalogue.

    Returns:
        True when its family is in the catalogue, produces region maps (or anomaly maps, and the version has a
        threshold to put them on a scale) and the version kept an artefact.
    """
    try:
        family = families.get(str(card.get("family")))
    except FamilyNotFound:  # a family that left the catalogue is simply not usable
        return False
    if not card.get("artefact", {}).get("files"):
        return False
    if ANOMALY_OUTPUT in family.produces:
        levels = card.get("levels") or {}
        return levels.get("threshold") is not None and levels.get("median") is not None
    return REGION_OUTPUT in family.produces


def kind_of_source(project_dir: Path, families: Families, setting: str, recorded: str | None = None) -> str:
    """Choose the type the maps are taken from.

    Args:
        project_dir: the project folder.
        families: the family catalogue.
        setting: the parameter ``source``: ``auto``, ``regions`` or ``anomaly``.
        recorded: the type a version being predicted again recorded (it is followed).

    Returns:
        ``segmentation`` or ``anomaly``: what was recorded, else what was asked, else regions unless only an
        anomaly version is usable.
    """
    if recorded in (SOURCE_TYPE, ANOMALY):
        return str(recorded)
    if setting == ANOMALY:
        return ANOMALY
    if (
        setting == AUTO
        and latest_region_version(project_dir, families) is None
        and latest_region_version(project_dir, families, ANOMALY) is not None
    ):
        return ANOMALY
    return SOURCE_TYPE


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
    kind: str = SOURCE_TYPE,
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
        kind: the annotation type of the source (``kind_of_source``).

    Returns:
        The source.

    Raises:
        DerivedSourceMissing: if the project has no usable version of that type, it was deleted or no class of
            the boxes shares a name with a class of the source.
        FamilyNotInstalled: if the source family lacks a module.
        FamilyDeviceNotSupported: if the source family does not run on the device.
        WeightsConsentRequired: if the networks of the source are not downloaded.
    """
    found = latest_region_version(project_dir, families, kind) if number is None else number
    if found is None:
        raise DerivedSourceMissing(NO_VERSION)
    try:
        card = version_card(project_dir, kind, found)
    except ModelNotFound as error:
        raise DerivedSourceMissing(SOURCE_DELETED) from error
    if not usable(card, families):
        raise DerivedSourceMissing(SOURCE_DELETED)
    family = families.get(str(card["family"]))
    classes_of = dict(mapped) if mapped is not None else class_map(project, box_type, kind)
    if not classes_of:
        raise DerivedSourceMissing(NO_COMMON_CLASS)
    check_ready(family, probe, device)
    variant = next(
        (item for item in family.variants if item["id"] == card["variant"]), {"id": card["variant"]}
    )
    levels = card.get("levels") or {}
    anomaly = kind == ANOMALY
    return Source(
        found,
        card,
        family,
        variant,
        dict(card["params"]),
        [ABNORMAL] if anomaly else [str(name) for name in card["classes"]],
        classes_of,
        source_parts(components, family, variant),
        version_dir(project_dir, found) / str(card["artefact"]["files"][0]),
        kind,
        (float(levels["median"]), float(levels["threshold"])) if anomaly else None,
    )


def source_parts(
    components: Components, family: Family, variant: dict[str, Any]
) -> tuple[tuple[Component, Variant], ...]:
    """List the networks of the variant of a source family.

    Args:
        components: the component catalogue.
        family: the source family.
        variant: its variant of the manifest.

    Returns:
        The backbone of an anomaly family (its ``component_variant``) with the extra files it names, or the
        networks of a region family; empty for a family with none.
    """
    if not family.components:
        return ()
    if ANOMALY_OUTPUT not in family.produces:
        return variant_parts(components, variant)
    named, _, inner = str(variant.get("component_variant", "")).partition(":")
    component = components.get(named or family.components[0])
    parts = [(component, component.variant(inner or str(variant["id"])))]
    for name in variant.get("extra_components", []):
        extra_id, _, extra_variant = str(name).partition(":")
        extra = components.get(extra_id)
        parts.append((extra, extra.variant(extra_variant) if extra_variant else extra.default_variant("cpu")))
    return tuple(parts)


def stale(project_dir: Path, families: Families, card: Mapping[str, Any]) -> bool:
    """Tell whether a derived version no longer follows its source.

    Args:
        project_dir: the project folder.
        families: the family catalogue.
        card: the card of a version of boxes.

    Returns:
        True when the card derives its boxes from regions or anomaly maps and the type of that source has
        since a different source version (a newer one, or none); False for a card with no such source, such
        as a segmentation version derived from boxes (``segmentation/derived.is_stale`` checks that one).
    """
    source = card.get("source")
    if not isinstance(source, dict):
        return False
    kind = str(source.get("type", SOURCE_TYPE))
    if kind not in (SOURCE_TYPE, ANOMALY):
        return False
    return bool(latest_region_version(project_dir, families, kind) != source.get("model"))


def availability(project: Project, project_dir: Path, families: Families, box_type: str) -> JsonObject:
    """Say whether a family that derives boxes can be offered now, for the picker.

    Args:
        project: the project.
        project_dir: the project folder.
        families: the family catalogue.
        box_type: the annotation type of boxes.

    Returns:
        ``{available, reason, model}``: ``available`` is true when there is a region or anomaly version and a
        class of the boxes that has a namesake among its classes; otherwise ``reason`` is ``no_version`` or
        ``no_common_class``. ``model`` is the version that would be followed (None without one).
    """
    reason, found = NO_VERSION, None
    for kind in (SOURCE_TYPE, ANOMALY):
        number = latest_region_version(project_dir, families, kind)
        if number is None:
            continue
        if class_map(project, box_type, kind):
            return {"available": True, "reason": None, "model": number}
        reason, found = NO_COMMON_CLASS, found or number
    return {"available": False, "reason": reason, "model": found}
