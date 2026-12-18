"""The source of a segmentation family that derives its masks from the boxes of a detection version.

A family with ``approach: derived`` and ``needs.source: detection`` (``ins-derived-boxsam``) trains no
network: it
reads the boxes the current detection version of the project answered (``answers.json``) and turns each into a
mask. This module finds that version, maps the classes of the detection type to the classes of the
segmentation
type by name, writes the boxes for the worker and says whether a version made from it is out of date (a newer
detection version became current). The card of the version keeps the pointer (``source``): the detection
version,
its family and variant, and its licences, which the derived version inherits. NumPy-free.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from continuous_learning.core.errors_ml import DetectionClassesMissing, DetectionVersionMissing
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.catalog.families import Family
from continuous_learning.ml.versions.models import version_card
from continuous_learning.ml.versions.versions import read_answers, read_current
from continuous_learning.projects.project_models import DETECTION, Project, name_key

SOURCE_NEEDS = "source"
BOXES_FILE = "source.boxes.json"

__all__ = [
    "BOXES_FILE",
    "Source",
    "coverage",
    "derives",
    "is_stale",
    "read_source",
    "source_ready",
    "write_boxes",
]


@dataclass(frozen=True)
class Source:
    """The detection version a derived version reads.

    Attributes:
        number: the detection version.
        family: its family id.
        variant: its variant id.
        licences: its licences (the derived version inherits them).
        research_only: True when the detection family is for research only.
        classes: detection class id to the segmentation class id of the same name.
        answers: image id to the answer of the detection version (``boxes`` with ``class``, ``bbox``,
        ``score``).
    """

    number: int
    family: str
    variant: str
    licences: list[str]
    research_only: bool
    classes: dict[str, str]
    answers: dict[str, JsonObject]

    def pointer(self) -> JsonObject:
        """Describe the source for the card of the derived version.

        Returns:
            ``{type, version, family, variant, licences, research_only}``.
        """
        return {
            "type": DETECTION,
            "version": self.number,
            "family": self.family,
            "variant": self.variant,
            "licences": self.licences,
            "research_only": self.research_only,
        }


def derives(family: Family) -> bool:
    """Tell whether a family reads the boxes of a detection version instead of learning from masks.

    Args:
        family: the family.

    Returns:
        True when its ``approach`` is ``derived`` and its ``needs.source`` is ``detection``.
    """
    return family.approach == "derived" and family.needs.get(SOURCE_NEEDS) == DETECTION


def class_map(project: Project, annotation_type: str, detector_classes: Sequence[str]) -> dict[str, str]:
    """Map the classes of the detection type to those of the segmentation type by name.

    Args:
        project: the project.
        annotation_type: the segmentation type.
        detector_classes: the class ids the detection version learned.

    Returns:
        Detection class id to the segmentation class id with the same name (case and accents ignored); a class
        without a counterpart is left out.
    """
    wanted = {name_key(item.name): item.id for item in project.classes_of(annotation_type)}
    found: dict[str, str] = {}
    for item in project.classes_of(DETECTION):
        if item.id in detector_classes and name_key(item.name) in wanted:
            found[item.id] = wanted[name_key(item.name)]
    return found


def source_ready(images: Images, project_id: str) -> bool:
    """Tell whether the project has a current detection version.

    Args:
        images: the image store.
        project_id: the project.

    Returns:
        True when the project has a detection type with a current version.
    """
    project = images.projects.get(project_id)
    if DETECTION not in project.types:
        return False
    return read_current(images.projects.path_of(project_id), DETECTION) is not None


def read_source(images: Images, project_id: str, annotation_type: str, number: int | None = None) -> Source:
    """Read the detection version a derived version works from.

    Args:
        images: the image store.
        project_id: the project.
        annotation_type: the segmentation type.
        number: a detection version (a version already made keeps its own); None takes the current one.

    Returns:
        The source.

    Raises:
        DetectionVersionMissing: if the project has no detection type or no current detection version.
        ModelNotFound: if the version asked does not exist any more.
        DetectionClassesMissing: if no class of the segmentation type has a class of the same name there.
    """
    project = images.projects.get(project_id)
    project_dir = images.projects.path_of(project_id)
    found = read_current(project_dir, DETECTION) if DETECTION in project.types else None
    chosen = found if number is None else number
    if chosen is None:
        raise DetectionVersionMissing()
    card = version_card(project_dir, DETECTION, chosen)
    classes = class_map(project, annotation_type, [str(name) for name in card.get("classes", [])])
    if not classes:
        raise DetectionClassesMissing(chosen)
    return Source(
        chosen,
        str(card.get("family", "")),
        str(card.get("variant", "")),
        [str(name) for name in card.get("licences", [])],
        bool(card.get("research_only")),
        classes,
        read_answers(project_dir, chosen) or {},
    )


def coverage(images: Images, labels: Labels, project_id: str, annotation_type: str) -> JsonObject | None:
    """Count the images kept to measure a segmentation type that a derived version could be measured on.

    A derived version turns into masks only the boxes the detection version answered. That version answers
    nothing on the images it learned from, so a segmentation image kept to measure that teaches the detection
    type gets no mask. Running the detection version on its own examples would measure it on what it learned,
    so those images are left out and the person is told before learning.

    Args:
        images: the image store.
        labels: the label store.
        project_id: the project.
        annotation_type: the segmentation type.

    Returns:
        ``{model, reference, answered}``: the current detection version, the images kept to measure the type
        and how many of them that version answered; None without a current detection version that shares a
        class with the type.
    """
    if not source_ready(images, project_id):
        return None
    try:
        source = read_source(images, project_id, annotation_type)
    except (DetectionVersionMissing, DetectionClassesMissing):
        return None
    reference = labels.reference_ids(project_id, annotation_type)
    return {
        "model": source.number,
        "reference": len(reference),
        "answered": len(reference & source.answers.keys()),
    }


def boxes_of(source: Source) -> dict[str, list[JsonObject]]:
    """Give the boxes of every image the detection version answered, with the segmentation class ids.

    Args:
        source: the detection version.

    Returns:
        Image id to ``[{class, bbox, score}]``; a box of a class without a counterpart is left out.
    """
    found: dict[str, list[JsonObject]] = {}
    for image_id, answer in source.answers.items():
        found[image_id] = [
            {"class": source.classes[str(item["class"])], "bbox": item["bbox"], "score": item["score"]}
            for item in answer.get("boxes", [])
            if str(item["class"]) in source.classes
        ]
    return found


def write_boxes(path: Path, source: Source) -> None:
    """Write the boxes of the source for the worker.

    Args:
        path: the file (``inputs.boxes``); its folder is created.
        source: the detection version.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(boxes_of(source), separators=(",", ":")), encoding="utf-8")


def is_stale(project_dir: Path, card: JsonObject, has_detection: bool) -> bool:
    """Tell whether a derived version reads a detection version that is no longer the current one.

    Args:
        project_dir: the project folder.
        card: the card of the segmentation version.
        has_detection: whether the project still has a detection type.

    Returns:
        True when the card derives its masks from a detection version and the current detection version is
        another (or none); False for a card with no such source, such as a version of boxes derived from
        regions (``detection/derived.stale`` checks that direction).
    """
    source = card.get("source")
    if not isinstance(source, dict) or source.get("type") != DETECTION:
        return False
    current = read_current(project_dir, DETECTION) if has_detection else None
    return current != source.get("version")
