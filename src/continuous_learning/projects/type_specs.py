"""What each annotation type is and can do: the traits the interface and the server branch on.

One row per kind of :data:`~continuous_learning.projects.project_models.KNOWN_TYPES`: the shape of its label
(a class per image, a set of boxes, or a set of polygons and masks), whether it works with segmentation masks
(the shapes of segmentation, the defect masks of anomaly), and how a model of it is made (``learn``: a model
learns from the labelled examples; ``train``: a detector or a segmenter is trained).
"""

from dataclasses import dataclass
from typing import Literal

from continuous_learning.projects.project_models import ANOMALY, CLASSIFICATION, DETECTION, SEGMENTATION

LabelKind = Literal["class", "boxes", "shapes"]
TrainKind = Literal["learn", "train"]


@dataclass(frozen=True)
class TypeSpec:
    """The traits of one kind of annotation type.

    Attributes:
        label: ``class`` (a class per image), ``boxes`` (a set of boxes) or ``shapes`` (polygons and masks).
        masks: True when the type works with segmentation masks.
        trains: ``learn`` when a model learns from the labelled examples, ``train`` when it is trained.
        trainer: the family a training of the type uses when the request names none; empty for the
            classifier every other type trains.
    """

    label: LabelKind
    masks: bool
    trains: TrainKind
    trainer: str = ""


TYPE_SPECS: dict[str, TypeSpec] = {
    CLASSIFICATION: TypeSpec(label="class", masks=False, trains="learn"),
    DETECTION: TypeSpec(label="boxes", masks=False, trains="train", trainer="det-matching-ntt"),
    SEGMENTATION: TypeSpec(label="shapes", masks=True, trains="train", trainer="ins-matching-ntt"),
    ANOMALY: TypeSpec(label="class", masks=True, trains="learn"),
}

# The traits of a type this version does not know (a workspace written by a newer version): the interface
# shows it as unavailable, so it gets the plainest traits.
UNKNOWN_SPEC = TypeSpec(label="class", masks=False, trains="train")


def type_spec(annotation_type: str) -> TypeSpec:
    """Give the traits of an annotation type.

    Args:
        annotation_type: the annotation type id.

    Returns:
        Its traits; :data:`UNKNOWN_SPEC` for a type this version does not know.
    """
    return TYPE_SPECS.get(annotation_type, UNKNOWN_SPEC)


def types_with_label(label: LabelKind) -> frozenset[str]:
    """List the known annotation types whose label has a shape.

    Args:
        label: ``class``, ``boxes`` or ``shapes``.

    Returns:
        The annotation type ids.
    """
    return frozenset(kind for kind, spec in TYPE_SPECS.items() if spec.label == label)
