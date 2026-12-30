"""Summaries of the labels: bulk and import reports, counts, and the role of an image in the evaluation."""

from collections import Counter
from collections.abc import Collection, Iterable
from dataclasses import dataclass, field

from continuous_learning.core.errors import Params
from continuous_learning.labeling.classes.constants import (
    ROLE_IN_PROGRESS,
    ROLE_MEASURE,
    ROLE_TAUGHT,
    ROLE_UNLABELED,
    Role,
)
from continuous_learning.labeling.classes.filters import teaches
from continuous_learning.labeling.classes.label_index import (
    BOX_REFERENCE,
    LabelEntry,
)
from continuous_learning.labeling.classes.review import (
    has_suggestion,
)
from continuous_learning.projects.image_records import ID_PATTERN


@dataclass(frozen=True)
class BulkFailure:
    """One image of a bulk label that could not be written.

    Attributes:
        image_id: the image id.
        code: the error code of the reason.
        params: the values for the text of that code.
    """

    image_id: str
    code: str
    params: Params = field(default_factory=dict)


@dataclass(frozen=True)
class BulkReport:
    """The result of labelling a selection: each image is its own write, so some can fail alone.

    Attributes:
        updated: the ids that were labelled, in the order asked.
        failed: the ids that were not, with the reason.
        boxes: the boxes that moved into labels (promoting the reference of boxes) or the objects that took
            another class (moving a class); 0 otherwise.
    """

    updated: tuple[str, ...]
    failed: tuple[BulkFailure, ...]
    boxes: int = 0


@dataclass(frozen=True)
class ImportedLabel:
    """What an imported class did to the label of one image.

    Attributes:
        outcome: ``set`` (no class before), ``replaced`` (another class was replaced), ``kept`` (another class
            was left as it was) or ``same`` (it already had the class).
        previous: the class id the image had before; None for ``set``.
    """

    outcome: str
    previous: str | None = None


@dataclass(frozen=True)
class ClassImport:
    """The class an imported dataset gives one image.

    Attributes:
        image_id: the image id.
        class_id: the class; not read when ``classes`` is given.
        classes: in a project with several classes per image, every class of the image (empty for "none of
            these"), set as a whole; None for one class.
    """

    image_id: str
    class_id: str
    classes: tuple[str, ...] | None = None


@dataclass(frozen=True)
class ObjectImport[T]:
    """The objects (boxes, or polygons and masks) an imported dataset gives one image.

    Attributes:
        image_id: the image id.
        objects: the objects (new ones: no id), in display order.
        complete: True when the dataset says every object of the image is drawn.
    """

    image_id: str
    objects: tuple[T, ...]
    complete: bool


@dataclass(frozen=True)
class ImportedBoxes:
    """What imported boxes did to the label (or the reference) of one image.

    Attributes:
        outcome: ``set`` (the image had no label), ``replaced`` (its boxes were replaced), ``kept`` (it had
            other boxes and they stay) or ``same`` (it already had these boxes).
        previous: how many boxes the image had before.
        boxes: how many boxes the import brought.
    """

    outcome: str
    previous: int
    boxes: int


@dataclass(frozen=True)
class ReferenceSummary:
    """Counts of the reference labels of a project (what measures the model).

    Attributes:
        total: images that have a reference and that no person labelled (the evaluation set).
        per_class: those images per reference class id, every class of the annotation type included.
        seen: images that left the evaluation because a person labelled them.
        paired: seen images that still have a class of a person, so the pair can be compared.
        agree: pairs where the person's class is the reference's.
    """

    total: int
    per_class: dict[str, int]
    seen: int
    paired: int
    agree: int


@dataclass(frozen=True)
class LabelSummary:
    """Counts of the labels of a project (what the Label area shows).

    Attributes:
        annotation_type: the annotation type counted.
        total_images: images of the project.
        labeled: images with a label in the annotation type (a class, or objects) and no suggestion
            waiting for an answer (an image with a drawn box and a suggested box nobody answered waits).
        unlabeled: ``total_images - labeled`` (an image with a damaged label file counts here).
        per_class: images per class id, every class of the annotation type included (0 when none); for an
            annotation type of boxes, the images with at least one box of the class.
        reference: the reference labels (the evaluation set and what left it).
        damaged: ids of images whose label file cannot be read.
        boxes_per_class: boxes per class id, every class included (0 for an annotation type without boxes).
        complete: images marked complete (every object drawn).
        teaching_per_class: images that teach each class id, every class included: what learning uses, so a
            bulk-accepted label and an object nobody chose as an example are left out (the goal counts it).
    """

    annotation_type: str
    total_images: int
    labeled: int
    unlabeled: int
    per_class: dict[str, int]
    reference: ReferenceSummary
    damaged: tuple[str, ...]
    boxes_per_class: dict[str, int] = field(default_factory=dict)
    complete: int = 0
    teaching_per_class: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class LabelCounts:
    """What the labels of some images hold, summed over the annotation types of the project.

    Attributes:
        labels: labels with a class or objects (a person's, or accepted from a suggestion).
        references: reference labels kept to measure the model.
        suggestions: suggestions a model made and nobody answered yet.
    """

    labels: int
    references: int
    suggestions: int


def is_image_id(text: str) -> bool:
    """Tell whether a text has the shape of an image id (a label file is never opened for another text).

    Args:
        text: the text.

    Returns:
        True for 16 lower-case hex digits.
    """
    return ID_PATTERN.fullmatch(text) is not None


def is_labeled(entry: LabelEntry | None) -> bool:
    """Tell whether an entry has a label (a class, or the ``complete`` mark).

    Args:
        entry: the entry of the index, or None for an image without a label file.

    Returns:
        True when there is a class or the image is marked complete.
    """
    return entry is not None and entry.labeled


def is_settled(entry: LabelEntry | None) -> bool:
    """Tell whether an entry has a label and no suggestion left to answer (the "Labeled" bucket).

    Args:
        entry: the entry of the index, or None for an image without a label file.

    Returns:
        True when there is a class or an object and no suggested box still waits for an answer.
    """
    return is_labeled(entry) and not has_suggestion(entry)


def role_of(entry: LabelEntry | None) -> Role:
    """Tell what an image is for: the one rule every screen and report reads the role of an image with.

    Args:
        entry: the entry of the index, or None for an image without a label file.

    Returns:
        ``taught`` when learning learns from it (``teaches``, the rule of learning), ``measure`` when it has a
        reference no person has seen (it is kept to measure), ``in_progress`` when it holds work that does not
        teach (a bulk-accepted label, or objects nobody marked complete), else ``unlabeled``.
    """
    if entry is None:
        return ROLE_UNLABELED
    if teaches(entry):
        return ROLE_TAUGHT
    if entry.in_evaluation:
        return ROLE_MEASURE
    return ROLE_IN_PROGRESS if entry.started else ROLE_UNLABELED


def reference_summary(entries: Collection[LabelEntry], class_ids: Iterable[str]) -> ReferenceSummary:
    """Count the references of some entries.

    Args:
        entries: the entries of the images of the project.
        class_ids: the class ids of the annotation type (each gets a count, 0 when none).

    Returns:
        The evaluation set, the images that left it and the agreement of the pairs. When the references hold
        objects (boxes, polygons, masks), ``per_class`` counts the images of the evaluation with an object of
        each class, from the index.
    """
    evaluation = [entry for entry in entries if entry.in_evaluation]
    per_class: Counter[str] = Counter()
    if any(entry.reference == BOX_REFERENCE for entry in entries):
        for entry in evaluation:
            if entry.reference == BOX_REFERENCE:
                per_class.update(entry.reference_classes)  # each class once per image
    else:
        per_class.update(entry.reference for entry in evaluation if entry.reference is not None)
    pairs = [entry for entry in entries if entry.reference is not None and entry.seen]
    paired = [entry for entry in pairs if entry.class_id is not None]
    return ReferenceSummary(
        total=len(evaluation),
        per_class={class_id: per_class.get(class_id, 0) for class_id in class_ids},
        seen=len(pairs),
        paired=len(paired),
        agree=sum(1 for entry in paired if entry.class_id == entry.reference),
    )
