"""Filters, checks and ranks over the labels of a project, and the support derived from them.

Also the masks a label file names, the stratum of an image when keeping images to measure, the check of
a provenance and the answer block of a label of objects.
"""

from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from functools import partial

from continuous_learning.core.errors_labels import InvalidProvenance, InvalidRequest
from continuous_learning.core.errors_projects import TypeNotAvailable
from continuous_learning.labeling.boxes.boxes import (
    BOX,
)
from continuous_learning.labeling.boxes.status import STATUSES
from continuous_learning.labeling.classes.constants import (
    ACCEPTED_BATCH,
    BOX_TYPES,
    CLASS_FILTER_MAX,
    CLASSIFIER_TYPES,
    IMAGE_CLASS_TYPES,
    LABEL_SOURCES,
    OBJECT_TYPES,
    REVIEWED_SOURCES,
    SHAPE_TYPES,
)
from continuous_learning.labeling.classes.label_index import (
    LabelEntry,
)
from continuous_learning.labeling.classes.records import LabelFile, LabelRecord
from continuous_learning.labeling.classes.reserve import NO_CLASS
from continuous_learning.labeling.classes.review import (
    shows_suggestion,
)
from continuous_learning.labeling.review import AnswerBlock
from continuous_learning.labeling.shapes.shapes import (
    SHAPE_KINDS,
    mask_paths,
)
from continuous_learning.projects.image_records import ImageRecord


def ensure_image_class_type(annotation_type: str) -> None:
    """Check that the label of an annotation type is the class of the whole image.

    Args:
        annotation_type: the annotation type id.

    Raises:
        TypeNotAvailable: if the annotation type labels something else (boxes, masks, ...).
    """
    if annotation_type not in IMAGE_CLASS_TYPES:
        raise TypeNotAvailable(annotation_type, ", ".join(sorted(IMAGE_CLASS_TYPES)))


def ensure_classifier_type(annotation_type: str) -> None:
    """Check that an annotation type is learned by a classifier of its classes.

    Args:
        annotation_type: the annotation type id.

    Raises:
        TypeNotAvailable: if it is not one (boxes, masks, anomaly, ...).
    """
    if annotation_type not in CLASSIFIER_TYPES:
        raise TypeNotAvailable(annotation_type, ", ".join(sorted(CLASSIFIER_TYPES)))


def ensure_box_type(annotation_type: str) -> None:
    """Check that the label of an annotation type is a set of boxes.

    Args:
        annotation_type: the annotation type id.

    Raises:
        TypeNotAvailable: if the annotation type labels something else (the class of the image, masks, ...).
    """
    if annotation_type not in BOX_TYPES:
        raise TypeNotAvailable(annotation_type, ", ".join(sorted(BOX_TYPES)))


def ensure_shape_type(annotation_type: str) -> None:
    """Check that the label of an annotation type is a set of polygons and masks.

    Args:
        annotation_type: the annotation type id.

    Raises:
        TypeNotAvailable: if the annotation type labels something else (the class of the image, boxes, ...).
    """
    if annotation_type not in SHAPE_TYPES:
        raise TypeNotAvailable(annotation_type, ", ".join(sorted(SHAPE_TYPES)))


def object_kinds(annotation_type: str) -> frozenset[str]:
    """Give the kinds of objects the label of an annotation type holds.

    Args:
        annotation_type: the annotation type id.

    Returns:
        ``box`` for boxes, ``polygon`` and ``mask`` for segmentation, nothing for the class of an image.
    """
    if annotation_type in BOX_TYPES:
        return frozenset({BOX})
    if annotation_type in SHAPE_TYPES:
        return SHAPE_KINDS
    return frozenset()


def file_masks(stored: LabelFile) -> set[str]:
    """Collect every mask file a label file points at (labels, suggestions, rejections and references).

    Args:
        stored: the label file.

    Returns:
        The ``png`` paths.
    """
    found: set[str] = set()
    for record in stored.records.values():
        found |= mask_paths(record.objects)
        found |= mask_paths(record.suggestions)
        found |= mask_paths(record.rejected_suggestions)
        if record.reference is not None:
            found |= mask_paths(record.reference.objects)
    return found


def has_class(entry: LabelEntry | None, class_id: str) -> bool:
    """Tell whether an image is labelled with a class: as one of its classes, or with a box of that class.

    Args:
        entry: the entry of the index, or None for an image without a label file.
        class_id: the class id.

    Returns:
        True when ``class_id`` is a class of the image or the image has a box of it.
    """
    return entry is not None and (class_id in entry.class_ids or entry.boxes_of(class_id) > 0)


def class_filter(class_id: str | Collection[str] | None) -> tuple[str, ...]:
    """Turn the class filter of a request (one id, several or none) into a tuple of ids.

    Args:
        class_id: a class id, a collection of them or None.

    Returns:
        The ids, without repeats and in order; empty when there is no class filter.

    Raises:
        InvalidRequest: if there are more than ``CLASS_FILTER_MAX`` ids (an unknown id is not an error: it
            matches no image).
    """
    if class_id is None:
        return ()
    ids = (class_id,) if isinstance(class_id, str) else tuple(dict.fromkeys(class_id))
    if len(ids) > CLASS_FILTER_MAX:
        raise InvalidRequest("class_id")
    return ids


def status_filter(status: Collection[str] | None, annotation_type: str) -> tuple[str, ...]:
    """Check the states asked for a list and give them without repeats.

    Args:
        status: the states, or None for no filter.
        annotation_type: the annotation type of the list.

    Returns:
        The states, in order; empty when there is no filter.

    Raises:
        InvalidRequest: if a state is not known, or the label of the annotation type is not a set of objects.
    """
    if status is None:
        return ()
    if annotation_type not in OBJECT_TYPES or any(item not in STATUSES for item in status):
        raise InvalidRequest("status")
    return tuple(dict.fromkeys(status))


def has_any_class(entry: LabelEntry | None, class_ids: Collection[str]) -> bool:
    """Tell whether an image is labelled with one of some classes (its class, or a box of one of them).

    Args:
        entry: the entry of the index, or None for an image without a label file.
        class_ids: the class ids; the filter is a union ("any of").

    Returns:
        True when ``has_class`` is true for at least one of them.
    """
    return any(has_class(entry, class_id) for class_id in class_ids)


def suggests_any_class(entry: LabelEntry | None, class_ids: Collection[str]) -> bool:
    """Tell whether an image nobody labelled shows a suggestion of one of some classes.

    An image kept to measure never does (its suggestion is hidden, so the class filter cannot reveal it).

    Args:
        entry: the entry of the index, or None for an image without a label file.
        class_ids: the class ids.

    Returns:
        True when the list may show the suggestion of the image and its class is one of ``class_ids``.
    """
    return entry is not None and shows_suggestion(entry) and entry.suggested in class_ids


def in_class_scope(entry: LabelEntry | None, class_ids: Collection[str]) -> bool:
    """Tell whether an image is in the scope of a class filter.

    That is: labelled with one of the classes, or shown with a suggestion of one of them.

    Args:
        entry: the entry of the index, or None for an image without a label file.
        class_ids: the class ids.

    Returns:
        True when the image is labelled with, or suggested as, one of the classes.
    """
    return has_any_class(entry, class_ids) or suggests_any_class(entry, class_ids)


def has_marks(entry: LabelEntry | None, marks: str) -> bool:
    """Tell whether an image of an annotation type of boxes is in a Data filter.

    Args:
        entry: the entry of the index, or None for an image without a label file.
        marks: ``complete`` (marked complete), ``boxes`` (at least one box) or ``empty`` (no box and not
            complete).

    Returns:
        True when the image is in the filter.
    """
    boxes = 0 if entry is None else sum(count for _, count in entry.boxes)
    complete = entry is not None and entry.complete
    if marks == "complete":
        return complete
    if marks == "boxes":
        return boxes > 0
    return boxes == 0 and not complete


def sort_useful(
    records: list[ImageRecord], entries: dict[str, LabelEntry], order: Sequence[str]
) -> list[ImageRecord]:
    """Sort images by a most useful order: the ones in it first, the others after, the held ones last.

    Args:
        records: the images, in import order.
        entries: the label index entry of each image.
        order: image ids, most useful first.

    Returns:
        The same images: those of ``order`` in its order, then the others, then the images kept to measure (an
        entry ``in_evaluation``), each of the last two in the order of ``records`` (the sort is stable).
    """
    place = {image_id: index for index, image_id in enumerate(order)}
    after = len(place)
    return sorted(records, key=partial(useful_rank, entries, place, after))


def useful_rank(
    entries: dict[str, LabelEntry], place: dict[str, int], after: int, record: ImageRecord
) -> tuple[int, int]:
    """Give the sort key of one image in a most useful order (see ``sort_useful``).

    Args:
        entries: the label index entry of each image.
        place: the position of each image of the order.
        after: the position given to an image that is not in the order.
        record: the image.

    Returns:
        ``(0, position)`` for an image of the order, ``(1, after)`` for another one and ``(2, after)`` for an
        image kept to measure.
    """
    entry = entries.get(record.id)
    if entry is not None and entry.in_evaluation:
        return 2, after
    position = place.get(record.id)
    return (1, after) if position is None else (0, position)


def teaches(entry: LabelEntry, include_batch_accepted: bool = False) -> bool:
    """Tell whether an image is part of the training support, read from the index: what learning uses.

    A class teaches when its provenance is ``human``, ``corrected`` or ``confirmed`` (``accepted_batch`` only
    when the project opted in). An image with no class teaches only once marked complete (No object, "None of
    these", or every object drawn), as the dataset views of objects read it (``Labels.box_dataset``), unless
    every object is held back (bulk-accepted, not chosen as an example) and no class is marked absent.

    Args:
        entry: the entry of the image.
        include_batch_accepted: True when the project accepted bulk-accepted labels as support.

    Returns:
        True when learning learns from the image.
    """
    if entry.class_id is not None:
        allowed = REVIEWED_SOURCES | ({ACCEPTED_BATCH} if include_batch_accepted else frozenset())
        return entry.source in allowed
    if not entry.complete:
        return False
    held = sum(count for _, count in entry.held)
    return not held or held < sum(count for _, count in entry.boxes) or bool(entry.absent)


def derive_support(entries: Iterable[LabelEntry], include_batch_accepted: bool = False) -> dict[str, str]:
    """Derive the training support from the labels. It is never stored.

    The support is ``human``, ``corrected`` and ``confirmed`` labels; ``accepted_batch`` only when the
    project opted in. A model guess is never part of it (it is not a label at all).

    Args:
        entries: the labels (an entry without a class is skipped).
        include_batch_accepted: True when the project accepted bulk-accepted labels as support.

    Returns:
        Image id to class id, in the order of ``entries``.
    """
    return {
        entry.image_id: entry.class_id
        for entry in entries
        if entry.class_id is not None and teaches(entry, include_batch_accepted)
    }


def derive_set_support(
    entries: Iterable[LabelEntry], include_batch_accepted: bool = False
) -> dict[str, tuple[str, ...]]:
    """Derive the training support of a project with several classes per image.

    As ``derive_support``, with every class of an image; an image a person completed with no class
    ("none of these") is an example of none of them.

    Args:
        entries: the labels.
        include_batch_accepted: True when the project accepted bulk-accepted labels as support.

    Returns:
        Image id to its classes (empty for "none of these"), in the order of ``entries``.
    """
    return {entry.image_id: entry.class_ids for entry in entries if teaches(entry, include_batch_accepted)}


def object_support(entries: Iterable[LabelEntry]) -> tuple[int, dict[str, int]]:
    """Count the support of a type of objects (boxes, polygons, masks) from the index, reading no file.

    It counts what the dataset view of the type holds (``Labels.box_dataset``, ``Labels.shape_dataset``):
    only an image marked complete is an example, with its objects that are examples; one whose every object
    is held back and that has no class marked absent is left out. A mask whose file is missing still counts
    here (the dataset view leaves it out).

    Args:
        entries: the entries of the images.

    Returns:
        The number of images of the support and its objects per class id.
    """
    images = 0
    per_class: dict[str, int] = {}
    for entry in entries:
        if not teaches(entry):
            continue
        held = dict(entry.held)
        kept = {class_id: count - held.get(class_id, 0) for class_id, count in entry.boxes}
        images += 1
        for class_id, count in kept.items():
            if count:
                per_class[class_id] = per_class.get(class_id, 0) + count
    return images, per_class


def teaching_per_class(entries: Iterable[LabelEntry]) -> dict[str, int]:
    """Count the images that teach each class: what learning uses, as the goal counts it.

    A type of classes counts an image once for each class of a label a person made, corrected or confirmed (a
    bulk-accepted label does not teach). A type of objects counts, once per class, an image marked complete
    that has an object of the class that is an example (``object_support``).

    Args:
        entries: the entries of the images.

    Returns:
        Class id to the images that teach it (a class nothing teaches is absent).
    """
    counts: Counter[str] = Counter()
    for entry in entries:
        if entry.boxes:
            held = dict(entry.held)
            if entry.complete:
                counts.update(class_id for class_id, count in entry.boxes if count > held.get(class_id, 0))
        elif entry.class_id is not None and entry.source in REVIEWED_SOURCES:
            counts.update(entry.class_ids)
    return dict(counts)


def stratum(entry: LabelEntry, totals: Mapping[str, int]) -> str:
    """Give the class an image is drawn for when keeping images to measure.

    Args:
        entry: the entry of the index.
        totals: the boxes (or the images, with several classes per image) per class among the images that
            can be drawn.

    Returns:
        The class of the image; for boxes or several classes, the rarest of the ones it has (``NO_CLASS``
        for none).
    """
    if entry.other_classes:
        return min(entry.class_ids, key=lambda name: (totals[name], name))
    if entry.class_id is not None:
        return entry.class_id
    if not entry.boxes:
        return NO_CLASS
    return min((class_id for class_id, _ in entry.boxes), key=lambda name: (totals[name], name))


def clean_source(source: str) -> str:
    """Check that a provenance can be stored as a label.

    Args:
        source: the provenance.

    Returns:
        The same text.

    Raises:
        InvalidProvenance: if it is not one of ``LABEL_SOURCES`` (``model`` and ``rejected`` are suggestions).
    """
    if source not in LABEL_SOURCES:
        raise InvalidProvenance(source, ", ".join(LABEL_SOURCES))
    return source


def box_block(record: LabelRecord) -> AnswerBlock:
    """Give what a review of boxes reads from the label of an image.

    Args:
        record: the label of the annotation type of boxes.

    Returns:
        Its objects, suggestions, rejected suggestions, absent classes and ``complete`` mark.
    """
    return AnswerBlock(
        record.objects, record.suggestions, record.rejected_suggestions, record.absent, record.complete
    )
