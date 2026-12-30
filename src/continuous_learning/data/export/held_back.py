"""The images kept to measure in an export: said when left out, exported apart when asked.

An image kept to measure has a reference class and no class of its own (``LabelEntry.reference``), so the
scope ``labeled`` does not pick it, and the scopes ``all`` and ``selected`` do not write it as an image with
no label. An export of classes never drops one silently:

- without ``ExportOptions.include_reference`` every scope leaves it out and the plan counts it
  (``ExportPlan.held_back``), which the manifest and the job result give as ``kept_to_measure_left_out``;
- with it, every scope picks it, and in class folders it goes to ``reference/<class>/`` (its
  masks to ``masks/reference/<class>/``), apart from the images that teach; in the CSV it has no class and
  its class in ``reference_class_id`` and ``reference_class_name``, as with the scope ``all``.

An export of boxes or shapes follows the same rule for an image kept to measure with no label of its own
(``is_measure_only``): without ``include_reference`` it is left out and counted, never written as an image
with no object (a format such as YOLO would read it as a background image); with it, it carries the objects
of its reference and the manifest lists it in ``kept_to_measure_images``.
"""

from collections.abc import Sequence

from continuous_learning.labeling.classes.label_index import BOX_REFERENCE, LabelEntry
from continuous_learning.labeling.classes.records import LabelRecord

REFERENCE_FOLDER = "reference"
REFERENCE_MASKS = f"masks/{REFERENCE_FOLDER}"  # the masks of the images under ``reference/``
LEFT_OUT_KEY = "kept_to_measure_left_out"


def is_held_back(entry: LabelEntry | None) -> bool:
    """Tell whether an image is kept to measure with a class and has no class of its own.

    Args:
        entry: the label index entry of the image, or None.

    Returns:
        True for an image the scope ``labeled`` does not pick because it is kept to measure.
    """
    return entry is not None and entry.class_id is None and entry.reference not in (None, BOX_REFERENCE)


def is_measure_only(label: LabelRecord) -> bool:
    """Tell whether an image of an export of boxes or shapes is kept to measure and has no label of its own.

    Args:
        label: the label of the image in the annotation type.

    Returns:
        True when it has a reference and no object, no ``complete`` mark and no absent class of its own.
    """
    return label.reference is not None and not label.objects and not label.complete and not label.absent


def labeled_rows[Row](
    rows: Sequence[tuple[Row, LabelEntry | None]], include_reference: bool
) -> tuple[list[tuple[Row, LabelEntry | None]], int]:
    """Keep the labeled images of a page of every image, with the images kept to measure when asked.

    Args:
        rows: ``(image, entry)`` of every image, in import order.
        include_reference: also keep the images kept to measure.

    Returns:
        The rows kept, in the same order, and how many images kept to measure were left out.
    """
    kept: list[tuple[Row, LabelEntry | None]] = []
    left_out = 0
    for row in rows:
        entry = row[1]
        if entry is not None and entry.labeled:
            kept.append(row)
        elif is_held_back(entry):
            if include_reference:
                kept.append(row)
            else:
                left_out += 1
    return kept, left_out


def without_held_back[Row](
    rows: Sequence[tuple[Row, LabelEntry | None]], include_reference: bool
) -> tuple[list[tuple[Row, LabelEntry | None]], int]:
    """Leave the images kept to measure out of the rows of the scope ``all`` or ``selected``, unless asked.

    Args:
        rows: ``(image, entry)`` of the images, in import order.
        include_reference: keep the images kept to measure.

    Returns:
        The rows kept, in the same order, and how many images kept to measure were left out.
    """
    if include_reference:
        return list(rows), 0
    kept = [row for row in rows if not is_held_back(row[1])]
    return kept, len(rows) - len(kept)


def goes_apart(class_id: str | None, reference: str | None, include_reference: bool) -> bool:
    """Tell whether an image of an export in class folders goes under ``reference/``.

    Args:
        class_id: the class of the image, or None.
        reference: its class kept to measure, or None.
        include_reference: whether the images kept to measure were asked for.

    Returns:
        True for an image kept to measure without a class of its own, when they were asked for.
    """
    return include_reference and class_id is None and reference is not None
