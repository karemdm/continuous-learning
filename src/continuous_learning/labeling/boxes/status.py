"""The state of an image of an annotation type of boxes: To label, In progress, Complete or No object.

Each image is in exactly one state, from its entry of the light index (never a label file):

1. no box, not marked complete and no class marked absent: **to_label**;
2. marked complete and no box: **no_object** (the image has nothing to find; the export writes an empty label
   file for it, so it is a real negative);
3. marked complete with boxes: **complete** (every object is drawn);
4. anything else (boxes, or a class marked absent, but not marked complete): **in_progress** (objects may be
   missing, so it is never read as background).

Only ``complete`` turns missing boxes into background. The labelled images (``entry.labeled``: the counts,
the export) are complete + no_object; an image in progress is still work to do (``entry.started``). A class
marked absent is a per-class mark, not a state of the image: an image with only absent marks is in progress.
The review queue splits ``to_label`` further (images with a suggestion to review, see ``review.py``). An
image kept to measure is not work to do: it is in no state, so the five buckets To label, Suggestions to
review, In progress, Complete and No object, with the images kept to measure, add up to the images in
scope. The API gives the state of each image and label (``status``): the browser shows it, never works it out.
"""

from collections.abc import Iterable
from dataclasses import dataclass

from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.labeling.classes.review import is_kept, is_pending

TO_LABEL = "to_label"
IN_PROGRESS = "in_progress"
COMPLETE = "complete"
NO_OBJECT = "no_object"
STATUSES: tuple[str, ...] = (TO_LABEL, IN_PROGRESS, COMPLETE, NO_OBJECT)
# the states that are not labeled: an image kept to measure in one of them is in no state
UNFINISHED: tuple[str, ...] = (TO_LABEL, IN_PROGRESS)


@dataclass(frozen=True)
class StatusCounts:
    """The images of a scope in the states of boxes.

    Attributes:
        to_label: images with no label and nothing to review (images with a suggestion to review are not
            here).
        in_progress: images with boxes or an absent mark, not marked complete.
        complete: images marked complete with at least one box.
        no_object: images marked complete with no box.
        kept: images kept to measure that nobody has seen (in no state).
    """

    to_label: int = 0
    in_progress: int = 0
    complete: int = 0
    no_object: int = 0
    kept: int = 0


def box_status(entry: LabelEntry | None) -> str:
    """Give the state of an image of an annotation type of boxes.

    Args:
        entry: the entry of the index, or None for an image without a label file.

    Returns:
        One of ``STATUSES``.
    """
    if entry is None:
        return TO_LABEL
    boxes = sum(count for _, count in entry.boxes)
    if entry.complete:
        return COMPLETE if boxes > 0 else NO_OBJECT
    return IN_PROGRESS if boxes > 0 or entry.absent else TO_LABEL


def has_status(entry: LabelEntry | None, wanted: Iterable[str], include_reference: bool = False) -> bool:
    """Tell whether an image is in one of some states.

    Args:
        entry: the entry of the index, or None.
        wanted: the states.
        include_reference: True when the images held back by the reference rule count as pending review (so
            they have no state), and the images kept to measure are asked for.

    Returns:
        True when the state of the image is one of ``wanted``; an image pending review (it still has a
        suggested box nobody answered) is in Suggestions to review, not in a state, and an image kept to
        measure is in none unless asked for.
    """
    state = box_status(entry)
    if state not in set(wanted) or (state in UNFINISHED and is_kept(entry, include_reference)):
        return False
    return not is_pending(entry, (), include_reference)


def status_counts(entries: Iterable[LabelEntry | None], include_reference: bool = False) -> StatusCounts:
    """Count the images of a scope in the states of boxes.

    Args:
        entries: the entry of each image of the scope (None for an image without a label file).
        include_reference: True to count the images held back by the reference rule as pending review.

    Returns:
        The counts; the images pending review (a suggested box nobody answered) are in no state, so with
        ``review_counts.to_review`` the four add up to the images of the scope.
    """
    found = dict.fromkeys(STATUSES, 0)
    kept = 0
    for entry in entries:
        state = box_status(entry)
        if state in UNFINISHED and is_kept(entry, include_reference):
            kept += 1
            continue
        if is_pending(entry, (), include_reference):
            continue
        found[state] += 1
    return StatusCounts(**found, kept=kept)
