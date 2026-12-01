"""The review of the suggestions of a model: which images are waiting for a person, in what order, how many.

A *review unit* is one suggestion a person can act on: the class of an image for classification (one unit per
image); a box or a region for the annotation types that will have them. An image is *pending review* when it
has no label in the annotation type and still has a live suggestion. Everything here reads the light index
(``label_index.LabelEntry``), never a label file, so listing, counting and sorting thousands of images is one
pass over the entries.

**Reference rule.** An image with a reference label that no person has seen measures the model; showing it a
guess would break the blind measure. So by default such an image is *held back*: it is not pending, its
suggestion is not shown, and it counts in "To label". A person can include it on purpose
(``include_reference``); labelling it then takes it out of the measure. Even then its *level* stays hidden: a
held image matches no ``level`` filter, goes after every level in the review order and is in no per-level
count, so no query (filter, sort or count) lets a person infer the level before "Show suggestion" on it.

**Review writes.** A person answers one unit with ``accept`` (the label becomes the suggested class,
``confirmed``; ``accepted_batch`` only for the batch action), ``correct`` (another class, ``corrected``) or
``reject`` (the guess moves to ``rejected_suggestions``; it is never a negative example). The server copies
class, model, run and level from the stored suggestion (``from``), so a client cannot forge a ``confirmed``
label. ``undo`` takes back the last review write of an image: the image is pending again.

**Buckets.** In a scope (a project, a task or a job) every image is in exactly one of three buckets, so the
three counts always add up to the images of the scope: *to label* (no label, not pending), *to review* (no
label, pending) and *labeled* (has a label). A suggestion is never a label: it never counts in "labeled".
"""

from collections.abc import Collection, Iterable
from dataclasses import dataclass

from continuous_learning.labeling.label_index import LabelEntry

LIKELY = "likely"
UNCERTAIN = "uncertain"
DONT_KNOW = "dont_know"
LEVELS: tuple[str, ...] = (LIKELY, UNCERTAIN, DONT_KNOW)
# The order of the review queue: where a person adds most first, the quickest to confirm last.
REVIEW_ORDER: dict[str, int] = {UNCERTAIN: 0, DONT_KNOW: 1, LIKELY: 2}
UNKNOWN_LEVEL = len(REVIEW_ORDER)  # a suggestion without a level goes after every level
# What a person does with one review unit (and the ``via`` of the write it makes)
ACCEPT = "accept"
CORRECT = "correct"
REJECT = "reject"
UNDO = "undo"
ACTIONS: tuple[str, ...] = (ACCEPT, CORRECT, REJECT)
BATCH_SOURCE = "accepted_batch"  # a label accepted in bulk: a person's, but it does not teach unless opted in


@dataclass(frozen=True)
class ReviewOp:
    """One answer of a person to one review unit.

    Attributes:
        suggestion_id: the id of the suggestion answered (``s1`` for the class of an image).
        action: ``accept``, ``correct`` or ``reject``.
        class_id: the class chosen instead, for ``correct`` (None otherwise).
    """

    suggestion_id: str
    action: str
    class_id: str | None = None


@dataclass(frozen=True)
class ReviewCounts:
    """The images of a scope in the three buckets, and the suggestions to review per level.

    Attributes:
        total: images in the scope.
        to_label: images without a label and without a suggestion to review (held back images included while
            they are not asked for).
        to_review: images without a label that have a suggestion to review.
        labeled: images with a label in the annotation type.
        likely: images to review whose suggestion is Likely (never one kept to measure).
        uncertain: images to review whose suggestion is Uncertain.
        dont_know: images to review whose suggestion is Don't know.
        held_back: images without a label that have a suggestion and a reference nobody has seen (always
            counted, so the screen can offer to include them).
        batch_accepted: labelled images whose label was accepted in a batch (counted in ``labeled``; they do
            not teach unless the project opts in).
    """

    total: int = 0
    to_label: int = 0
    to_review: int = 0
    labeled: int = 0
    likely: int = 0
    uncertain: int = 0
    dont_know: int = 0
    held_back: int = 0
    batch_accepted: int = 0


def has_suggestion(entry: LabelEntry | None) -> bool:
    """Tell whether an image without a label has a guess of a model.

    Args:
        entry: the entry of the index, or None for an image without a label file.

    Returns:
        True when the image has no label in the annotation type and a model guessed for it.
    """
    return (
        entry is not None and not entry.labeled and (entry.suggested is not None or entry.level is not None)
    )


def is_held_back(entry: LabelEntry | None) -> bool:
    """Tell whether an image has a suggestion that the reference rule keeps out of the review.

    Args:
        entry: the entry of the index, or None.

    Returns:
        True when the image has a suggestion and a reference that no person has seen.
    """
    return entry is not None and has_suggestion(entry) and entry.in_evaluation


def is_pending(
    entry: LabelEntry | None, levels: Collection[str] = (), include_reference: bool = False
) -> bool:
    """Tell whether an image is waiting for a person to review its suggestion.

    Args:
        entry: the entry of the index, or None.
        levels: when not empty, only suggestions with one of these levels; an image kept to measure never
            matches one, whatever ``include_reference`` says, because that would reveal its level.
        include_reference: True to include the images held back by the reference rule (without a level
            filter).

    Returns:
        True when the image has no label, a suggestion (of one of ``levels``) and is not held back (unless
        asked).
    """
    if entry is None or not has_suggestion(entry):
        return False
    if levels and (entry.in_evaluation or entry.level not in levels):
        return False
    return include_reference or not entry.in_evaluation


def shows_suggestion(entry: LabelEntry | None) -> bool:
    """Tell whether a list may show the class and the level of the suggestion of an image.

    An image kept to measure never does, not even when the review includes it: its guess stays hidden until
    the person asks for it on that one image (``GET .../suggestions/{image}``), so the label stays blind.

    Args:
        entry: the entry of the index, or None.

    Returns:
        True when the image has a suggestion and is not held back.
    """
    return has_suggestion(entry) and not is_held_back(entry)


def review_rank(entry: LabelEntry | None) -> int:
    """Give the place of an image in the review queue (lower first): Uncertain, Don't know, then Likely.

    Args:
        entry: the entry of the index, or None.

    Returns:
        The rank of its level; ``UNKNOWN_LEVEL`` when it has no level or is kept to measure (its level must
        not decide its place).
    """
    if entry is None or entry.level is None or is_held_back(entry):
        return UNKNOWN_LEVEL
    return REVIEW_ORDER.get(entry.level, UNKNOWN_LEVEL)


def review_counts(entries: Iterable[LabelEntry | None], include_reference: bool = False) -> ReviewCounts:
    """Count the images of a scope in the three buckets, and the suggestions per level.

    Args:
        entries: the entry of each image of the scope (None for an image without a label file).
        include_reference: True to count the images held back by the reference rule as to review.

    Returns:
        The counts; ``to_label + to_review + labeled == total``.
    """
    total = labeled = held = pending = batch = 0
    per_level = dict.fromkeys(LEVELS, 0)
    for entry in entries:
        total += 1
        if entry is not None and entry.labeled:
            labeled += 1
            batch += int(entry.source == BATCH_SOURCE)
            continue
        if is_held_back(entry):
            held += 1
        if entry is not None and is_pending(entry, (), include_reference):
            pending += 1
            if entry.level in per_level and not is_held_back(entry):
                per_level[entry.level] += 1
    return ReviewCounts(
        total=total,
        to_label=total - labeled - pending,
        to_review=pending,
        labeled=labeled,
        likely=per_level[LIKELY],
        uncertain=per_level[UNCERTAIN],
        dont_know=per_level[DONT_KNOW],
        held_back=held,
        batch_accepted=batch,
    )
