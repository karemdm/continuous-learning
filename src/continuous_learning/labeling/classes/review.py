"""The review of the suggestions of a model: which images are waiting for a person, in what order, how many.

A *review unit* is one suggestion a person can act on: the class of an image for classification (one unit per
image); a box or a region for the annotation types that will have them. An image is *pending review* when it
has no label in the annotation type and still has a live suggestion. Everything here reads the light index
(``label_index.LabelEntry``), never a label file, so listing, counting and sorting thousands of images is one
pass over the entries.

**Reference rule.** An image with a reference label that no person has seen measures the model; showing it a
guess would break the blind measure. So by default such an image is *held back*: it is not pending, its
suggestion is not shown, and it is not work to do: it is out of "To label" and its queue (it stays in the
Reserved view). A person can include it on purpose (``include_reference``); labelling it then takes it out of
the measure. Even then its *level* stays hidden: a
held image matches no ``level`` filter, goes after every level in the review order and is in no per-level
count, so no query (filter, sort or count) lets a person infer the level before "Show suggestion" on it.

**Review writes.** A person answers one unit with ``accept`` (the label becomes the suggested class,
``confirmed``; ``accepted_batch`` only for the batch action), ``correct`` (another class, ``corrected``) or
``reject`` (the guess moves to ``rejected_suggestions``; it is never a negative example; a "Don't know"
offers no class, so it cannot be rejected). With several classes per image a person can also reject one
class of the suggested set: the suggestion stays without it. The server copies class, model, run and level
from the stored suggestion (``from``), so a client cannot forge a ``confirmed`` label. ``undo`` takes back
the last review write of an image: the image is pending again.

**Buckets.** In a scope (a project, a task or a job) every image is in exactly one of four buckets, so the
counts always add up to the images of the scope: *to label* (no label, not pending, not kept to measure),
*to review* (no label, pending), *labeled* (has a label) and *kept* (kept to measure, not work to do).
A suggestion is never a label: it never counts in "labeled". An image of boxes marked as having no object
that still has a suggested box (a check of a version, ``boxes/review.py``) is pending too: it is *to check*
(``is_check``), a part of "to review" counted apart.

**Rejections.** A rejection says "not this class here" about one image; it is never a negative example and
never enters the support or a head. The next suggestion of that image skips the classes rejected there
(``apply_rejections``): the next class of its ``top`` is offered, the margin comes from the next two scores
and the level is at most Uncertain (a model that was wrong here has not earned Likely here); when every class
of ``top`` was rejected the image is "Don't know" with no class. The measure never sees the mask: it reads the
answers of the model, not the suggestions. Rejecting a suggested "none of these" (several classes per image)
says "this image has a class" and rejects no class (``rejects_none``); while it stands (``rejected_none``),
the next suggestion of that image is never "none of these" again: it offers its best class that was not
rejected, at most Uncertain (``skip_none``).

In the anomaly type a rejection is about the side: rejecting a defect class says "not abnormal here", so every
defect class counts as rejected on that image (``side_rejections``) and the next version suggests Normal, at
most Uncertain, even when it would name another defect class; rejecting Normal says "not Normal here", so the
next version suggests its defect class, at most Uncertain. The id of an image is the hash of its bytes, so a
rejection holds while the image is unchanged.
"""

from collections import Counter
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from continuous_learning.labeling.classes.constants import ACCEPTED_BATCH
from continuous_learning.labeling.classes.label_index import LabelEntry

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
FORGET = "forget"  # the ``via`` of a write that takes a rejection back (it stays in the history)
ACTIONS: tuple[str, ...] = (ACCEPT, CORRECT, REJECT)
REJECTED_MAX = 5  # the classes rejected on one image that the index keeps (the newest last)
TOP_SHOWN = 3  # the classes a suggestion shows in its ``top``
TOP_KEPT = TOP_SHOWN + REJECTED_MAX  # the ranking a model stores per image: enough to skip every rejection


@dataclass(frozen=True)
class ReviewOp:
    """One answer of a person to one review unit.

    Attributes:
        suggestion_id: the id of the suggestion answered (``s1`` for the class of an image).
        action: ``accept``, ``correct`` or ``reject``.
        class_id: the class chosen instead, for ``correct`` (None otherwise).
        bbox: boxes only: the box the person moved or resized before answering, relative ``[x, y, w, h]``
            (None keeps the suggested one).
        mask: masks and regions only, for ``correct``: the pixels after the person edited the suggestion,
            ``(height, width)`` booleans (None keeps the suggested pixels).
        checked: the batch action only: a person checked this suggestion in the sample and marked it right,
            so it is written as ``confirmed`` (it teaches) instead of ``accepted_batch``.
        run: the run of the suggestion the screen showed for this answer (suggestions of one image may come
            from several runs, such as a version and a text); None uses the run of the request.
    """

    suggestion_id: str
    action: str
    class_id: str | None = None
    bbox: tuple[float, float, float, float] | None = None
    mask: NDArray[np.bool_] | None = None
    checked: bool = False
    run: str | None = None


@dataclass(frozen=True)
class ReviewCounts:
    """The images of a scope in the four buckets, and the suggestions to review per level.

    Attributes:
        total: images in the scope.
        to_label: images without a label and without a suggestion to review, and not kept to measure (unless
            ``include_reference`` asks for those).
        unseen: the images of ``to_label`` that no model answered yet: a person rejected no suggestion there
            (an image whose suggestion was rejected was seen; suggesting again offers it nothing new).
        kept: images kept to measure that nobody has seen (the other buckets are the work a person can do);
            0 when ``include_reference`` brings them back.
        to_review: images without a label that have a suggestion to review.
        labeled: images with a label in the annotation type.
        likely: images to review whose suggestion is Likely (never one kept to measure).
        uncertain: images to review whose suggestion is Uncertain.
        dont_know: images to review whose suggestion is Don't know.
        held_back: images without a label that have a suggestion and a reference nobody has seen (always
            counted, so the screen can offer to include them).
        batch_accepted: labelled images whose label was accepted in a batch (counted in ``labeled``; they do
            not teach unless the project opts in).
        check: images to review that a person marked as having no object (``is_check``; counted in
            ``to_review``).
    """

    total: int = 0
    to_label: int = 0
    unseen: int = 0
    to_review: int = 0
    labeled: int = 0
    likely: int = 0
    uncertain: int = 0
    dont_know: int = 0
    held_back: int = 0
    batch_accepted: int = 0
    kept: int = 0
    check: int = 0


def rejects_none(item: dict[str, Any]) -> bool:
    """Tell whether a rejection is of a suggested "none of these" (an empty set, several classes per image).

    Such a rejection rejects no class: its ``class`` (the most probable one, which the model did not offer)
    is kept only so that Undo gives the suggestion back.

    Args:
        item: one of the ``rejected_suggestions`` of a label.

    Returns:
        True for the rejection of a suggestion of a class of the whole image whose set is empty.
    """
    return item.get("kind", "class") == "class" and item.get("classes") == []


def rejected_none(items: Iterable[dict[str, Any]]) -> bool:
    """Tell whether a person rejected a suggested "none of these" on an image and did not take it back.

    Args:
        items: the ``rejected_suggestions`` of the label.

    Returns:
        True when one of them rejects "none of these" (``rejects_none``) and has no ``forgotten_at``.
    """
    return any(rejects_none(item) and item.get("forgotten_at") is None for item in items)


def rejected_classes(items: Iterable[dict[str, Any]], label_class: str | None = None) -> tuple[str, ...]:
    """Give the classes a person rejected on an image, for the index and the next suggestion.

    Args:
        items: the ``rejected_suggestions`` of the label, oldest first (a rejected box is not a class of the
            image and is left out, and so are a rejected "none of these" and a rejection a person forgot).
        label_class: the class the image has now; a rejection of it is dropped (the person chose it later).

    Returns:
        The class ids, each once, the newest last, at most ``REJECTED_MAX``.
    """
    found: list[str] = []
    for item in items:
        name = item.get("class")
        if item.get("kind", "class") != "class" or not isinstance(name, str) or name == label_class:
            continue
        if rejects_none(item):
            continue
        if item.get("forgotten_at") is not None:  # a person took the rejection back (Info > Forget)
            continue
        if name in found:
            found.remove(name)
        found.append(name)
    return tuple(found[-REJECTED_MAX:])


def side_rejections(rejected: Collection[str], defect_classes: Collection[str]) -> tuple[str, ...]:
    """Widen the rejections of an image of the anomaly type to the side they reject.

    Args:
        rejected: the classes a person rejected on the image (``rejected_classes``).
        defect_classes: the defect classes of the type (every class but the reserved Normal).

    Returns:
        ``rejected`` as given when it names no defect class; else ``rejected`` followed by every other defect
        class, so a rejected "abnormal" is never offered again with another defect class.
    """
    if not any(name in defect_classes for name in rejected):
        return tuple(rejected)
    return (*rejected, *(name for name in defect_classes if name not in rejected))


def apply_rejections(guess: dict[str, Any], rejected: Collection[str]) -> dict[str, Any]:
    """Take the rejected classes out of the suggestion of one image (the mask, "M1").

    Args:
        guess: the suggestion as the model made it: ``class``, ``score``, ``level``, ``margin`` and ``top``
            (the best classes with their scores, best first) and, in a multi-label project, ``classes`` (the
            set it suggests).
        rejected: the classes a person rejected on this image (classes that no longer exist are ignored by
            the caller).

    Returns:
        The same suggestion when none of its classes was rejected; else the next class of ``top`` with the
        margin of the next two scores, the level at most Uncertain and ``rejected`` (the classes skipped, in
        the order of ``top``); "Don't know" with no class when every class of ``top`` was rejected. The
        model stores ``TOP_KEPT`` classes, so a class is still offered while one is left; the result shows
        at most ``TOP_SHOWN``. A multi-label suggestion also loses the rejected classes from its set
        (``classes``), so accepting it never gives back a class a person rejected there.
    """
    top = [item for item in guess.get("top", []) if isinstance(item, dict)]
    ranked = top or [{"class": guess.get("class"), "score": guess.get("score", 0.0)}]
    skipped = [str(item["class"]) for item in ranked if item.get("class") in rejected]
    several = [item for item in guess.get("classes", []) if isinstance(item, dict)]
    # a class of the set can rank below ``top`` when a project has many classes
    skipped += [
        str(item["class"])
        for item in several
        if item.get("class") in rejected and item["class"] not in skipped
    ]
    if not skipped:
        return guess if len(top) <= TOP_SHOWN else {**guess, "top": top[:TOP_SHOWN]}
    kept = [item for item in ranked if item.get("class") not in rejected]
    masked = {**guess, "top": kept[:TOP_SHOWN], "rejected": skipped}
    if "classes" in guess:
        masked["classes"] = [item for item in several if item.get("class") not in rejected]
    if not kept:
        return {**masked, "class": None, "score": 0.0, "margin": 0.0, "level": DONT_KNOW}
    first = float(kept[0].get("score", 0.0))
    second = float(kept[1].get("score", 0.0)) if len(kept) > 1 else 0.0
    level = guess.get("level")
    return {
        **masked,
        "class": kept[0]["class"],
        "score": round(min(max(first, 0.0), 1.0), 4),
        "margin": round(first - second if len(kept) > 1 else first, 4),
        "level": DONT_KNOW if level == DONT_KNOW else UNCERTAIN,
    }


def skip_none(shown: dict[str, Any]) -> dict[str, Any]:
    """Offer a class instead of a suggested "none of these" that a person rejected on the image.

    Args:
        shown: the suggestion after ``apply_rejections``.

    Returns:
        ``shown`` as given unless it suggests an empty set and still has a class; else the set of that class
        (the best one not rejected) with its score, the level at most Uncertain and ``rejected_none``.
    """
    if shown.get("classes") != [] or shown.get("class") is None:
        return shown
    return {
        **shown,
        "classes": [{"class": shown["class"], "score": shown.get("score", 0.0)}],
        "level": DONT_KNOW if shown.get("level") == DONT_KNOW else UNCERTAIN,
        "rejected_none": True,
    }


def shown_level_counts(
    guesses: Mapping[str, dict[str, Any]],
    rejected: Mapping[str, Collection[str]],
    none_rejected: Collection[str] = (),
) -> Counter[str]:
    """Count the levels of the suggestions as Label will show them, after the rejections.

    The one place that counts levels for a version card, Runs and a job result, so they never differ from
    the Label list (which stores ``apply_rejections`` of each guess, then ``skip_none`` where a person
    rejected a suggested "none of these").

    Args:
        guesses: image id to the suggestion as the model made it.
        rejected: image id to the classes a person rejected there (an image without one is not masked).
        none_rejected: the images where a person rejected a suggested "none of these" (``rejected_none``).

    Returns:
        How many images have each level.
    """
    levels: Counter[str] = Counter()
    for image_id, guess in guesses.items():
        shown = apply_rejections(guess, rejected.get(image_id, ()))
        levels[str((skip_none(shown) if image_id in none_rejected else shown)["level"])] += 1
    return levels


def has_suggestion(entry: LabelEntry | None) -> bool:
    """Tell whether an image still has a guess of a model nobody answered.

    The suggestion of a class is answered by giving the image a class, so an image with a class has none left.
    The suggestions of boxes are answered one at a time: an image with some boxes already accepted, drawn or
    marked complete keeps its other suggested boxes in the review until each one has an answer.

    Args:
        entry: the entry of the index, or None for an image without a label file.

    Returns:
        True when the image has no class in the annotation type and a model guessed for it.
    """
    return (
        entry is not None
        and entry.class_id is None
        and (entry.suggested is not None or entry.level is not None)
    )


def is_kept(entry: LabelEntry | None, include_reference: bool = False) -> bool:
    """Tell whether an image is kept to measure and so is not work a person can do.

    Args:
        entry: the entry of the index, or None.
        include_reference: True when the images kept to measure are asked for (then none is kept out).

    Returns:
        True when the image has a reference nobody has seen and the request does not ask for it.
    """
    return not include_reference and entry is not None and entry.in_evaluation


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


def is_check(entry: LabelEntry | None) -> bool:
    """Tell whether an image marked as having no object has a suggested box to check.

    Args:
        entry: the entry of the index, or None.

    Returns:
        True when the image is pending review, has no box and is marked complete or has a class marked absent
        (a version found something where a person said there is nothing).
    """
    return (
        entry is not None and is_pending(entry) and not entry.boxes and (entry.complete or bool(entry.absent))
    )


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
    """Count the images of a scope in the four buckets, and the suggestions per level.

    Args:
        entries: the entry of each image of the scope (None for an image without a label file).
        include_reference: True to count the images held back by the reference rule as to review.

    Returns:
        The counts; ``to_label + to_review + labeled + kept == total``.
    """
    total = labeled = held = pending = batch = kept = check = rejected = 0
    per_level = dict.fromkeys(LEVELS, 0)
    for entry in entries:
        total += 1
        if entry is not None and entry.labeled and not is_pending(entry, (), include_reference):
            labeled += 1
            batch += int(entry.source == ACCEPTED_BATCH)
            continue
        if is_held_back(entry):
            held += 1
        if is_kept(entry, include_reference):
            kept += 1
            continue
        if entry is not None and is_pending(entry, (), include_reference):
            pending += 1
            check += int(is_check(entry))
            if entry.level in per_level and not is_held_back(entry):
                per_level[entry.level] += 1
        elif entry is not None and entry.rejected:
            rejected += 1
    to_label = total - labeled - pending - kept
    return ReviewCounts(
        total=total,
        to_label=to_label,
        unseen=to_label - rejected,
        to_review=pending,
        labeled=labeled,
        likely=per_level[LIKELY],
        uncertain=per_level[UNCERTAIN],
        dont_know=per_level[DONT_KNOW],
        held_back=held,
        batch_accepted=batch,
        kept=kept,
        check=check,
    )
