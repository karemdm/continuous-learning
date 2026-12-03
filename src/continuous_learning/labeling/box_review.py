"""Suggestions of kind ``box`` and their review: one review unit per suggested box.

A detection model writes its guesses for an image nobody labelled as ``suggestions`` of the detection block
of the label file, apart from the boxes a person made::

    {"id": "s2", "kind": "box", "class": "c003", "bbox": [0.5, 0.5, 0.1, 0.1], "score": 0.64,
     "level": "uncertain", "model": 4, "run": "j0012"}

``bbox`` is relative to the image; the level is ``likely`` or ``uncertain`` (a calibrated threshold on the
score, ``ml/box_levels.py``), never shown as a number. The suggestions of an image are ordered Uncertain
first, then Likely, best score first inside a level, so the level the label index keeps for the image (the
one of its first suggestion) is the least sure one.

A person answers one box at a time (``review_boxes``), as for the class of an image (``review.py``):

- ``accept`` adds the box to the label as ``confirmed`` (``accepted_batch`` for the batch action), with
  ``from`` (model, run, level, class, score and the id of the suggestion), and removes the suggestion;
- ``correct`` adds it with another class of the type as ``corrected`` (to move or resize it, the person edits
  the accepted box, which turns it into ``corrected`` as any edit of a model box);
- ``reject`` moves the suggestion to ``rejected_suggestions`` with ``rejected_at``: it is kept, never a
  negative example.

The write records ``updated.via`` (the answer) and ``updated.suggestion`` (the box answered), so
``undo_boxes`` can take the last answer back: the added box goes and the suggestion comes back, or the
rejected suggestion comes back. A box of a class marked "not here" on the image is refused
(``absent_has_boxes``), as when a person draws one.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace

from continuous_learning.core.errors import AbsentHasBoxes, InvalidRequest, NoSuggestion, NothingToUndo
from continuous_learning.core.storage import JsonObject
from continuous_learning.labeling.boxes import BOX, box_json, next_id
from continuous_learning.labeling.review import ACCEPT, CORRECT, LIKELY, REJECT, UNCERTAIN, UNDO, ReviewOp

KIND = "box"
SUGGESTION_PREFIX = "s"
CONFIRMED = "confirmed"
CORRECTED = "corrected"
ACCEPTED_BATCH = "accepted_batch"
HUMAN = "human"
BATCH = "batch"
USE_AS_EXAMPLE = "use_as_example"
HISTORY_MAX = 50  # the most rejected suggestions an image keeps (the oldest go first)
LEVEL_ORDER: dict[str, int] = {UNCERTAIN: 0, LIKELY: 1}


@dataclass(frozen=True)
class BoxBlock:
    """What a review of boxes reads and writes in the detection block of a label.

    Attributes:
        objects: the objects of the label (boxes and other kinds).
        suggestions: the live suggestions.
        rejected_suggestions: the suggestions a person refused.
        absent: the classes marked "not here".
    """

    objects: tuple[JsonObject, ...]
    suggestions: tuple[JsonObject, ...]
    rejected_suggestions: tuple[JsonObject, ...]
    absent: tuple[str, ...] = ()


def suggestion_rank(item: JsonObject) -> tuple[int, float]:
    """Give the place of a suggested box among those of its image (lower first).

    Args:
        item: the suggestion.

    Returns:
        Uncertain before Likely (any other level last), then the higher score first.
    """
    return LEVEL_ORDER.get(str(item.get("level")), len(LEVEL_ORDER)), -float(item.get("score") or 0.0)


def box_suggestions(boxes: Sequence[JsonObject], model: int, run: str) -> tuple[JsonObject, ...]:
    """Turn the answer of a model for one image into its suggestions of kind ``box``.

    Args:
        boxes: ``[{class, bbox, score, level}]``.
        model: the number of the version that answered.
        run: the job that computed the answer.

    Returns:
        The suggestions in review order, with ids ``s1``, ``s2``... in that order.
    """
    ordered = sorted(boxes, key=suggestion_rank)
    return tuple(
        {
            "id": f"{SUGGESTION_PREFIX}{number}",
            "kind": KIND,
            "class": str(item["class"]),
            "bbox": [float(value) for value in item["bbox"]],
            "score": float(item["score"]),
            "level": str(item["level"]),
            "model": model,
            "run": run,
        }
        for number, item in enumerate(ordered, start=1)
    )


def origin_of(guess: JsonObject) -> JsonObject:
    """Give the ``from`` of a box made from a suggestion: what the person saw.

    Args:
        guess: the suggestion.

    Returns:
        ``{model, run, level, class, score, suggestion}``.
    """
    return {
        "model": guess.get("model"),
        "run": guess.get("run"),
        "level": guess.get("level"),
        "class": guess.get("class"),
        "score": guess.get("score"),
        "suggestion": guess.get("id"),
    }


def review_boxes(
    block: BoxBlock, op: ReviewOp, batch: bool, stamp: str, use_as_example: bool = False
) -> tuple[BoxBlock, JsonObject]:
    """Answer one suggested box: accept it, correct its class or reject it.

    Args:
        block: the detection block before the answer.
        op: the answer; ``class_id`` (for ``correct``) must already be a class of the type.
        batch: True for the batch action (``accept`` only): the box is ``accepted_batch``.
        stamp: the time of the write.
        use_as_example: with ``batch``, the person also chose "Also use as examples": the box keeps
            ``use_as_example: true``, the one way an ``accepted_batch`` box teaches.

    Returns:
        The block after the answer and its ``updated`` (``{by, at, via, suggestion}``).

    Raises:
        InvalidRequest: if the action is unknown, ``batch`` is used for anything but ``accept``,
            ``use_as_example`` is used without ``batch``, or ``correct`` names no class or the suggested one.
        NoSuggestion: if the image has no live suggestion of kind ``box`` with that id.
        AbsentHasBoxes: if the box would have a class marked "not here" on the image.
    """
    if op.action not in (ACCEPT, CORRECT, REJECT) or (batch and op.action != ACCEPT):
        raise InvalidRequest("action")
    if use_as_example and not batch:
        raise InvalidRequest("use_as_example")
    guess = next(
        (
            item
            for item in block.suggestions
            if item.get("id") == op.suggestion_id and item.get("kind") == KIND
        ),
        None,
    )
    if guess is None:
        raise NoSuggestion(op.suggestion_id)
    left = tuple(item for item in block.suggestions if item is not guess)
    if op.action == REJECT:
        rejected = (*block.rejected_suggestions, {**guess, "rejected_at": stamp})[-HISTORY_MAX:]
        updated = {"by": HUMAN, "at": stamp, "via": REJECT, "suggestion": op.suggestion_id}
        return replace(block, suggestions=left, rejected_suggestions=rejected), updated
    suggested = str(guess.get("class") or "")
    if op.action == ACCEPT:
        class_id, source = suggested, ACCEPTED_BATCH if batch else CONFIRMED
    else:
        if op.class_id is None or op.class_id == suggested:
            raise InvalidRequest("class_id")
        class_id, source = op.class_id, CORRECTED
    if class_id in block.absent:
        raise AbsentHasBoxes(class_id)
    taken = {str(item["id"]) for item in block.objects if "id" in item}
    bbox = tuple(float(value) for value in guess["bbox"])
    added = box_json(next_id(taken), class_id, (bbox[0], bbox[1], bbox[2], bbox[3]), source, stamp)
    if batch:
        added["via"] = BATCH
        if use_as_example:
            added[USE_AS_EXAMPLE] = True
    added["from"] = origin_of(guess)
    updated = {"by": source, "at": stamp, "via": op.action, "suggestion": op.suggestion_id}
    return replace(block, objects=(*block.objects, added), suggestions=left), updated


def undo_boxes(block: BoxBlock, updated: JsonObject | None, stamp: str) -> tuple[BoxBlock, JsonObject]:
    """Take back the last answer to a suggested box: the image is pending review again.

    Args:
        block: the detection block now.
        updated: its ``updated``, which says which answer was last and for which suggestion.
        stamp: the time of the write.

    Returns:
        The block after the undo and its ``updated`` (``via: undo``).

    Raises:
        NothingToUndo: if the last write of the image is not an answer to a suggested box, or the box it
            added was changed or removed since.
    """
    via = (updated or {}).get("via")
    unit = (updated or {}).get("suggestion")
    after: JsonObject = {"by": HUMAN, "at": stamp, "via": UNDO}
    if unit is None or via not in (ACCEPT, CORRECT, REJECT):
        raise NothingToUndo(str(unit))
    if via == REJECT:
        back = next((item for item in reversed(block.rejected_suggestions) if item.get("id") == unit), None)
        if back is None:
            raise NothingToUndo(str(unit))
        restored = {key: value for key, value in back.items() if key != "rejected_at"}
        rejected = tuple(item for item in block.rejected_suggestions if item is not back)
        suggestions = tuple(sorted((*block.suggestions, restored), key=suggestion_rank))
        return replace(block, suggestions=suggestions, rejected_suggestions=rejected), after
    made = next(
        (
            item
            for item in block.objects
            if item.get("kind") == BOX
            and isinstance(item.get("from"), dict)
            and item["from"].get("suggestion") == unit
        ),
        None,
    )
    if made is None:
        raise NothingToUndo(str(unit))
    origin = made["from"]
    restored = {
        "id": unit,
        "kind": KIND,
        "class": origin.get("class"),
        "bbox": list(made["bbox"]),
        "score": origin.get("score"),
        "level": origin.get("level"),
        "model": origin.get("model"),
        "run": origin.get("run"),
    }
    objects = tuple(item for item in block.objects if item is not made)
    suggestions = tuple(sorted((*block.suggestions, restored), key=suggestion_rank))
    return replace(block, objects=objects, suggestions=suggestions), after
