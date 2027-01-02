"""Suggestions of kind ``box`` and their review: one review unit per suggested box.

A detection model writes its guesses for an image nobody labelled as ``suggestions`` of the detection block
of the label file, apart from the boxes a person made::

    {"id": "s2", "kind": "box", "class": "c003", "bbox": [0.5, 0.5, 0.1, 0.1], "score": 0.64,
     "level": "uncertain", "model": 4, "run": "j0012"}

A box found from a text per class (``ml/detection/text_prompt.py``) has ``model: null``, as no version
answered, and ``prompt`` (``{component, variant, text}``) names what did; its ``from`` keeps it once accepted.
Such boxes join the suggestions of a version instead of replacing them (``with_text_boxes``), and the
pending ones stay when a version suggests again (``with_model_boxes``); an Undo gives the ``prompt`` back.

``bbox`` is relative to the image; the level is ``likely`` or ``uncertain`` (a calibrated threshold on the
score, ``ml/detection/box_levels.py``), shown as a word with the score beside it. The suggestions of an
image are ordered Uncertain first, then Likely, best score first inside a level, so the level the label
index keeps for the image (the one of its first suggestion) is the least sure one.

A person answers one box at a time (``review_boxes``), as for the class of an image (``review.py``):

- ``accept`` adds the box to the label as ``confirmed`` (``accepted_batch`` for the batch action), with
  ``from`` (model, run, level, class, score and the id of the suggestion), and removes the suggestion;
  a suggestion on a frame of a video keeps its ``track`` (``kept_track``);
- ``correct`` adds it with another class of the type as ``corrected``; an answer that carries a ``bbox`` (the
  person moved or resized the suggestion first) adds that box as ``corrected`` too, in one write that
  ``undo_boxes`` takes back as one;
- ``reject`` moves the suggestion to ``rejected_suggestions`` with ``rejected_at``: it is kept and never
  becomes a label. The next suggestions of the image leave out a box of the same class that overlaps it
  (IoU ``REJECTED_IOU``, ``without_rejected``) until a person forgets it (``forgotten_at``, Info > Forget).

The write records ``updated.via`` (the answer) and ``updated.suggestion`` (the box answered), so
``undo_boxes`` can take the last answer back: the added box goes and the suggestion comes back, or the
rejected suggestion comes back. A box of a class marked "not here" on the image is refused
(``absent_has_boxes``), as when a person draws one.

"Accept Likely in this image" answers several boxes with one write (``review_many``: the same action on
different suggestions, ``updated.suggestions`` lists them), and its undo takes them all back together.

**Check** (``check: true``): after a Learn, a version also looks at the images a person marked as having no
object (complete with no box, or a class marked "not here") and keeps its boxes that contradict the mark as
suggestions with ``check: true`` (``contradicting``). The label stays as it was until a person answers:
accepting one takes the mark off (the ``complete`` mark, or the absent mark of its class) in the same write,
and ``updated.unmarked`` keeps what it took off so the undo puts it back; rejecting keeps the label.
"""

from collections.abc import Collection, Sequence
from dataclasses import replace

from continuous_learning.core.errors_labels import AbsentHasBoxes, InvalidRequest
from continuous_learning.core.errors_ml import NoSuggestion, NothingToUndo
from continuous_learning.core.storage import JsonObject
from continuous_learning.labeling.boxes.boxes import BOX, box_json, track_of
from continuous_learning.labeling.classes.constants import (
    ACCEPTED_BATCH,
    BATCH,
    CONFIRMED,
    CORRECTED,
    HUMAN,
    REJECTED_IOU,
)
from continuous_learning.labeling.classes.records import stamp_of
from continuous_learning.labeling.classes.review import (
    ACCEPT,
    CORRECT,
    REJECT,
    UNDO,
    ReviewOp,
)
from continuous_learning.labeling.review import (
    AnswerBlock,
    restore_suggestion,
    seen_origin,
    suggestion_rank,
    withdraw_rejection,
)
from continuous_learning.projects.project_models import next_object_id

KIND = "box"
SUGGESTION_PREFIX = "s"
USE_AS_EXAMPLE = "use_as_example"
HISTORY_MAX = 50  # the most rejected suggestions an image keeps (the oldest go first)
CHECK = "check"  # the key of a suggested box that contradicts a "no object" mark of the image
UNMARKED = "unmarked"  # the key of ``updated`` that keeps the marks an accepted check took off
PROMPT = "prompt"  # the key of a suggested box found from a text: ``{component, variant, text}``


def model_of(answer: JsonObject) -> int | None:
    """Give the version that answered for an image.

    Args:
        answer: ``{boxes, model, run}``.

    Returns:
        The version number, or None when no version answered (boxes found from a text).
    """
    model = answer.get("model")
    return None if model is None else int(model)


def box_suggestions(
    boxes: Sequence[JsonObject], model: int | None, run: str, check: bool = False
) -> tuple[JsonObject, ...]:
    """Turn the answer of a model for one image into its suggestions of kind ``box``.

    Args:
        boxes: ``[{class, bbox, score, level}]``; a box found from a text also has ``prompt``
            (``{component, variant, text}``), which its suggestion keeps.
        model: the number of the version that answered, or None when no version did (a text did).
        run: the job that computed the answer.
        check: True for boxes that contradict a "no object" mark of the image: each gets ``check: true``.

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
            **({CHECK: True} if check else {}),
            **({PROMPT: dict(item[PROMPT])} if item.get(PROMPT) else {}),
        }
        for number, item in enumerate(ordered, start=1)
    )


def with_text_boxes(
    current: Sequence[JsonObject], found: Sequence[JsonObject], taken: Collection[str]
) -> tuple[JsonObject, ...]:
    """Add the suggestions found from a text to those an image already has.

    The suggestions of a version stay, with their ids: a screen that shows them can still answer them. An
    earlier suggestion from a text of a class that got new boxes is replaced by them; those of the other
    classes stay. The new ones take ids no suggestion of the image has used.

    Args:
        current: the suggestions of the image now.
        found: the new suggestions from a text (``box_suggestions``), in review order.
        taken: the suggestion ids the image already used (live, rejected, or kept by a box as its ``from``).

    Returns:
        Every suggestion in review order.
    """
    classes = {item["class"] for item in found}
    kept = [item for item in current if not (item.get(PROMPT) and item.get("class") in classes)]
    return tuple(sorted((*kept, *fresh_ids(found, taken)), key=suggestion_rank))


def with_model_boxes(
    current: Sequence[JsonObject], found: Sequence[JsonObject], taken: Collection[str]
) -> tuple[JsonObject, ...]:
    """Put the suggestions of a version in place of the earlier ones, keeping those found from a text.

    The suggestions from a text stay, with their ids, as the suggestions of a version stay when a text
    suggests; the new ones then take ids neither they nor ``taken`` use. Without any, the new suggestions are
    the ones of the version as they are.

    Args:
        current: the suggestions of the image now.
        found: the new suggestions of the version (``box_suggestions``), in review order.
        taken: the suggestion ids the image used apart from its live suggestions (rejected, or kept by a box
            as its ``from``).

    Returns:
        Every suggestion in review order.
    """
    texts = [item for item in current if item.get(PROMPT)]
    if not texts:
        return tuple(found)
    used = {*taken, *(str(item["id"]) for item in texts)}
    return tuple(sorted((*texts, *fresh_ids(found, used)), key=suggestion_rank))


def fresh_ids(found: Sequence[JsonObject], taken: Collection[str]) -> list[JsonObject]:
    """Give new suggestions ids no suggestion of the image has used, in their order.

    Args:
        found: the new suggestions.
        taken: the suggestion ids the image already used.

    Returns:
        The suggestions with their new ids.
    """
    used = set(taken)
    added: list[JsonObject] = []
    number = 0
    for item in found:
        number += 1
        while f"{SUGGESTION_PREFIX}{number}" in used:
            number += 1
        added.append({**item, "id": f"{SUGGESTION_PREFIX}{number}"})
    return added


def used_suggestion_ids(
    suggestions: Sequence[JsonObject], rejected: Sequence[JsonObject], objects: Sequence[JsonObject]
) -> set[str]:
    """Give the suggestion ids an image already used, so a new suggestion does not take one.

    Args:
        suggestions: the live suggestions.
        rejected: the rejected suggestions (an undo brings one back with its id).
        objects: the objects; a box made from a suggestion keeps its id in ``from`` (an undo brings it back).

    Returns:
        The ids.
    """
    made = (item.get("from") for item in objects)
    return {
        *(str(item["id"]) for item in (*suggestions, *rejected) if item.get("id")),
        *(
            str(origin["suggestion"])
            for origin in made
            if isinstance(origin, dict) and origin.get("suggestion")
        ),
    }


def contradicting(boxes: Sequence[JsonObject], complete: bool, absent: Sequence[str]) -> list[JsonObject]:
    """Keep the boxes of a model that contradict the "no object" marks of an image.

    Args:
        boxes: the answer of a model, ``[{class, bbox, ...}]``.
        complete: the ``complete`` mark (on an image with no box it says there is nothing to find).
        absent: the classes marked "not here".

    Returns:
        Every box when the image is marked complete, else the boxes of a class marked absent.
    """
    return [item for item in boxes if complete or str(item["class"]) in absent]


def checked_by(rejected: Sequence[JsonObject], model: int) -> bool:
    """Tell whether a person already rejected a check of a version on the image.

    Args:
        rejected: the ``rejected_suggestions`` of the image.
        model: the version.

    Returns:
        True when one of them is a check of that version, so that version does not flag the image again.
    """
    return any(item.get(CHECK) and item.get("model") == model for item in rejected)


def box_iou(first: Sequence[float], second: Sequence[float]) -> float:
    """Give the intersection over union of two boxes.

    Args:
        first: relative ``[x, y, w, h]``.
        second: relative ``[x, y, w, h]``.

    Returns:
        The IoU, 0 when the boxes do not touch or have no area.
    """
    width = min(first[0] + first[2], second[0] + second[2]) - max(first[0], second[0])
    height = min(first[1] + first[3], second[1] + second[3]) - max(first[1], second[1])
    inter = max(0.0, width) * max(0.0, height)
    union = first[2] * first[3] + second[2] * second[3] - inter
    return inter / union if union > 0 else 0.0


def standing_rejections(rejected: Sequence[JsonObject]) -> list[JsonObject]:
    """Give the rejected boxes that still weigh: of kind ``box`` and not forgotten.

    Args:
        rejected: the ``rejected_suggestions`` of the image.

    Returns:
        Those rejections, oldest first.
    """
    return [item for item in rejected if item.get("kind") == KIND and item.get("forgotten_at") is None]


def without_rejected(boxes: Sequence[JsonObject], rejected: Sequence[JsonObject]) -> list[JsonObject]:
    """Leave out the boxes a person already rejected on the image: same class, IoU at least ``REJECTED_IOU``.

    Args:
        boxes: the answer of a model, ``[{class, bbox, ...}]``.
        rejected: the ``rejected_suggestions`` of the image (forgotten ones do not count).

    Returns:
        The boxes left, in the same order.
    """
    standing = standing_rejections(rejected)
    return [
        item
        for item in boxes
        if not any(
            other.get("class") == item["class"] and box_iou(other["bbox"], item["bbox"]) >= REJECTED_IOU
            for other in standing
        )
    ]


def origin_of(guess: JsonObject) -> JsonObject:
    """Give the ``from`` of a box made from a suggestion: what the person saw.

    Args:
        guess: the suggestion.

    Returns:
        ``{model, run, level, class, score, bbox, suggestion}``, with ``check`` for a check and ``prompt``
        for a box found from a text; ``bbox`` is the box as the model made it, so Undo gives it back even when
        the person moved it before accepting.
    """
    return {
        **seen_origin(guess),
        "bbox": list(guess["bbox"]) if isinstance(guess.get("bbox"), (list, tuple)) else None,
        "suggestion": guess.get("id"),
        **({CHECK: True} if guess.get(CHECK) else {}),
        **({PROMPT: dict(guess[PROMPT])} if guess.get(PROMPT) else {}),
    }


def kept_track(guess: JsonObject, objects: Sequence[JsonObject]) -> int | None:
    """Give the track an object made from a suggestion keeps (``labeling/suggestion_tracks.py``).

    Args:
        guess: the suggestion answered.
        objects: the objects the image has before the answer.

    Returns:
        The track of the suggestion, or None when it has none or an object of the image already holds it
        (a track never holds two objects of a frame).
    """
    track = track_of(guess)
    if track is None or any(track_of(item) == track for item in objects):
        return None
    return track


def live_guess(block: AnswerBlock, suggestion_id: str, kinds: Collection[str]) -> JsonObject:
    """Give the live suggestion of one of these kinds with this id.

    Args:
        block: the annotation block of the image.
        suggestion_id: the id of the suggestion a person answers.
        kinds: the kinds of suggestion this review answers.

    Returns:
        The suggestion.

    Raises:
        NoSuggestion: if the image has no live suggestion of those kinds with that id.
    """
    for item in block.suggestions:
        if item.get("id") == suggestion_id and item.get("kind") in kinds:
            return item
    raise NoSuggestion(suggestion_id)


def rejection(
    block: AnswerBlock, guess: JsonObject, suggestion_id: str, stamp: str
) -> tuple[AnswerBlock, JsonObject]:
    """Reject a suggestion: it leaves the live ones and joins the rejected ones.

    Args:
        block: the annotation block before the answer.
        guess: the suggestion being rejected (one of ``block.suggestions``).
        suggestion_id: its id.
        stamp: the time of the write.

    Returns:
        The block after the rejection and its ``updated`` (``{by, at, via, suggestion}``).
    """
    left = tuple(item for item in block.suggestions if item is not guess)
    rejected = (*block.rejected_suggestions, {**guess, "rejected_at": stamp})[-HISTORY_MAX:]
    updated: JsonObject = {"by": HUMAN, "at": stamp, "via": REJECT, "suggestion": suggestion_id}
    return replace(block, suggestions=left, rejected_suggestions=rejected), updated


def review_boxes(
    block: AnswerBlock, op: ReviewOp, batch: bool, stamp: str, use_as_example: bool = False
) -> tuple[AnswerBlock, JsonObject]:
    """Answer one suggested box: accept it, correct its class or reject it.

    Args:
        block: the detection block before the answer.
        op: the answer; ``class_id`` (for ``correct``) must already be a class of the type; ``bbox`` is the
            box after the person moved or resized it (``accept`` or ``correct``, never with ``batch``),
            already checked and clamped to the image (``boxes.clean_bbox``).
        batch: True for the batch action (``accept`` only): the box is ``accepted_batch``, or ``confirmed``
            when ``op.checked`` (a person checked it in the sample).
        stamp: the time of the write.
        use_as_example: with ``batch``, the person also chose "Also use as examples": the box keeps
            ``use_as_example: true``, the one way an ``accepted_batch`` box teaches.

    Returns:
        The block after the answer and its ``updated`` (``{by, at, via, suggestion}``); accepting or
        correcting a check also takes the "no object" marks off (``complete``, and the absent mark of its
        class), and ``updated.unmarked`` keeps the ones it took off (``{complete, absent}``) for the undo.

    Raises:
        InvalidRequest: if the action is unknown, ``batch`` is used for anything but ``accept``,
            ``use_as_example`` is used without ``batch``, ``bbox`` is used with ``batch`` or ``reject``,
            or ``correct`` changes neither the class nor the box.
        NoSuggestion: if the image has no live suggestion of kind ``box`` with that id.
        AbsentHasBoxes: if the box would have a class marked "not here" on the image.
    """
    if op.action not in (ACCEPT, CORRECT, REJECT) or (batch and op.action != ACCEPT):
        raise InvalidRequest("action")
    if batch and op.checked:
        batch, use_as_example = False, False
    if use_as_example and not batch:
        raise InvalidRequest("use_as_example")
    if op.bbox is not None and (batch or op.action == REJECT):
        raise InvalidRequest("bbox")
    guess = live_guess(block, op.suggestion_id, (KIND,))
    left = tuple(item for item in block.suggestions if item is not guess)
    if op.action == REJECT:
        return rejection(block, guess, op.suggestion_id, stamp)
    suggested = str(guess.get("class") or "")
    original: tuple[float, ...] = tuple(float(value) for value in guess["bbox"])
    bbox: tuple[float, ...] = original if op.bbox is None else tuple(op.bbox)
    moved = bbox != original
    if op.action == ACCEPT:
        class_id = suggested
        source = ACCEPTED_BATCH if batch else CORRECTED if moved else CONFIRMED
    else:
        changed_class = op.class_id is not None and op.class_id != suggested
        if not changed_class and not moved:
            raise InvalidRequest("class_id")
        class_id, source = (op.class_id if changed_class and op.class_id else suggested), CORRECTED
    unmarked = {"complete": False, "absent": []}
    if guess.get(CHECK):
        unmarked = {"complete": block.complete, "absent": [name for name in block.absent if name == class_id]}
        block = replace(
            block, complete=False, absent=tuple(name for name in block.absent if name != class_id)
        )
    if class_id in block.absent:
        raise AbsentHasBoxes(class_id)
    taken = {str(item["id"]) for item in block.objects if "id" in item}
    box = (bbox[0], bbox[1], bbox[2], bbox[3])
    added = box_json(
        next_object_id(taken), class_id, box, source, stamp, track=kept_track(guess, block.objects)
    )
    if batch:
        added["via"] = BATCH
        if use_as_example:
            added[USE_AS_EXAMPLE] = True
    added["from"] = origin_of(guess)
    updated: JsonObject = {"by": source, "at": stamp, "via": op.action, "suggestion": op.suggestion_id}
    if unmarked["complete"] or unmarked["absent"]:
        updated[UNMARKED] = unmarked
    return replace(block, objects=(*block.objects, added), suggestions=left), updated


def review_many(
    block: AnswerBlock, ops: Sequence[ReviewOp], batch: bool, stamp: str, use_as_example: bool = False
) -> tuple[AnswerBlock, JsonObject]:
    """Answer several suggested boxes of one image in one write ("Accept Likely in this image").

    Every answer is the same action on a different suggestion; the answers are applied in order, so the
    result is the one of answering them one at a time, and the image is written once.

    Args:
        block: the detection block before the answers.
        ops: the answers (at least one).
        batch: True for the batch action (``accept`` only).
        stamp: the time of the write.
        use_as_example: with ``batch``, the person also chose "Also use as examples".

    Returns:
        The block after the answers and its ``updated``; with more than one answer it also has
        ``suggestions``, the ids answered, so ``undo_boxes`` takes them all back together.

    Raises:
        InvalidRequest: if there is no answer, the answers are not all the same action, a suggestion is
            answered twice, or ``review_boxes`` refuses one of them.
        NoSuggestion: if one of the suggestions is not live on the image.
        AbsentHasBoxes: if a box would have a class marked "not here" on the image.
    """
    if not ops or len({item.action for item in ops}) != 1:
        raise InvalidRequest("ops")
    ids = [item.suggestion_id for item in ops]
    if len(set(ids)) != len(ids):
        raise InvalidRequest("ops")
    updated: JsonObject = {}
    complete, absent = False, []
    for item in ops:
        block, updated = review_boxes(block, item, batch, stamp, use_as_example)
        complete = complete or bool(updated.get(UNMARKED, {}).get("complete"))
        absent += updated.get(UNMARKED, {}).get("absent", [])
    if len(ids) > 1:
        updated = {**updated, "suggestion": ids[0], "suggestions": ids}
        if complete or absent:
            updated[UNMARKED] = {"complete": complete, "absent": absent}
    return block, updated


def undo_one(block: AnswerBlock, via: str, unit: str) -> AnswerBlock:
    """Take back one answer to a suggested box: the box it added goes, or the rejection is withdrawn.

    Args:
        block: the detection block now.
        via: the answer (``accept``, ``correct`` or ``reject``).
        unit: the id of the suggestion that was answered.

    Returns:
        The block with the suggestion back.

    Raises:
        NothingToUndo: if the box the answer added was changed or removed since, or the rejection is gone.
    """
    if via == REJECT:
        return withdraw_rejection(block, unit)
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
        raise NothingToUndo(unit)
    origin = made["from"]
    model_box = origin.get("bbox")  # boxes accepted before this field existed fall back to the stored one
    restored = {
        "id": unit,
        "kind": KIND,
        "class": origin.get("class"),
        "bbox": list(model_box if isinstance(model_box, list) else made["bbox"]),
        "score": origin.get("score"),
        "level": origin.get("level"),
        "model": origin.get("model"),
        "run": origin.get("run"),
        **({CHECK: True} if origin.get(CHECK) else {}),
        **({PROMPT: dict(origin[PROMPT])} if origin.get(PROMPT) else {}),
    }
    return restore_suggestion(block, restored, [item for item in block.objects if item is not made])


def undo_boxes(block: AnswerBlock, updated: JsonObject | None, stamp: str) -> tuple[AnswerBlock, JsonObject]:
    """Take back the last answer to a suggested box (or to several at once): they are pending review again.

    Args:
        block: the detection block now.
        updated: its ``updated``, which says which answer was last and for which suggestion or suggestions.
        stamp: the time of the write.

    Returns:
        The block after the undo and its ``updated`` (``via: undo``).

    Raises:
        NothingToUndo: if the last write of the image is not an answer to a suggested box, or a box it
            added was changed or removed since.
    """
    via = (updated or {}).get("via")
    unit = (updated or {}).get("suggestion")
    many = (updated or {}).get("suggestions")
    after: JsonObject = stamp_of(HUMAN, stamp, UNDO)
    if unit is None or via not in (ACCEPT, CORRECT, REJECT):
        raise NothingToUndo(str(unit))
    units = [str(item) for item in many] if isinstance(many, list) and many else [str(unit)]
    for each in reversed(units):
        block = undo_one(block, str(via), each)
    unmarked = (updated or {}).get(UNMARKED) or {}
    if unmarked:  # an accepted check took the "no object" marks off: they come back
        absent = tuple(dict.fromkeys([*block.absent, *[str(name) for name in unmarked.get("absent", [])]]))
        block = replace(block, complete=block.complete or bool(unmarked.get("complete")), absent=absent)
    return block, after
