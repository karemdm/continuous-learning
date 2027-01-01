"""Answering suggested masks and regions: accept, correct, reject and undo, one review unit at a time.

The suggestions of a segmentation model (``mask_review.py``) wait in the label of the image, apart from the
objects. A person answers one at a time, as for boxes (``boxes/review.py``):

- ``accept`` adds the suggestion to the label as ``confirmed`` (``accepted_batch`` for the batch action,
  "Accept Likely in this image"): a ``mask`` becomes one object, a ``region`` one object per connected part
  of its pixels. Each object is a polygon traced from the pixels (``polygons_of``: default tolerance, holes
  kept), so a person can edit it vertex by vertex; a part too large for a polygon stays a mask. Each object
  keeps ``from``: model, run, level, class, score, the id and the PNG of the suggestion, so Undo gives it
  back as it was. A suggestion that becomes one object keeps its ``track`` on a frame of a video
  (``boxes.review.kept_track``); one split into several objects leaves it off;
- ``correct`` adds it as ``corrected`` with another class of the type, with pixels the person edited first
  (``ReviewOp.mask``), or both; naming the suggested class with no edit is an ``accept``;
- ``reject`` moves the suggestion to ``rejected_suggestions`` with ``rejected_at``: kept, never a label; the
  next suggestions leave out a mask of the same class that overlaps it (IoU ``REJECTED_IOU``) until a person
  forgets it.

A write records ``updated.via`` and ``updated.suggestion`` (or ``updated.suggestions`` for several answered
together), so ``undo_masks`` takes the last answer back: the objects it added go and the suggestion returns,
or the rejected suggestion returns. A class marked "not here" on the image refuses an object of its class
(``absent_has_shapes``).

Accepting or correcting a check (``check: true``, a suggestion that contradicts a "no object" mark) takes the
mark off in the same write (``complete``, and the absent mark of its class) and ``updated.unmarked`` keeps
what it took off, so the undo puts it back, as for boxes.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

from continuous_learning.core.errors_labels import (
    AbsentHasShapes,
    InvalidRequest,
    MaskInvalid,
    ShapeDegenerate,
)
from continuous_learning.core.errors_ml import NothingToUndo
from continuous_learning.core.storage import JsonObject
from continuous_learning.labeling.boxes.boxes import with_track
from continuous_learning.labeling.boxes.review import CHECK, UNMARKED, kept_track, live_guess, rejection
from continuous_learning.labeling.classes.constants import ACCEPTED_BATCH, BATCH, CONFIRMED, CORRECTED, HUMAN
from continuous_learning.labeling.classes.records import stamp_of
from continuous_learning.labeling.classes.review import ACCEPT, CORRECT, REJECT, UNDO, ReviewOp
from continuous_learning.labeling.review import (
    AnswerBlock,
    restore_suggestion,
    seen_origin,
    withdraw_rejection,
)
from continuous_learning.labeling.shapes.geometry import (
    POINTS_MAX,
    Mask,
    has_area,
    mask_to_polygons,
)
from continuous_learning.labeling.shapes.mask_files import relative_path
from continuous_learning.labeling.shapes.mask_parts import SPECK_SHARE, connected_parts
from continuous_learning.labeling.shapes.mask_pixels import encode_png, mask_extent, mask_name
from continuous_learning.labeling.shapes.mask_review import KIND_MASK, KINDS
from continuous_learning.labeling.shapes.shapes import HOLES_MAX, MASK, POLYGON
from continuous_learning.projects.project_models import next_object_id

PARTS_MAX = 1000  # the most objects one region makes when it is accepted

__all__ = ["PARTS_MAX", "MaskAnswer", "review_many_masks", "review_mask", "undo_masks"]


@dataclass(frozen=True)
class MaskAnswer:
    """What an answer gives: the block after it, its ``updated`` and the PNG files to write before the label.

    Attributes:
        block: the block of the label after the answer.
        updated: the ``updated`` of the write.
        files: the bytes of each new PNG by file name (``masks/<image id>/<name>`` is the ``png``).
    """

    block: AnswerBlock
    updated: JsonObject
    files: dict[str, bytes]


def origin_of(guess: JsonObject) -> JsonObject:
    """Give the ``from`` of an object made from a suggestion: what the person saw.

    Args:
        guess: the suggestion.

    Returns:
        ``{model, run, level, class, score, kind, suggestion, png, bbox, area}``, with ``check`` for a
        check; ``png``, ``bbox`` and ``area`` are the suggestion as the model made it, so Undo gives it back
        even when the person edited the pixels.
    """
    return {
        **seen_origin(guess),
        "kind": guess.get("kind"),
        "suggestion": guess.get("id"),
        "png": guess.get("png"),
        "bbox": guess.get("bbox"),
        "area": guess.get("area"),
        **({CHECK: True} if guess.get(CHECK) else {}),
    }


def specks_of(parts: Sequence[Mask], base: Mask) -> set[int]:
    """Find the parts of an edited suggestion that are specks the eraser cut off the model's pixels.

    A speck is a part smaller than ``SPECK_SHARE`` of the image that lies inside a larger part of the
    suggestion (so the edit cut it off, the person did not draw it, and the model did not give it as a part of
    its own). The largest part is a speck too when it is: an edit that leaves only crumbs leaves no object.

    Args:
        parts: the connected parts of the edited pixels.
        base: the pixels of the suggestion.

    Returns:
        The positions in ``parts`` of the specks.
    """
    limit = SPECK_SHARE * base.size
    small = [number for number, part in enumerate(parts) if int(part.sum()) < limit]
    if not small:
        return set()
    wholes = list(connected_parts(base))
    specks: set[int] = set()
    for number in small:
        part = parts[number]
        inside = not (part & ~base).any()
        home = next((whole for whole in wholes if (whole & part).any()), None)
        if inside and home is not None and int(home.sum()) > int(part.sum()):
            specks.add(number)
    return specks


def pieces_of(
    guess: JsonObject, edited: Mask | None, load: Callable[[JsonObject], Mask]
) -> list[tuple[JsonObject, Mask | None]]:
    """Give the geometry of each object an accepted suggestion becomes.

    Args:
        guess: the suggestion.
        edited: the pixels the person edited, or None.
        load: reads the pixels of a suggestion (the PNG file of the stored suggestion).

    Returns:
        ``({png, bbox, area}, pixels)`` per object; ``pixels`` is None when the object keeps the file of the
        suggestion (a mask nobody edited, or a region with one part nobody edited); otherwise ``png`` is
        empty until the caller names the new file. An edit gives no object for the specks the eraser left
        (``specks_of``).

    Raises:
        MaskInvalid: if the edited pixels are not of the size of the image.
        ShapeDegenerate: if the edited pixels are empty or only specks of the suggestion are left.
        InvalidRequest: if a region has more than ``PARTS_MAX`` parts.
    """
    kept: JsonObject = {key: guess[key] for key in ("png", "bbox", "area")}
    if edited is None and guess.get("kind") == KIND_MASK:
        return [(kept, None)]
    base = load(guess)
    if edited is not None:
        if edited.shape != base.shape:
            raise MaskInvalid(0)
        if not edited.any():
            raise ShapeDegenerate(0)
    pixels = base if edited is None else edited
    parts: list[Mask] = []
    for part in [pixels] if guess.get("kind") == KIND_MASK else connected_parts(pixels):
        parts.append(part)
        if len(parts) > PARTS_MAX:
            raise InvalidRequest("mask")
    if edited is None and len(parts) == 1:
        return [(kept, None)]
    if edited is not None:
        specks = specks_of(parts, base)
        parts = [part for number, part in enumerate(parts) if number not in specks]
        if not parts:
            raise ShapeDegenerate(0)
    pieces: list[tuple[JsonObject, Mask | None]] = []
    for part in parts:
        bbox, area = mask_extent(part)
        pieces.append(({"png": "", "bbox": bbox, "area": area}, part))
    return pieces


def polygons_of(pixels: Mask) -> list[JsonObject] | None:
    """Trace the pixels of an answered suggestion into polygons a person can edit vertex by vertex.

    Args:
        pixels: ``(height, width)`` booleans with at least one pixel set.

    Returns:
        ``{points}`` (with ``holes`` when there are) per part, largest first, traced with the default
        tolerance; a hole too small to keep its shape is left out. None when a part would not be a valid
        polygon (too many vertices or holes, or no area): the answer then keeps a mask.
    """
    height, width = pixels.shape
    found: list[JsonObject] = []
    for polygon in mask_to_polygons(pixels):
        holes = [ring for ring in polygon.holes if len(ring) >= 3]
        rings = (polygon.points, *holes)
        if len(holes) > HOLES_MAX or any(len(ring) > POINTS_MAX for ring in rings):
            return None
        if len(polygon.points) < 3 or not has_area([(x * width, y * height) for x, y in polygon.points]):
            return None
        geometry: JsonObject = {"points": [list(point) for point in polygon.points]}
        if holes:
            geometry["holes"] = [[list(point) for point in ring] for ring in holes]
        found.append(geometry)
    return found or None


def object_of(
    object_id: str, class_id: str, geometry: JsonObject, source: str, stamp: str, origin: JsonObject
) -> JsonObject:
    """Build the stored polygon or mask object an answer adds.

    Args:
        object_id: the id of the object.
        class_id: its class.
        geometry: ``{points, holes?}`` of a polygon or ``{png, bbox, area}`` of a mask.
        source: the provenance (``confirmed``, ``corrected`` or ``accepted_batch``).
        stamp: the time of the write.
        origin: the ``from`` of the object.

    Returns:
        The object, with ``via: batch`` for ``accepted_batch``.
    """
    made: JsonObject = {
        "id": object_id,
        "kind": POLYGON if "points" in geometry else MASK,
        "class": class_id,
        **geometry,
        "source": source,
        "at": stamp,
    }
    if source == ACCEPTED_BATCH:
        made["via"] = BATCH
    made["from"] = origin
    return made


def review_mask(
    block: AnswerBlock,
    op: ReviewOp,
    batch: bool,
    stamp: str,
    image_id: str,
    load: Callable[[JsonObject], Mask],
) -> MaskAnswer:
    """Answer one suggested mask or region: accept it, correct it or reject it.

    Args:
        block: the segmentation block before the answer.
        op: the answer; ``class_id`` (for ``correct``) must already be a class of the type; ``mask`` is the
            pixels after the person edited them (``correct`` only).
        batch: True for the batch action (``accept`` only): the objects are ``accepted_batch``, or
            ``confirmed`` when ``op.checked`` (a person checked it in the sample).
        stamp: the time of the write.
        image_id: the image id.
        load: reads the pixels of a stored suggestion.

    Returns:
        The block after the answer, its ``updated`` (``{by, at, via, suggestion}``) and the PNG files;
        accepting or correcting a check also takes the "no object" marks off, and ``updated.unmarked`` keeps
        the ones it took off (``{complete, absent}``) for the undo.

    Raises:
        InvalidRequest: if the action is unknown, ``batch`` is used for anything but ``accept``, ``bbox`` or
            ``mask`` comes where it does not belong, or ``correct`` changes neither the class nor the pixels.
        NoSuggestion: if the image has no live mask or region suggestion with that id.
        AbsentHasShapes: if the object would have a class marked "not here" on the image.
        MaskInvalid: if edited pixels are not of the size of the image.
        ShapeDegenerate: if edited pixels are empty or only specks of the suggestion are left.
    """
    if op.action not in (ACCEPT, CORRECT, REJECT) or (batch and op.action != ACCEPT):
        raise InvalidRequest("action")
    if op.bbox is not None:
        raise InvalidRequest("bbox")
    if op.mask is not None and op.action != CORRECT:
        raise InvalidRequest("mask")
    guess = live_guess(block, op.suggestion_id, KINDS)
    left = tuple(item for item in block.suggestions if item is not guess)
    if op.action == REJECT:
        return MaskAnswer(*rejection(block, guess, op.suggestion_id, stamp), {})
    suggested = str(guess.get("class") or "")
    if op.action == ACCEPT:
        class_id, source = suggested, ACCEPTED_BATCH if batch and not op.checked else CONFIRMED
    else:
        changed_class = op.class_id is not None and op.class_id != suggested
        if not changed_class and op.mask is None:
            raise InvalidRequest("class_id")
        class_id, source = (op.class_id if changed_class and op.class_id else suggested), CORRECTED
    unmarked: JsonObject = {"complete": False, "absent": []}
    if guess.get(CHECK):
        unmarked = {"complete": block.complete, "absent": [name for name in block.absent if name == class_id]}
        block = replace(
            block, complete=False, absent=tuple(name for name in block.absent if name != class_id)
        )
    if class_id in block.absent:
        raise AbsentHasShapes(class_id)
    taken = {str(item["id"]) for item in block.objects if "id" in item}
    objects: list[JsonObject] = []
    files: dict[str, bytes] = {}
    origin = origin_of(guess)
    for geometry, pixels in pieces_of(guess, op.mask, load):
        traced = polygons_of(load(guess) if pixels is None else pixels)
        for each in traced or [geometry]:
            object_id = next_object_id(taken)
            taken.add(object_id)
            if traced is None and pixels is not None:
                name = mask_name(object_id, pixels)
                files[name] = encode_png(pixels)
                each = {**each, "png": relative_path(image_id, name)}
            objects.append(object_of(object_id, class_id, each, source, stamp, origin))
    if len(objects) == 1:  # a suggestion split into several objects leaves its track off
        objects = [with_track(objects[0], kept_track(guess, block.objects))]
    updated: JsonObject = {"by": source, "at": stamp, "via": op.action, "suggestion": op.suggestion_id}
    if unmarked["complete"] or unmarked["absent"]:
        updated[UNMARKED] = unmarked
    return MaskAnswer(replace(block, objects=(*block.objects, *objects), suggestions=left), updated, files)


def review_many_masks(
    block: AnswerBlock,
    ops: Sequence[ReviewOp],
    batch: bool,
    stamp: str,
    image_id: str,
    load: Callable[[JsonObject], Mask],
) -> MaskAnswer:
    """Answer several suggestions of one image in one write ("Accept Likely in this image").

    Every answer is the same action on a different suggestion; they are applied in order and the image is
    written once.

    Args:
        block: the segmentation block before the answers.
        ops: the answers (at least one).
        batch: True for the batch action (``accept`` only).
        stamp: the time of the write.
        image_id: the image id.
        load: reads the pixels of a stored suggestion.

    Returns:
        The block after the answers, its ``updated`` (with ``suggestions``, the ids answered, when there is
        more than one, so ``undo_masks`` takes them all back together, and ``unmarked``, every mark the
        checks among them took off) and the PNG files to write.

    Raises:
        InvalidRequest: if there is no answer, the answers are not all the same action, a suggestion is
            answered twice, or ``review_mask`` refuses one of them.
        NoSuggestion: if one of the suggestions is not live on the image.
        AbsentHasShapes: if an object would have a class marked "not here" on the image.
    """
    if not ops or len({item.action for item in ops}) != 1:
        raise InvalidRequest("ops")
    ids = [item.suggestion_id for item in ops]
    if len(set(ids)) != len(ids):
        raise InvalidRequest("ops")
    answer = MaskAnswer(block, {}, {})
    files: dict[str, bytes] = {}
    complete, absent = False, []
    for item in ops:
        answer = review_mask(answer.block, item, batch, stamp, image_id, load)
        files |= answer.files
        complete = complete or bool(answer.updated.get(UNMARKED, {}).get("complete"))
        absent += answer.updated.get(UNMARKED, {}).get("absent", [])
    updated = answer.updated
    if len(ids) > 1:
        updated = {**updated, "suggestion": ids[0], "suggestions": ids}
        if complete or absent:
            updated[UNMARKED] = {"complete": complete, "absent": absent}
    return MaskAnswer(answer.block, updated, files)


def undo_one(block: AnswerBlock, via: str, unit: str) -> AnswerBlock:
    """Take back one answer: its objects go and the suggestion returns, or the rejection is withdrawn.

    Args:
        block: the segmentation block now.
        via: the answer (``accept``, ``correct`` or ``reject``).
        unit: the id of the suggestion that was answered.

    Returns:
        The block with the suggestion back.

    Raises:
        NothingToUndo: if the objects the answer added are gone, or the rejection is gone.
    """
    if via == REJECT:
        return withdraw_rejection(block, unit)
    made = [
        item
        for item in block.objects
        if item.get("kind") in (MASK, POLYGON)
        and isinstance(item.get("from"), dict)
        and item["from"].get("suggestion") == unit
    ]
    if not made:
        raise NothingToUndo(unit)
    origin = made[0]["from"]
    restored = {
        "id": unit,
        "kind": origin.get("kind") or KIND_MASK,
        "class": origin.get("class"),
        "png": origin.get("png"),
        "bbox": origin.get("bbox"),
        "area": origin.get("area"),
        "score": origin.get("score"),
        "level": origin.get("level"),
        "model": origin.get("model"),
        "run": origin.get("run"),
        **({CHECK: True} if origin.get(CHECK) else {}),
    }
    objects = [item for item in block.objects if not any(item is each for each in made)]
    return restore_suggestion(block, restored, objects)


def undo_masks(block: AnswerBlock, updated: JsonObject | None, stamp: str) -> tuple[AnswerBlock, JsonObject]:
    """Take back the last answer to a suggested mask or region (or to several at once).

    Args:
        block: the segmentation block now.
        updated: its ``updated``, which says which answer was last and for which suggestion or suggestions.
        stamp: the time of the write.

    Returns:
        The block after the undo (with the "no object" marks an accepted check took off back) and its
        ``updated`` (``via: undo``).

    Raises:
        NothingToUndo: if the last write of the image is not an answer to a suggested mask or region, or the
            objects it added were removed since.
    """
    via = (updated or {}).get("via")
    unit = (updated or {}).get("suggestion")
    many = (updated or {}).get("suggestions")
    if unit is None or via not in (ACCEPT, CORRECT, REJECT):
        raise NothingToUndo(str(unit))
    units = [str(item) for item in many] if isinstance(many, list) and many else [str(unit)]
    for each in reversed(units):
        block = undo_one(block, str(via), each)
    unmarked = (updated or {}).get(UNMARKED) or {}
    if unmarked:  # an accepted check took the "no object" marks off: they come back
        absent = tuple(dict.fromkeys([*block.absent, *[str(name) for name in unmarked.get("absent", [])]]))
        block = replace(block, complete=block.complete or bool(unmarked.get("complete")), absent=absent)
    return block, stamp_of(HUMAN, stamp, UNDO)
