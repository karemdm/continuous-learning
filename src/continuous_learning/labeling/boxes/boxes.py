"""Boxes of a label: checking the geometry and keeping the provenance of each box across edits.

A box is an item of ``objects`` (see ``labels.py``)::

    {"id": "o1", "kind": "box", "class": "c003", "bbox": [0.12, 0.30, 0.25, 0.18], "source": "human",
     "at": "2026-12-01T10:00:00+00:00"}

A box may carry the flags ``occluded``, ``truncated`` and ``difficult`` (``"occluded": true``); a flag that
is off is not stored, so a label without them reads as all off and is never migrated. A flag only describes
the object: it changes neither the provenance nor what a family learns.

``bbox`` is ``[x, y, width, height]`` relative to the image (0 to 1, origin at the top left), so it does not
depend on the size the image is shown at. ``class`` is the stable class id, never a name.

The client sends the whole list of boxes of one image (what it shows after an edit); ``merge_boxes`` turns
it into the stored list:

- A box whose id the label already has keeps its provenance, its time and its ``from`` when nothing changed.
  When its class or geometry changed, a box a person drew stays ``human`` (or ``corrected``), and a box that
  came from a model (``confirmed`` or ``accepted_batch``) becomes ``corrected``.
- A box with a new id (or no id, which gets the next ``o<n>``) is stored with the provenance the client sent
  (``human`` by default); it must be one that can be a label.
- Coordinates are clamped to the image and rounded to 1e-6. A box with a side of zero, negative or under one
  pixel of the image is ``box_degenerate``; a box with nothing left inside the image is ``box_outside``;
  anything that is not four finite numbers, or an id used twice, is ``box_invalid``.
- Objects of another kind (polygons, masks) are kept as they are.

Boxes that came with an imported dataset are ``human`` with ``via: import`` (a person chose the mapping of the
names to classes), or are kept to measure in the ``reference`` block of the label (``reference_objects``:
``{id, kind, class, bbox}`` with ids ``r1``, ``r2``...). ``clean_import`` checks what an import found and says
why a box went (the import is never refused for one bad box); ``object_signature`` compares two sets of boxes
whatever their order and ids.

``dataset_item`` gives the line of the dataset view a family of boxes reads (family contract 2.3.1): the
support boxes, ``complete`` and ``absent``. Missing boxes are unknown unless the image is complete or the
class is absent.
"""

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace

from continuous_learning.core.errors_labels import BoxDegenerate, BoxInvalid, BoxOutside
from continuous_learning.core.storage import JsonObject
from continuous_learning.labeling.classes.constants import (
    ACCEPTED_BATCH,
    CONFIRMED,
    CORRECTED,
    DIGITS,
    REVIEWED_SOURCES,
)
from continuous_learning.projects.project_models import next_object_id

BOX = "box"
REFERENCE_PREFIX = "r"  # ids of the boxes of a reference label

SAME_PIXELS = 1.0  # a box that moved less than this on every side is the same box (rounding of a format)
# A model made these: an edit by a person turns them into ``corrected``.
FROM_MODEL: frozenset[str] = frozenset({CONFIRMED, ACCEPTED_BATCH})

FLAGS: tuple[str, ...] = ("occluded", "truncated", "difficult")  # the flags of a box or a polygon

BBox = tuple[float, float, float, float]


def flags_of(item: Mapping[str, object]) -> frozenset[str]:
    """Read the flags that are on in a stored box or polygon.

    Args:
        item: a stored object (a missing flag is off).

    Returns:
        The names among ``FLAGS`` whose value is true.
    """
    return frozenset(name for name in FLAGS if item.get(name) is True)


def with_flags(data: JsonObject, flags: Iterable[str]) -> JsonObject:
    """Give an object the flags that are on and none of the others.

    Args:
        data: a stored object.
        flags: the flags that are on (names outside ``FLAGS`` are ignored).

    Returns:
        A copy of ``data`` with ``occluded``, ``truncated`` and ``difficult`` set to true for those on and
        absent for those off.
    """
    on = set(flags)
    out = {key: value for key, value in data.items() if key not in FLAGS}
    out.update({name: True for name in FLAGS if name in on})
    return out


@dataclass(frozen=True)
class BoxInput:
    """A box as the client sends it.

    Attributes:
        box_id: the id of the box in the label, or None for a new box.
        class_id: the stable class id.
        bbox: ``x, y, width, height`` relative to the image.
        source: the provenance of a new box (ignored for a box the label already has).
        via: where a new box came from when it is not drawn (``import``), else None.
        flags: the flags that are on (names among ``FLAGS``); None keeps those the stored box has.
    """

    box_id: str | None
    class_id: str
    bbox: Sequence[float]
    source: str = "human"
    via: str | None = None
    flags: frozenset[str] | None = None


def clean_bbox(bbox: Sequence[float], index: int, width: int, height: int) -> BBox:
    """Check a box and clamp it to the image.

    Args:
        bbox: ``x, y, width, height`` relative to the image.
        index: the position of the box in the request (for the error).
        width: the width of the image in pixels.
        height: the height of the image in pixels.

    Returns:
        The box clamped to the image, rounded to 1e-6.

    Raises:
        BoxInvalid: if it is not four finite numbers.
        BoxDegenerate: if a side is zero, negative or under one pixel of the image.
        BoxOutside: if nothing of it is inside the image.
    """
    numbers = all(isinstance(value, int | float) and not isinstance(value, bool) for value in bbox)
    if len(bbox) != 4 or not numbers or not all(math.isfinite(value) for value in bbox):
        raise BoxInvalid(index)
    x, y, w, h = (float(value) for value in bbox)
    if w <= 0 or h <= 0:
        raise BoxDegenerate(index)
    left, top = max(0.0, x), max(0.0, y)
    right, bottom = min(1.0, x + w), min(1.0, y + h)
    if right <= left or bottom <= top:
        raise BoxOutside(index)
    if (right - left) * max(width, 1) < 1 or (bottom - top) * max(height, 1) < 1:
        raise BoxDegenerate(index)
    return (
        round(left, DIGITS),
        round(top, DIGITS),
        round(right - left, DIGITS),
        round(bottom - top, DIGITS),
    )


def box_json(
    box_id: str,
    class_id: str,
    bbox: BBox,
    source: str,
    at: str,
    via: str | None = None,
    flags: Iterable[str] = (),
) -> JsonObject:
    """Build the stored shape of a box.

    Args:
        box_id: the id.
        class_id: the class id.
        bbox: the clamped box.
        source: the provenance.
        at: when it was drawn or last changed, ISO 8601 UTC.
        via: ``import`` for a box that came with an imported dataset, else None (nothing is stored).
        flags: the flags that are on (only those are stored).

    Returns:
        The JSON object (``via`` and the flags only when set).
    """
    data: JsonObject = {
        "id": box_id,
        "kind": BOX,
        "class": class_id,
        "bbox": list(bbox),
        "source": source,
        "at": at,
    }
    if via is not None:
        data["via"] = via
    return with_flags(data, flags)


def merge_boxes(
    stored: Sequence[JsonObject], incoming: Sequence[BoxInput], width: int, height: int, stamp: str
) -> tuple[JsonObject, ...]:
    """Turn the boxes a client sent into the stored objects of the image.

    Args:
        stored: the objects of the label now (boxes and other kinds).
        incoming: every box of the image after the edit, in display order.
        width: the width of the image in pixels.
        height: the height of the image in pixels.
        stamp: the time of the write.

    Returns:
        The objects of other kinds as they were, then the boxes in the order sent.

    Raises:
        BoxInvalid: if a box is not four finite numbers or an id is used twice.
        BoxDegenerate: if a box has no area.
        BoxOutside: if a box is outside the image.
    """
    before = {str(item["id"]): item for item in stored if item.get("kind") == BOX and "id" in item}
    others = [item for item in stored if item.get("kind") != BOX]
    seen: set[str] = set()
    for index, item in enumerate(incoming):
        if item.box_id is not None and (item.box_id in seen or not item.box_id):
            raise BoxInvalid(index)
        seen.add(item.box_id or "")
    taken = set(before) | seen
    boxes: list[JsonObject] = []
    for index, item in enumerate(incoming):
        bbox = clean_bbox(item.bbox, index, width, height)
        old = before.get(item.box_id) if item.box_id is not None else None
        if old is None:
            box_id = item.box_id if item.box_id is not None else next_object_id(taken)
            taken.add(box_id)
            boxes.append(
                box_json(box_id, item.class_id, bbox, item.source, stamp, item.via, item.flags or ())
            )
            continue
        if old.get("class") == item.class_id and [float(v) for v in old.get("bbox", [])] == list(bbox):
            # Only a flag may differ: it describes the box, so the provenance and the time stay.
            flags = flags_of(old) if item.flags is None else item.flags
            boxes.append(with_flags(old, flags) if flags_of(old) != flags else dict(old))
            continue
        source = str(old.get("source"))
        changed = box_json(
            str(old["id"]),
            item.class_id,
            bbox,
            CORRECTED if source in FROM_MODEL else source,
            stamp,
            flags=flags_of(old) if item.flags is None else item.flags,
        )
        if "from" in old:
            changed["from"] = old["from"]
        boxes.append(changed)
    return (*others, *boxes)


def clean_import(
    items: Sequence[BoxInput], width: int, height: int
) -> tuple[list[BoxInput], list[tuple[int, str]]]:
    """Check the boxes an imported dataset gave an image: keep the good ones and say why the others went.

    A box is clamped to the image as ``clean_bbox`` does; one that cannot be kept is not an error of the
    import but a refused box, reported with its code.

    Args:
        items: the boxes found, ``bbox`` relative to the image.
        width: the width of the image in pixels.
        height: the height of the image in pixels.

    Returns:
        The boxes that stay (clamped, in the order found) and ``(position, code)`` of each refused one, the
        code being ``box_invalid``, ``box_degenerate`` or ``box_outside``.
    """
    kept: list[BoxInput] = []
    refused: list[tuple[int, str]] = []
    for index, item in enumerate(items):
        try:
            bbox = clean_bbox(item.bbox, index, width, height)
        except (BoxInvalid, BoxDegenerate, BoxOutside) as error:
            refused.append((index, error.code))
            continue
        kept.append(replace(item, bbox=bbox))
    return kept, refused


def signature(boxes: Iterable[tuple[str, Sequence[float]]]) -> tuple[tuple[str, tuple[float, ...]], ...]:
    """Make the boxes of an image comparable whatever their order and ids.

    Args:
        boxes: ``(class id, bbox)`` of each box.

    Returns:
        The boxes sorted, with the coordinates as stored (rounded to 1e-6).
    """
    return tuple(sorted((class_id, tuple(round(float(v), DIGITS) for v in bbox)) for class_id, bbox in boxes))


def object_signature(objects: Iterable[JsonObject]) -> tuple[tuple[str, tuple[float, ...]], ...]:
    """Make the boxes among the objects of a label comparable (see ``signature``).

    Args:
        objects: the objects of a label (or of a reference).

    Returns:
        The signature of the boxes; other kinds of object are left out.
    """
    return signature((str(item["class"]), item["bbox"]) for item in objects if item.get("kind") == BOX)


def same_boxes(
    first: Iterable[JsonObject],
    second: Iterable[JsonObject],
    width: int,
    height: int,
    pixels: float = SAME_PIXELS,
) -> bool:
    """Tell whether two labels hold the same boxes, up to the rounding of a format (``SAME_PIXELS``).

    Each box of one must pair with a box of the other of the same class whose coordinates are all within
    ``pixels`` of its own; other kinds of object are left out.

    Args:
        first: the objects of one label.
        second: the objects of the other.
        width: the width of the image in pixels.
        height: the height of the image in pixels.
        pixels: how far a coordinate may move and still be the same.

    Returns:
        True when the boxes pair one to one.
    """
    left, right = object_signature(first), list(object_signature(second))
    if len(left) != len(right):
        return False
    scale = (width, height, width, height)
    for class_id, bbox in left:
        match = next(
            (
                number
                for number, (other_class, other) in enumerate(right)
                if other_class == class_id
                and all(abs(a - b) * size <= pixels for a, b, size in zip(bbox, other, scale, strict=True))
            ),
            None,
        )
        if match is None:
            return False
        right.pop(match)
    return True


def reference_objects(items: Sequence[BoxInput], width: int, height: int) -> tuple[JsonObject, ...]:
    """Build the boxes of a reference label: ``{id, kind, class, bbox}`` with ids ``r1``, ``r2``...

    A reference box has no provenance and no time: it is what the dataset says, kept to measure.
    Its flags stay.

    Args:
        items: the boxes, ``bbox`` relative to the image.
        width: the width of the image in pixels.
        height: the height of the image in pixels.

    Returns:
        The boxes in the order given, clamped to the image.

    Raises:
        BoxInvalid: if a box is not four finite numbers.
        BoxDegenerate: if a box has no area.
        BoxOutside: if a box is outside the image.
    """
    return tuple(
        with_flags(
            {
                "id": f"{REFERENCE_PREFIX}{index + 1}",
                "kind": BOX,
                "class": item.class_id,
                "bbox": list(clean_bbox(item.bbox, index, width, height)),
            },
            item.flags or (),
        )
        for index, item in enumerate(items)
    )


def box_counts(objects: Sequence[JsonObject]) -> tuple[tuple[str, int], ...]:
    """Count the boxes of each class.

    Args:
        objects: the objects of a label.

    Returns:
        ``(class id, number of boxes)`` in the order the classes first appear.
    """
    counts: dict[str, int] = {}
    for item in objects:
        if item.get("kind") == BOX:
            class_id = str(item.get("class"))
            counts[class_id] = counts.get(class_id, 0) + 1
    return tuple(counts.items())


def held_counts(objects: Sequence[JsonObject]) -> tuple[tuple[str, int], ...]:
    """Count, per class, the boxes that are not examples: a model made them and nobody chose them as one.

    Args:
        objects: the objects of a label.

    Returns:
        ``(class id, number of boxes)`` in the order the classes first appear; empty when every box is an
        example (``dataset_item`` keeps the others).
    """
    counts: dict[str, int] = {}
    for item in objects:
        if item.get("kind") == BOX and item.get("source") not in REVIEWED_SOURCES and not opted_in(item):
            class_id = str(item.get("class"))
            counts[class_id] = counts.get(class_id, 0) + 1
    return tuple(counts.items())


def opted_in(box: JsonObject) -> bool:
    """Tell whether a bulk-accepted box was explicitly chosen as an example ("Also use as examples").

    Args:
        box: a stored box.

    Returns:
        True only for an ``accepted_batch`` box with ``use_as_example: true``; the flag on any other box
        means nothing (a person's box is already an example, a plain model box never is).
    """
    return box.get("source") == "accepted_batch" and box.get("use_as_example") is True


def is_example(box: JsonObject, allowed: frozenset[str] = REVIEWED_SOURCES) -> bool:
    """Tell whether a box of a label is an example that learning learns from.

    Args:
        box: a stored box.
        allowed: the provenances that are part of the support.

    Returns:
        True for a box whose provenance is allowed, or a bulk-accepted box chosen as an example.
    """
    return box.get("source") in allowed or opted_in(box)


def dataset_item(
    image_id: str,
    objects: Sequence[JsonObject],
    complete: bool,
    absent: Sequence[str],
    allowed: frozenset[str],
) -> JsonObject | None:
    """Build the line of the dataset view of one image for a family of boxes (docs/models/README.md 2.3.1).

    Only boxes whose provenance is part of the support go in. ``complete`` says that every object is drawn,
    so it holds only when no box of the image was left out: an image with a bulk-accepted box that is not used
    as an example loses ``complete`` (its object would become background). ``absent`` is kept as it is (an
    absent class has no box). An image with no box, no ``complete`` and no ``absent`` is unknown: it is not in
    the view, so it is never a negative.

    Args:
        image_id: the image id.
        objects: the objects of its label.
        complete: the ``complete`` mark of its label.
        absent: the classes marked "not here".
        allowed: the provenances that are part of the support.

    Returns:
        ``{"image_id", "objects": [{"kind", "class", "bbox"}], "absent", "complete"}``, or None for an
        unknown image.
    """
    boxes = [item for item in objects if item.get("kind") == BOX]
    kept = [item for item in boxes if is_example(item, allowed)]
    whole = complete and len(kept) == len(boxes)
    if not kept and not whole and not absent:
        return None
    return {
        "image_id": image_id,
        "objects": [{"kind": BOX, "class": str(item["class"]), "bbox": list(item["bbox"])} for item in kept],
        "absent": list(absent),
        "complete": whole,
    }
