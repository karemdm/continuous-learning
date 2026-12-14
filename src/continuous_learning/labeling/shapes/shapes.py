"""The polygons and masks of a label: items, merging, dataset views and the objects of an import.

The ``segmentation`` annotation type keeps two kinds of item in ``objects`` (see ``labels.py``)::

    {"id": "o1", "kind": "polygon", "class": "c003", "points": [[0.1, 0.2], [0.4, 0.2], [0.3, 0.6]],
     "holes": [[[0.2, 0.3], [0.3, 0.3], [0.25, 0.4]]], "source": "human", "at": "2026-12-01T10:00:00+00:00"}
    {"id": "o2", "kind": "mask", "class": "c005", "png": "masks/a1b2c3d4e5f60718/o2-3f9a1c2b.png",
     "bbox": [0.5, 0.1, 0.2, 0.3], "area": 0.031, "source": "human", "at": "2026-12-01T10:00:00+00:00"}

- A **polygon** has its vertices relative to the image (0 to 1, origin at the top left), like a box; ``holes``
  (only when there are) are rings cut out of it. Vertices are clamped to the image and rounded to 1e-6.
- A **mask** is a 1-bit PNG of the size of the image, one file per object (``mask_files.py``). Its name ends
  with a hash of its pixels (``mask_pixels.py``), so a changed mask is a new file and the label file never
  points at a half-written one. ``bbox`` and ``area`` (the share of the pixels of the image) let a list show
  and count it without reading the PNG. A client sends a mask as run-length or as a PNG.

A semantic type reads its objects as regions: ``class_map`` paints the objects in order, so where two
overlap the later one wins and each pixel has one class.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from continuous_learning.core.errors_labels import MaskInvalid, ShapeDegenerate, ShapeInvalid
from continuous_learning.core.storage import JsonObject
from continuous_learning.labeling.boxes.boxes import CORRECTED, FROM_MODEL, flags_of, next_id, with_flags
from continuous_learning.labeling.shapes.geometry import Mask, Polygon, clean_ring
from continuous_learning.labeling.shapes.mask_files import relative_path, resolve
from continuous_learning.labeling.shapes.mask_pixels import encode_png, mask_extent, mask_name

HUMAN = "human"


IMPORT = "import"  # ``via`` of an object that came with an imported dataset


POLYGON = "polygon"


MASK = "mask"


SHAPE_KINDS: frozenset[str] = frozenset({POLYGON, MASK})


HOLES_MAX = 500  # holes of one polygon


TOLERANCE_MAX = 20.0  # pixels: the largest tolerance a request may ask for


@dataclass(frozen=True)
class ShapeInput:
    """A polygon or a mask as the client sends it.

    Attributes:
        shape_id: the id of the object in the label, or None for a new object.
        class_id: the stable class id.
        kind: ``polygon`` or ``mask``.
        points: the vertices of a polygon as sent (``[[x, y], ...]`` relative to the image).
        holes: the rings cut out of a polygon, as sent.
        mask: the pixels of a new or changed mask; None keeps the stored file of the mask with this id.
        source: the provenance of a new object.
        via: ``import`` for an object that came with an imported dataset, else None.
        flags: the flags that are on (names among ``FLAGS``); only a polygon keeps them;
            None keeps those the stored object has.
    """

    shape_id: str | None
    class_id: str
    kind: str
    points: object = None
    holes: object = ()
    mask: Mask | None = None
    source: str = HUMAN
    via: str | None = None
    flags: frozenset[str] | None = None


@dataclass(frozen=True)
class MergedShapes:
    """What ``merge_shapes`` gives: the stored objects and the mask files to write before the label.

    Attributes:
        objects: the objects of the label after the edit.
        files: the PNG of each new mask file by name (``shapes.mask_name``).
    """

    objects: tuple[JsonObject, ...]
    files: dict[str, bytes]


def polygon_of(item: JsonObject) -> Polygon:
    """Read the polygon of a stored object.

    Args:
        item: an object of kind ``polygon``.

    Returns:
        Its polygon, relative to the image.
    """
    points = tuple((float(x), float(y)) for x, y in item.get("points", []))
    holes = tuple(tuple((float(x), float(y)) for x, y in ring) for ring in item.get("holes", []))
    return Polygon(points, holes)


def shape_dataset_item(
    project_dir: Path,
    image_id: str,
    objects: Sequence[JsonObject],
    complete: bool,
    absent: Sequence[str],
    flagged: bool = False,
) -> JsonObject | None:
    """Build the line of the dataset view of one image for a family of masks (docs/models/README.md 2.4).

    Every polygon and mask of the label is part of the support (a reference lives apart and is never read
    here). A mask carries the absolute path of its PNG, so the worker never opens the project folder. An image
    with no object, no ``complete`` and no ``absent`` is unknown: it is not in the view, so it is never a
    negative.

    Args:
        project_dir: the folder of the project.
        image_id: the image id.
        objects: the objects of its label.
        complete: the ``complete`` mark of its label.
        absent: the classes marked "not here".
        flagged: add ``"difficult": true`` to the polygons flagged difficult (a measure reads it; a training
            never does).

    Returns:
        ``{"image_id", "objects", "absent", "complete"}`` with ``{kind, class, points, holes}`` per polygon
        and ``{kind, class, png}`` per mask, or None for an unknown image. A mask whose file is not where the
        label says is left out and the image loses ``complete`` (its object would become background).
    """
    kept: list[JsonObject] = []
    whole = complete
    for item in objects:
        kind = item.get("kind")
        if kind == POLYGON:
            polygon: JsonObject = {
                "kind": POLYGON,
                "class": str(item["class"]),
                "points": [list(point) for point in item.get("points", [])],
                "holes": [[list(point) for point in ring] for ring in item.get("holes", [])],
            }
            if flagged and item.get("difficult") is True:
                polygon["difficult"] = True
            kept.append(polygon)
        elif kind == MASK:
            path = resolve(project_dir, image_id, str(item.get("png", "")))
            if path is None or not path.is_file():
                whole = False
                continue
            kept.append({"kind": MASK, "class": str(item["class"]), "png": str(path)})
    if not kept and not whole and not absent:
        return None
    return {"image_id": image_id, "objects": kept, "absent": list(absent), "complete": whole}


def shape_counts(objects: Sequence[JsonObject]) -> tuple[tuple[str, int], ...]:
    """Count the polygons and masks of each class.

    Args:
        objects: the objects of a label.

    Returns:
        ``(class id, number of objects)`` in the order the classes first appear.
    """
    counts: dict[str, int] = {}
    for item in objects:
        if item.get("kind") in SHAPE_KINDS:
            class_id = str(item.get("class"))
            counts[class_id] = counts.get(class_id, 0) + 1
    return tuple(counts.items())


def class_map(layers: Sequence[tuple[int, Mask]], width: int, height: int) -> NDArray[np.int32]:
    """Paint the objects of a semantic type into one class per pixel: a later object wins where they overlap.

    Args:
        layers: ``(class number, mask)`` of each object, in the order of the label (numbers from 1).
        width: the width of the image in pixels.
        height: the height of the image in pixels.

    Returns:
        ``(height, width)`` class numbers, 0 where no object is.
    """
    painted = np.zeros((height, width), dtype=np.int32)
    for number, mask in layers:
        painted[mask] = number
    return painted


def shape_geometry(
    item: ShapeInput,
    index: int,
    shape_id: str,
    old: JsonObject | None,
    image_id: str,
    width: int,
    height: int,
) -> tuple[JsonObject, tuple[str, bytes] | None]:
    """Check the geometry of one object a client sent and give its stored keys.

    Args:
        item: the object as sent.
        index: its position in the request (for the errors).
        shape_id: its id.
        old: the stored object with that id, or None.
        image_id: the image id (the folder of the mask files).
        width: the width of the image in pixels.
        height: the height of the image in pixels.

    Returns:
        ``points`` (and ``holes``) of a polygon, or ``png``, ``bbox`` and ``area`` of a mask; and the mask
        file to write (name and bytes), None when no file is new.

    Raises:
        ShapeInvalid: if the kind is unknown, a polygon is not pairs of numbers or has too many holes, or a
            mask without pixels is not a stored mask of that id.
        ShapeDegenerate: if the object has no area.
        MaskInvalid: if the pixels of a mask are not of the size of the image.
    """
    if item.kind == POLYGON:
        holes = item.holes
        if not isinstance(holes, Sequence) or isinstance(holes, str) or len(holes) > HOLES_MAX:
            raise ShapeInvalid(index)
        ring = clean_ring(item.points, index, width, height)
        geometry: JsonObject = {"points": [list(point) for point in ring]}
        if holes:
            geometry["holes"] = [
                [list(point) for point in clean_ring(hole, index, width, height)] for hole in holes
            ]
        return geometry, None
    if item.kind != MASK:
        raise ShapeInvalid(index)
    if item.mask is None:
        if old is None or old.get("kind") != MASK:
            raise ShapeInvalid(index)
        return {key: old[key] for key in ("png", "bbox", "area") if key in old}, None
    if item.mask.shape != (height, width):
        raise MaskInvalid(index)
    if not item.mask.any():
        raise ShapeDegenerate(index)
    name = mask_name(shape_id, item.mask)
    bbox, area = mask_extent(item.mask)
    geometry = {"png": relative_path(image_id, name), "bbox": bbox, "area": area}
    if old is not None and old.get("png") == geometry["png"]:
        return geometry, None
    return geometry, (name, encode_png(item.mask))


def merge_shapes(
    stored: Sequence[JsonObject],
    incoming: Sequence[ShapeInput],
    image_id: str,
    width: int,
    height: int,
    stamp: str,
) -> MergedShapes:
    """Turn the polygons and masks a client sent into the stored objects of the image.

    An object whose id the label already has keeps its provenance, its time and its ``from`` when nothing
    changed; when its class or geometry changed, an object a person made stays ``human`` (or ``corrected``)
    and one that came from a model (``confirmed`` or ``accepted_batch``) becomes ``corrected``. A new object
    (no id gets the next ``o<n>``) is stored with the provenance sent. Objects of another kind are kept.

    Args:
        stored: the objects of the label now.
        incoming: every polygon and mask of the image after the edit, in display (and paint) order.
        image_id: the image id.
        width: the width of the image in pixels.
        height: the height of the image in pixels.
        stamp: the time of the write.

    Returns:
        The objects (those of other kinds first, then the shapes in the order sent) and the mask files to
        write.

    Raises:
        ShapeInvalid: if an id is used twice or an object is not valid.
        ShapeDegenerate: if an object has no area.
        MaskInvalid: if a mask is not of the size of the image.
    """
    before = {str(item["id"]): item for item in stored if item.get("kind") in SHAPE_KINDS and "id" in item}
    others = [item for item in stored if item.get("kind") not in SHAPE_KINDS]
    seen: set[str] = set()
    for index, item in enumerate(incoming):
        if item.shape_id is not None and (item.shape_id in seen or not item.shape_id):
            raise ShapeInvalid(index)
        seen.add(item.shape_id or "")
    taken = set(before) | seen | {str(item.get("id")) for item in others}
    shapes: list[JsonObject] = []
    files: dict[str, bytes] = {}
    for index, item in enumerate(incoming):
        old = before.get(item.shape_id) if item.shape_id is not None else None
        shape_id = item.shape_id
        if shape_id is None:
            shape_id = next_id(taken)
            taken.add(shape_id)
        geometry, written = shape_geometry(item, index, shape_id, old, image_id, width, height)
        if written is not None:
            files[written[0]] = written[1]
        made: JsonObject = {"id": shape_id, "kind": item.kind, "class": item.class_id, **geometry}
        if item.kind != POLYGON:
            flags: frozenset[str] = frozenset()
        elif item.flags is not None:
            flags = item.flags
        else:
            flags = frozenset() if old is None else flags_of(old)
        if old is None:
            made.update({"source": item.source, "at": stamp})
            if item.via is not None:
                made["via"] = item.via
            shapes.append(with_flags(made, flags))
            continue
        same = all(old.get(key) == value for key, value in made.items()) and (
            "holes" in made or "holes" not in old
        )
        if same:  # only a flag may differ: it describes the object, so the provenance and the time stay
            shapes.append(with_flags(old, flags) if flags_of(old) != flags else dict(old))
            continue
        source = str(old.get("source"))
        made.update({"source": CORRECTED if source in FROM_MODEL else source, "at": stamp})
        if "from" in old:
            made["from"] = old["from"]
        shapes.append(with_flags(made, flags))
    return MergedShapes((*others, *shapes), files)


def mask_paths(objects: Sequence[JsonObject]) -> set[str]:
    """Collect the mask files some objects point at.

    Args:
        objects: stored objects (labels, suggestions or a reference).

    Returns:
        The ``png`` of every object that has one, and the ``png`` its ``from`` keeps (the suggestion an answer
        was made from, which Undo gives back).
    """
    found = {str(item["png"]) for item in objects if isinstance(item.get("png"), str)}
    for item in objects:
        origin = item.get("from")
        if isinstance(origin, dict) and isinstance(origin.get("png"), str):
            found.add(str(origin["png"]))
    return found


def kept_shape(item: JsonObject) -> ShapeInput:
    """Give a stored polygon or mask as the client would send it unchanged.

    Args:
        item: a stored object of kind ``polygon`` or ``mask``.

    Returns:
        The input: the vertices of a polygon, no pixels for a mask (its file stays).
    """
    kind = str(item.get("kind"))
    if kind == POLYGON:
        return ShapeInput(
            str(item["id"]),
            str(item["class"]),
            kind,
            points=item.get("points"),
            holes=item.get("holes", ()),
            flags=flags_of(item),
        )
    return ShapeInput(str(item["id"]), str(item["class"]), kind)


def shape_signature(objects: Sequence[JsonObject]) -> tuple[tuple[str, str, str], ...]:
    """Make the polygons and masks among some objects comparable, whatever their ids and provenance.

    Args:
        objects: stored objects (a label or a reference).

    Returns:
        ``(class, kind, geometry)`` of each polygon and mask, sorted: the vertices and holes of a polygon, the
        content hash in the file name of a mask.
    """
    found: list[tuple[str, str, str]] = []
    for item in objects:
        kind = item.get("kind")
        if kind == POLYGON:
            geometry = repr((item.get("points"), item.get("holes", [])))
        elif kind == MASK:
            geometry = str(item.get("png", "")).rsplit("-", 1)[-1]
        else:
            continue
        found.append((str(item.get("class")), str(kind), geometry))
    return tuple(sorted(found))


def as_reference(objects: Sequence[JsonObject]) -> tuple[JsonObject, ...]:
    """Keep the polygons and masks of some objects as a reference: what the dataset says, no provenance.

    Args:
        objects: stored objects.

    Returns:
        Each polygon and mask without ``source``, ``at``, ``via`` and ``from`` (its mask file stays the same).
    """
    dropped = {"source", "at", "via", "from"}
    return tuple(
        {key: value for key, value in item.items() if key not in dropped}
        for item in objects
        if item.get("kind") in SHAPE_KINDS
    )


def as_imported(objects: Sequence[JsonObject], stamp: str) -> tuple[JsonObject, ...]:
    """Turn the polygons and masks of a reference into objects of a label that came with an import.

    Args:
        objects: the objects of a reference.
        stamp: the time of the change.

    Returns:
        Each polygon and mask with ``source: human``, ``via: import`` and the time.
    """
    return tuple({**item, "source": HUMAN, "at": stamp, "via": IMPORT} for item in as_reference(objects))
