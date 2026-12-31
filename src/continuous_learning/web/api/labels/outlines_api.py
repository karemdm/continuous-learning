"""The outlines of the boxes, polygons and masks of many images at once, light enough to draw on thumbnails.

``GET /api/projects/{id}/types/{type}/outlines?ids=a,b`` gives, for each image of the list, its objects in
paint order: the class id and the kind, with the ``bbox`` of a box or a mask and the outer ring of a polygon,
then the guesses of a model nobody answered yet, marked ``suggested`` with their ``level`` and ``score`` (null
for the hard masks of a version without scores). An image kept to measure that no person has seen gives no
guess at all (neither its outline, its level nor their number), so a thumbnail never tells what the model said
there before the measure. A mask or a
region (a label or a suggestion) also gives ``rings``: its pixels traced on a grid of at most ``MASK_GRID``
cells a side, the outer ring and the holes of each part, so a thumbnail fills the pixels and not only the box
around them. Values are relative to the image (0 to 1) and rounded; a long ring keeps every n-th vertex, and
an image keeps its first ``OBJECTS_MAX`` outlines, and ``guesses`` gives the real number of its pending
suggestions, drawn or not. An id the project does not list is left out, so a grid
that has just lost an image still gets the others.
"""

from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import chain, islice
from pathlib import Path

import numpy as np
from fastapi import APIRouter, Query
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from continuous_learning.core.errors_data import ImageNotFound
from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.core.storage import JsonObject
from continuous_learning.labeling.classes.constants import SHAPE_TYPES
from continuous_learning.labeling.classes.label_index import READ_THREADS
from continuous_learning.labeling.labels import Labels
from continuous_learning.labeling.shapes.geometry import mask_to_polygons
from continuous_learning.labeling.shapes.mask_files import resolve
from continuous_learning.labeling.shapes.mask_review import KINDS
from continuous_learning.web.api.deps import LabelsDep
from continuous_learning.web.api.images.images_views import parse_ids
from continuous_learning.web.api.labels.mask_suggestions import version_gives_scores
from continuous_learning.web.api.projects.projects_api import TYPE_PATH

router = APIRouter(prefix="/api")

OBJECTS_MAX = 100  # the most objects drawn on one thumbnail
POINTS_MAX = 48  # the most vertices of one ring on a thumbnail
DIGITS = 4  # a thumbnail never needs more precision
MASK_GRID = 96  # the most cells of the longest side of the grid a mask is traced on
TRACED_MAX = 2048  # the traced masks kept in memory (a mask file never changes: a new mask gets a new name)


class OutlineOut(BaseModel):
    """One object of an image, as a thumbnail draws it."""

    class_id: str
    kind: str
    bbox: list[float] | None = None
    points: list[list[float]] | None = None
    rings: list[list[list[float]]] | None = None
    suggested: bool = False
    level: str | None = None  # how sure the model is of a suggestion (likely, uncertain, dont_know)
    score: float | None = None  # the model score of a suggestion (null on an image kept to measure)


class OutlinesOut(BaseModel):
    """The objects of each image asked for, by image id, and how many suggestions each one waits on."""

    items: dict[str, list[OutlineOut]]
    guesses: dict[str, int]


def thin_ring(points: list[list[float]]) -> list[list[float]]:
    """Keep at most ``POINTS_MAX`` vertices of a ring, evenly spaced, rounded.

    Args:
        points: the vertices, relative to the image.

    Returns:
        The vertices kept.
    """
    step = max(1, -(-len(points) // POINTS_MAX))
    return [[round(float(x), DIGITS), round(float(y), DIGITS)] for x, y in points[::step]]


@lru_cache(maxsize=TRACED_MAX)
def traced_mask(path: Path) -> tuple[tuple[tuple[float, float], ...], ...]:
    """Trace the PNG of a mask on a grid of at most ``MASK_GRID`` cells a side.

    A cell is set when any pixel under it is set, so a thin part stays in sight on a thumbnail.

    Args:
        path: the 1-bit PNG of the mask.

    Returns:
        The outer ring and the holes of each part, relative to the image; empty when the file cannot be read.
    """
    try:
        with Image.open(path) as image:
            width, height = image.size
            scale = min(1.0, MASK_GRID / max(width, height, 1))
            size = (max(1, round(width * scale)), max(1, round(height * scale)))
            cells = np.asarray(image.convert("L").resize(size, Image.Resampling.BOX)) > 0
    except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError):
        return ()
    return tuple(ring for polygon in mask_to_polygons(cells) for ring in (polygon.points, *polygon.holes))


def mask_rings(folder: Path, image_id: str, item: dict[str, object]) -> list[list[list[float]]] | None:
    """Give the traced rings of a mask or a region, each with at most ``POINTS_MAX`` vertices.

    Args:
        folder: the folder of the project.
        image_id: the image the object belongs to.
        item: the object or the suggestion as the label file keeps it.

    Returns:
        The rings; None for another kind, a missing ``png`` or a file that cannot be read.
    """
    stored = item.get("png")
    if item.get("kind") not in KINDS or not isinstance(stored, str):
        return None
    path = resolve(folder, image_id, stored)
    rings = traced_mask(path) if path is not None else ()
    return [thin_ring([list(point) for point in ring]) for ring in rings] or None


def outline_of(
    item: dict[str, object],
    suggested: bool = False,
    rings: list[list[list[float]]] | None = None,
    no_score: bool = False,
) -> OutlineOut | None:
    """Give the outline of one stored object or suggestion.

    Args:
        item: the object as the label file keeps it (``kind``, ``class``, ``bbox`` or ``points``).
        suggested: True for a guess of a model, which a thumbnail draws apart from the labels (dashed by its
            ``level``, with its ``score`` in the tooltip).
        rings: the traced pixels of a mask or a region (``mask_rings``).
        no_score: True to leave the score of a suggestion out (hard masks).

    Returns:
        The outline, or None for an object with nothing to draw.
    """
    kind = str(item.get("kind", ""))
    class_id = str(item.get("class", ""))
    stated = item.get("level")
    level = stated if suggested and isinstance(stated, str) else None
    found = item.get("score")
    score = float(found) if suggested and not no_score and isinstance(found, (int, float)) else None
    points = item.get("points")
    if kind == "polygon" and isinstance(points, list) and len(points) >= 3:
        return OutlineOut(
            class_id=class_id,
            kind=kind,
            points=thin_ring(points),
            suggested=suggested,
            level=level,
            score=score,
        )
    bbox = item.get("bbox")
    if isinstance(bbox, list) and len(bbox) == 4:
        rounded = [round(float(value), DIGITS) for value in bbox]
        return OutlineOut(
            class_id=class_id,
            kind=kind,
            bbox=rounded,
            rings=rings,
            suggested=suggested,
            level=level,
            score=score,
        )
    return None


def outlines_of(
    objects: Iterable[JsonObject],
    suggestions: Iterable[JsonObject],
    folder: Path | None = None,
    image_id: str = "",
    no_score: bool = False,
) -> list[OutlineOut]:
    """Give the outlines of an image: its objects, then its pending suggestions, at most ``OBJECTS_MAX``.

    Args:
        objects: the objects of the label, in paint order.
        suggestions: the guesses of a model still waiting for an answer.
        folder: the folder of the project, to trace the masks (None draws a mask as its box).
        image_id: the image.
        no_score: True to leave the scores of the suggestions out (``outline_of``).

    Returns:
        The outlines to draw.
    """
    tagged = chain(((item, False) for item in objects), ((item, True) for item in suggestions))
    drawn = (
        outline_of(item, guess, mask_rings(folder, image_id, item) if folder is not None else None, no_score)
        for item, guess in tagged
    )
    return list(islice((outline for outline in drawn if outline is not None), OBJECTS_MAX))


def image_outlines(
    labels: Labels, project_id: str, annotation_type: str, folder: Path, image_id: str
) -> tuple[str, list[OutlineOut], int] | None:
    """Read the label of one image and give its outlines.

    Args:
        labels: the label store.
        project_id: the project id.
        annotation_type: the annotation type id.
        folder: the folder of the project, to trace the masks.
        image_id: the image.

    Returns:
        The image id, its outlines and the number of its pending suggestions (none on an image kept to measure
        that no person has seen); None for an image the project does not list.
    """
    try:
        record = labels.get(project_id, image_id, annotation_type=annotation_type)
    except ImageNotFound:
        return None
    guesses = [] if record.reference_hidden() else record.suggestions  # the measure on it stays blind
    model = guesses[0].get("model") if guesses else None
    shaped = annotation_type in SHAPE_TYPES and isinstance(model, int)
    hard = shaped and version_gives_scores(folder, model) is False  # hard masks have no score
    drawn = outlines_of(record.objects, guesses, folder, image_id, hard)
    return image_id, drawn, len(guesses)


@router.get(TYPE_PATH + "/outlines")
def get_outlines(
    project_id: str, annotation_type: str, labels: LabelsDep, ids: str | None = Query(default=None)
) -> OutlinesOut:
    """Read the outlines of the objects of the images asked for.

    The label files are read on ``READ_THREADS`` threads: the time of a page not read for a while goes into
    opening the files, one per image, not into the CPU.

    Args:
        project_id: the project id.
        annotation_type: the annotation type id.
        labels: the label store.
        ids: the comma list of image ids (required, at most what the ``ids`` filter of the image list takes).

    Returns:
        The outlines and the suggestion counts by image id; an image with no object has an empty list; 422
        ``invalid_request`` without ``ids``; 404 for a project or type that is not there.
    """
    wanted = parse_ids(ids)
    if not wanted:
        raise InvalidRequest("ids")
    folder = labels.projects.path_of(project_id)
    with ThreadPoolExecutor(READ_THREADS, thread_name_prefix="outlines") as pool:
        read = pool.map(
            lambda image_id: image_outlines(labels, project_id, annotation_type, folder, image_id), wanted
        )
        found = [entry for entry in read if entry is not None]
    return OutlinesOut(
        items={image_id: drawn for image_id, drawn, _ in found},
        guesses={image_id: count for image_id, _, count in found},
    )
