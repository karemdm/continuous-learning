"""The outlines of the boxes, polygons and masks of many images at once, light enough to draw on thumbnails.

``GET /api/projects/{id}/types/{type}/outlines?ids=a,b`` gives, for each image of the list, its objects in
paint order: the class id and the kind, with the ``bbox`` of a box or a mask and the outer ring of a polygon.
Values are relative to the image (0 to 1) and rounded; a long ring keeps every n-th vertex, and an image keeps
its first ``OBJECTS_MAX`` objects. An id the project does not list is left out, so a grid that has just lost
an image still gets the others.
"""

from fastapi import APIRouter, Query
from pydantic import BaseModel

from continuous_learning.core.errors_data import ImageNotFound
from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.web.api.deps import LabelsDep
from continuous_learning.web.api.images.images_views import parse_ids
from continuous_learning.web.api.projects.projects_api import TYPE_PATH

router = APIRouter(prefix="/api")

OBJECTS_MAX = 100  # the most objects drawn on one thumbnail
POINTS_MAX = 48  # the most vertices of one ring on a thumbnail
DIGITS = 4  # a thumbnail never needs more precision


class OutlineOut(BaseModel):
    """One object of an image, as a thumbnail draws it."""

    class_id: str
    kind: str
    bbox: list[float] | None = None
    points: list[list[float]] | None = None


class OutlinesOut(BaseModel):
    """The objects of each image asked for, by image id."""

    items: dict[str, list[OutlineOut]]


def thin_ring(points: list[list[float]]) -> list[list[float]]:
    """Keep at most ``POINTS_MAX`` vertices of a ring, evenly spaced, rounded.

    Args:
        points: the vertices, relative to the image.

    Returns:
        The vertices kept.
    """
    step = max(1, -(-len(points) // POINTS_MAX))
    return [[round(float(x), DIGITS), round(float(y), DIGITS)] for x, y in points[::step]]


def outline_of(item: dict[str, object]) -> OutlineOut | None:
    """Give the outline of one stored object.

    Args:
        item: the object as the label file keeps it (``kind``, ``class``, ``bbox`` or ``points``).

    Returns:
        The outline, or None for an object with nothing to draw.
    """
    kind = str(item.get("kind", ""))
    class_id = str(item.get("class", ""))
    points = item.get("points")
    if kind == "polygon" and isinstance(points, list) and len(points) >= 3:
        return OutlineOut(class_id=class_id, kind=kind, points=thin_ring(points))
    bbox = item.get("bbox")
    if isinstance(bbox, list) and len(bbox) == 4:
        return OutlineOut(class_id=class_id, kind=kind, bbox=[round(float(value), DIGITS) for value in bbox])
    return None


@router.get(TYPE_PATH + "/outlines")
def get_outlines(
    project_id: str, annotation_type: str, labels: LabelsDep, ids: str | None = Query(default=None)
) -> OutlinesOut:
    """Read the outlines of the objects of the images asked for.

    Args:
        project_id: the project id.
        annotation_type: the annotation type id.
        labels: the label store.
        ids: the comma list of image ids (required, at most what the ``ids`` filter of the image list takes).

    Returns:
        The outlines by image id; an image with no object has an empty list; 422 ``invalid_request`` without
        ``ids``; 404 for a project or type that is not there.
    """
    wanted = parse_ids(ids)
    if not wanted:
        raise InvalidRequest("ids")
    items: dict[str, list[OutlineOut]] = {}
    for image_id in wanted:
        try:
            record = labels.get(project_id, image_id, annotation_type=annotation_type)
        except ImageNotFound:
            continue
        drawn = (outline_of(item) for item in record.objects[:OBJECTS_MAX])
        items[image_id] = [outline for outline in drawn if outline is not None]
    return OutlinesOut(items=items)
