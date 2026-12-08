"""The polygons and masks of an image: write them, convert one, read a mask and the regions."""

import base64
import binascii

from fastapi import APIRouter
from fastapi.responses import FileResponse

from continuous_learning.core.errors_data import ImageNotFound
from continuous_learning.core.errors_labels import MaskInvalid, ShapeInvalid
from continuous_learning.labeling.shapes.geometry import Mask
from continuous_learning.labeling.shapes.mask_pixels import decode_png, rle_decode
from continuous_learning.labeling.shapes.shapes import POLYGON, ShapeInput
from continuous_learning.web.api.labels.labels_api import LabelsDep
from continuous_learning.web.api.labels.labels_schemas import (
    LabelOut,
    RegionsOut,
    ShapeConvert,
    ShapeIn,
    ShapesSet,
)
from continuous_learning.web.api.labels.labels_views import label_out
from continuous_learning.web.api.models.auto_learn_state import AfterLabelWrite
from continuous_learning.web.api.projects.projects_api import TYPE_PATH

router = APIRouter(prefix="/api")


def shape_pixels(item: ShapeIn, index: int, width: int, height: int) -> Mask | None:
    """Read the pixels a client sent for a mask.

    Args:
        item: the shape as sent.
        index: its position in the request.
        width: the width of the image in pixels.
        height: the height of the image in pixels.

    Returns:
        The pixels, or None for a polygon or a mask that keeps its stored file.

    Raises:
        ShapeInvalid: if a polygon carries pixels or a mask carries vertices or both ``rle`` and ``png``.
        MaskInvalid: if the pixels cannot be read or are not of the size of the image.
        MaskTooLarge: if the PNG is too large.
    """
    if item.kind == POLYGON:
        if item.rle is not None or item.png is not None or item.points is None:
            raise ShapeInvalid(index)
        return None
    if item.points is not None or item.holes or (item.rle is not None and item.png is not None):
        raise ShapeInvalid(index)
    if item.rle is not None:
        return rle_decode(item.rle, width, height, index)
    if item.png is None:
        return None
    try:
        data = base64.b64decode(item.png, validate=True)
    except (binascii.Error, ValueError) as error:
        raise MaskInvalid(index) from error
    return decode_png(data, width, height, index)


@router.put(TYPE_PATH + "/labels/{image_id}/shapes", dependencies=[AfterLabelWrite])
def put_type_shapes(
    project_id: str, annotation_type: str, image_id: str, body: ShapesSet, labels: LabelsDep
) -> LabelOut:
    """Save every polygon and mask of an image in a segmentation type, with ``complete`` and ``absent``.

    Args:
        project_id: the project id.
        annotation_type: the annotation type id (its label must be a set of polygons and masks).
        image_id: the image id.
        body: the shapes after the edit (paint order), ``complete``, ``absent`` and the ``rev`` seen.
        labels: the label store.

    Returns:
        The label with its new ``rev`` (the same when nothing changed); 409 ``label_conflict`` carries the
        current label of the annotation type when ``rev`` is old; 422 ``shape_invalid``, ``shape_degenerate``,
        ``mask_invalid``, ``absent_has_shapes`` or ``type_not_available``; 413 ``mask_too_large``.

    Raises:
        ImageNotFound: if the project does not list the image.
    """
    record = labels.images.load(project_id).get(image_id)
    if record is None:
        labels.get(project_id, image_id, annotation_type=annotation_type)  # names the project or type first
        raise ImageNotFound(image_id)
    shapes = [
        ShapeInput(
            item.id,
            item.class_id,
            item.kind,
            points=item.points,
            holes=item.holes,
            mask=shape_pixels(item, index, record.width, record.height),
            source=item.source,
        )
        for index, item in enumerate(body.shapes)
    ]
    return label_out(
        labels.set_shapes(
            project_id,
            image_id,
            shapes,
            body.rev,
            annotation_type=annotation_type,
            complete=body.complete,
            absent=body.absent,
        )
    )


@router.post(TYPE_PATH + "/labels/{image_id}/shapes/{object_id}/convert", dependencies=[AfterLabelWrite])
def convert_type_shape(
    project_id: str,
    annotation_type: str,
    image_id: str,
    object_id: str,
    body: ShapeConvert,
    labels: LabelsDep,
) -> LabelOut:
    """Turn a polygon into a mask or a mask into polygons (one per part, with the tolerance in pixels).

    Args:
        project_id: the project id.
        annotation_type: the annotation type id (its label must be a set of polygons and masks).
        image_id: the image id.
        object_id: the id of the polygon or mask.
        body: the kind to turn it into, the tolerance and the ``rev`` the client saw.
        labels: the label store.

    Returns:
        The label with its new ``rev``; 409 ``label_conflict`` when ``rev`` is old; 422 ``invalid_request``
        when the image has no such object.
    """
    return label_out(
        labels.convert_shape(
            project_id,
            image_id,
            object_id,
            body.rev,
            body.to,
            annotation_type=annotation_type,
            tolerance=body.tolerance,
        )
    )


@router.get(TYPE_PATH + "/labels/{image_id}/masks/{object_id}.png")
def get_type_mask(
    project_id: str, annotation_type: str, image_id: str, object_id: str, labels: LabelsDep
) -> FileResponse:
    """Send the 1-bit PNG of a mask of the label of an image (a reference mask is never sent).

    Args:
        project_id: the project id.
        annotation_type: the annotation type id.
        image_id: the image id.
        object_id: the id of the mask.
        labels: the label store.

    Returns:
        The PNG, the size of the image; 422 ``invalid_request`` when the label has no such mask.
    """
    path = labels.mask_file(project_id, image_id, object_id, annotation_type=annotation_type)
    return FileResponse(path, media_type="image/png", headers={"Cache-Control": "no-cache"})


@router.get(TYPE_PATH + "/labels/{image_id}/regions")
def get_type_regions(project_id: str, annotation_type: str, image_id: str, labels: LabelsDep) -> RegionsOut:
    """Read the regions of an image: the union of the polygons and masks of each class (a later one wins).

    Args:
        project_id: the project id.
        annotation_type: the annotation type id (its label must be a set of polygons and masks).
        image_id: the image id.
        labels: the label store.

    Returns:
        The share of the image each class covers.
    """
    return RegionsOut(
        image_id=image_id, regions=labels.regions(project_id, image_id, annotation_type=annotation_type)
    )
