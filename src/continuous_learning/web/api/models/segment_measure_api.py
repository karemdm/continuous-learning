"""Routes of the measure of a segmentation version: its worst images and the overlay of an image.

The numbers are in the card of the version (``GET .../models/{n}``: ``measure``). These routes give what the
Measure tab draws besides them, read only and never changing a label, a suggestion or a version:

- ``GET .../models/{n}/measure/images``: the images of the evaluation, worst first, each with its IoU and its
  matches (objects) or its pixels per class (regions);
- ``GET .../models/{n}/measure/images/{image_id}/overlay``: for a version that gives regions, a PNG with the
  codes of the agreement of the predicted regions with the reference (0 no region, 1 same class, 2 only
  predicted, 3 only in the reference, 4 different classes).
"""

from typing import Annotated, Any

from fastapi import APIRouter, Query, Response
from pydantic import BaseModel

from continuous_learning.core.errors_ml import ErrorsNotAvailable
from continuous_learning.labeling.classes.filters import ensure_shape_type
from continuous_learning.ml.segmentation.measure import overlay_png, read_views
from continuous_learning.ml.versions.models import version_card
from continuous_learning.projects.project_models import require_type
from continuous_learning.web.api.deps import ImagesDep, LabelsDep, VersionNumber
from continuous_learning.web.api.projects.projects_api import TYPE_PATH

router = APIRouter(prefix="/api", tags=["segmentation measure"])


class MeasureImagesOut(BaseModel):
    """Answer of ``GET .../models/{n}/measure/images``: one page of the measured images, the worst first."""

    output: str | None
    total: int
    images: list[dict[str, Any]]


@router.get(TYPE_PATH + "/models/{number}/measure/images")
def measure_images(
    project_id: str,
    annotation_type: str,
    number: VersionNumber,
    images: ImagesDep,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> MeasureImagesOut:
    """Give the images a version was measured on, the worst first.

    Args:
        project_id: the project.
        annotation_type: the annotation type of polygons and masks.
        number: the version.
        images: the image store.
        offset: the images skipped.
        limit: the most images given.

    Returns:
        ``{output, total, images}``: ``output`` is ``instance_masks`` or ``region_probs``; each image has
        ``image_id``, ``iou`` and, for objects, ``matches``, ``unmatched_predictions`` and
        ``unmatched_references`` or, for regions, ``classes`` with ``{class, tp, fp, fn}`` in pixels. 404
        ``model_not_found``; 409 ``errors_not_available`` for a version that was not measured; 422
        ``type_not_available`` for a type that is not of polygons and masks.

    Raises:
        ErrorsNotAvailable: if the version kept no views of its measure.
    """
    require_type(images.projects.get(project_id), annotation_type)
    ensure_shape_type(annotation_type)
    project_dir = images.projects.path_of(project_id)
    card = version_card(project_dir, annotation_type, number)
    views = read_views(project_dir, number)
    if views is None:
        raise ErrorsNotAvailable(number)
    page = views[offset : offset + limit]
    return MeasureImagesOut(output=card.get("output"), total=len(views), images=page)


@router.get(TYPE_PATH + "/models/{number}/measure/images/{image_id}/overlay")
def measure_overlay(
    project_id: str,
    annotation_type: str,
    number: VersionNumber,
    image_id: str,
    images: ImagesDep,
    labels: LabelsDep,
) -> Response:
    """Give the overlay of what a version of regions predicted over the reference of an image.

    Args:
        project_id: the project.
        annotation_type: the annotation type of polygons and masks.
        number: the version.
        image_id: the image.
        images: the image store.
        labels: the label store.

    Returns:
        A PNG of the size of the image with the code of each pixel (0 to 4); 404 ``model_not_found`` or
        ``no_measure_overlay`` (``reason`` ``no_regions``, ``no_map`` or ``no_reference``); 422
        ``type_not_available`` for a type that is not of polygons and masks.
    """
    require_type(images.projects.get(project_id), annotation_type)
    ensure_shape_type(annotation_type)
    project_dir = images.projects.path_of(project_id)
    card = version_card(project_dir, annotation_type, number)
    data = overlay_png(
        labels, images.load(project_id), project_dir, project_id, annotation_type, card, image_id
    )
    return Response(content=data, media_type="image/png", headers={"Cache-Control": "no-store"})
