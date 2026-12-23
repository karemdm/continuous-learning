"""The errors of a version: what it got wrong on the images kept to measure."""

from typing import Annotated, Any, Literal

from fastapi import APIRouter, Query
from pydantic import BaseModel

from continuous_learning.labeling.classes.filters import ensure_box_type
from continuous_learning.ml.versions.errors import image_errors as errors_of_image
from continuous_learning.ml.versions.errors import model_errors as errors_of_version
from continuous_learning.projects.project_models import require_type
from continuous_learning.web.api.deps import ImagesDep, LabelsDep, VersionNumber
from continuous_learning.web.api.projects.projects_api import TYPE_PATH

router = APIRouter(prefix="/api")


class ErrorsOut(BaseModel):
    """Answer of ``GET .../models/{n}/errors``: one page of the errors of a version of boxes.

    ``counts_by_kind`` gives ``{boxes, images}`` per kind; each image has ``image_id``, ``complete``,
    ``reference``, ``model``, ``errors`` and ``counts``.
    """

    total: int
    counts_by_kind: dict[str, dict[str, int]]
    images: list[dict[str, Any]]
    threshold: float
    saved_threshold: float
    looked: str


class ImageErrorsOut(BaseModel):
    """Answer of ``GET .../models/{n}/image-errors/{image_id}``: the errors of a version on one image."""

    available: bool
    saved_threshold: float
    image: dict[str, Any] | None


@router.get(TYPE_PATH + "/models/{number}/errors")
def model_errors(
    project_id: str,
    annotation_type: str,
    number: VersionNumber,
    images: ImagesDep,
    labels: LabelsDep,
    threshold: Annotated[float | None, Query(ge=0.0, le=1.0)] = None,
    class_id: Annotated[list[str] | None, Query()] = None,
    kind: Annotated[
        list[Literal["extra", "duplicate", "wrong_class", "poor_fit", "missed"]] | None, Query()
    ] = None,
    sort: Literal["worst", "missed", "extra"] = "worst",
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> ErrorsOut:
    """Give one page of the errors of a version of boxes on the reference images (read only).

    The errors are worked out on demand from the answers of the version and the reference boxes of the images
    still in the evaluation (the frozen subset of the measure). No label or threshold is written; the first
    look at the errors of a version is recorded once (``models/m<N>/looked.json``).

    Args:
        project_id: the project.
        annotation_type: the annotation type of boxes.
        number: the version.
        images: the image store.
        labels: the label store.
        threshold: the score from which a box is shown (looking only); never under the saved threshold, the
            least score the answers keep.
        class_id: only the errors of these classes (repeat the parameter).
        kind: only these kinds (repeat the parameter).
        sort: ``worst``, ``missed`` or ``extra``.
        offset: the images skipped.
        limit: the most images given.

    Returns:
        ``{total, counts_by_kind, images, threshold, saved_threshold, looked}``
        (``ml/detection/box_errors.py``; ``looked``: when the reference of this version was first looked
        at); 404 ``model_not_found``; 409 ``errors_not_available`` for a version made before its answers
        were kept; 422 ``type_not_available`` for a type that is not of boxes.

    Raises:
        ErrorsNotAvailable: if the version has no answers.
    """
    require_type(images.projects.get(project_id), annotation_type)
    ensure_box_type(annotation_type)
    found = errors_of_version(
        labels,
        project_id,
        annotation_type,
        number,
        threshold,
        class_id or (),
        kind or (),
        sort,
        offset,
        limit,
    )
    return ErrorsOut.model_validate(found)


@router.get(TYPE_PATH + "/models/{number}/image-errors/{image_id}")
def image_errors(
    project_id: str,
    annotation_type: str,
    number: VersionNumber,
    image_id: str,
    images: ImagesDep,
    labels: LabelsDep,
) -> ImageErrorsOut:
    """Compare what a version answered with the boxes a person drew on one image (read only; Label's layer).

    Args:
        project_id: the project.
        annotation_type: the annotation type of boxes.
        number: the version.
        image_id: the image.
        images: the image store.
        labels: the label store.

    Returns:
        ``{available, saved_threshold, image}``: ``image`` has ``reference`` (the boxes of the person),
        ``model``, ``errors`` and ``counts`` as in Evaluate; ``available`` is false (``image`` None)
        when the version kept no answer for the image, the person drew no box on it, or it is still kept to
        measure (blind); 404 ``model_not_found``; 422 ``type_not_available`` for a type that is not of boxes.
    """
    require_type(images.projects.get(project_id), annotation_type)
    ensure_box_type(annotation_type)
    found = errors_of_image(labels, project_id, annotation_type, number, image_id)
    return ImageErrorsOut.model_validate(found)
