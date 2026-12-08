"""The errors of a version: what it got wrong on the images kept to measure."""

from functools import partial
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Query

from continuous_learning.labeling.classes.filters import ensure_box_type
from continuous_learning.ml.detection import detect_measure
from continuous_learning.ml.detection.box_errors import errors_page
from continuous_learning.ml.detection.box_errors_cache import CACHE, fingerprint
from continuous_learning.ml.detection.finetune import (
    version_card,
)
from continuous_learning.ml.measure.compare_boxes import saved_threshold
from continuous_learning.ml.versions import (
    read_answers,
    record_reference_look,
)
from continuous_learning.projects.project_models import require_type
from continuous_learning.web.api.images.images_api import ImagesDep
from continuous_learning.web.api.labels.labels_api import LabelsDep
from continuous_learning.web.api.models.models_api import read_view
from continuous_learning.web.api.projects.projects_api import TYPE_PATH

router = APIRouter(prefix="/api")


@router.get(TYPE_PATH + "/models/{number}/errors")
def model_errors(
    project_id: str,
    annotation_type: str,
    number: int,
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
) -> dict[str, Any]:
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
    project_dir = images.projects.path_of(project_id)
    card = version_card(project_dir, annotation_type, number)
    saved = saved_threshold(card)
    looking = saved if threshold is None else max(saved, threshold)
    key = (
        str(project_dir),
        annotation_type,
        number,
        fingerprint(project_dir, number, labels.evaluation_stamps(project_id, annotation_type)),
    )

    view = CACHE.get(key, partial(read_view, labels, project_id, annotation_type, number))
    page = errors_page(
        view.images, view.levels, looking, class_id or (), kind or (), sort, offset, limit, view.matches
    )
    looked = record_reference_look(project_dir, number)
    return {**page, "threshold": looking, "saved_threshold": saved, "looked": looked}


@router.get(TYPE_PATH + "/models/{number}/image-errors/{image_id}")
def image_errors(
    project_id: str,
    annotation_type: str,
    number: int,
    image_id: str,
    images: ImagesDep,
    labels: LabelsDep,
) -> dict[str, Any]:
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
    project_dir = images.projects.path_of(project_id)
    card = version_card(project_dir, annotation_type, number)
    saved = saved_threshold(card)
    answers = read_answers(project_dir, number) or {}
    row = detect_measure.image_errors(labels, project_id, annotation_type, image_id, answers, saved)
    return {"available": row is not None, "saved_threshold": saved, "image": row}
