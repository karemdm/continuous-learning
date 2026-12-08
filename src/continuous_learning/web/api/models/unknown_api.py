"""Routes of "What the model does not know": clusters of "Don't know" images and batches that look different.

``GET .../unknown`` reads them (``ml/embeddings/unknown_report.py``); ``POST .../unknown/ignore`` leaves
images out of the clusters (or takes them back). Create class and Merge into a class are the writes the Label
screen already has (create a class, then label the images as a person): nothing here writes a label.
"""

from typing import Annotated, Any

from fastapi import APIRouter
from pydantic import Field

from continuous_learning.labeling.classes.filters import ensure_classifier_type
from continuous_learning.ml.embeddings.unknown_report import ignore, unignore, unknown_report
from continuous_learning.projects.project_models import require_type
from continuous_learning.web.api.images.images_api import ImagesDep
from continuous_learning.web.api.labels.labels_api import LabelsDep
from continuous_learning.web.api.projects.projects_api import TYPE_PATH, Strict

router = APIRouter(prefix="/api")
IGNORE_MAX = 3000  # the most images one request leaves out (a cluster is at most this)


class IgnoreIn(Strict):
    """Body of ``POST .../unknown/ignore``: the images to leave out of the clusters, or to take back."""

    image_ids: Annotated[list[str], Field(min_length=1, max_length=IGNORE_MAX)]
    undo: bool = False


@router.get(TYPE_PATH + "/unknown")
def get_unknown(
    project_id: str, annotation_type: str, images: ImagesDep, labels: LabelsDep
) -> dict[str, Any]:
    """Give the clusters of "Don't know" images and the share of "Don't know" per import batch.

    Args:
        project_id: the project.
        annotation_type: the annotation type.
        images: the image store.
        labels: the label store.

    Returns:
        ``{model, unknown, ignored, clusters, batches}`` (``ml/embeddings/unknown_report.py``); 404 for an
        unknown project or type, 422 ``type_not_available`` for a type that is not a classifier.
    """
    require_type(images.projects.get(project_id), annotation_type)
    ensure_classifier_type(annotation_type)
    return dict(unknown_report(images, labels, project_id, annotation_type))


@router.post(TYPE_PATH + "/unknown/ignore")
def ignore_unknown(
    project_id: str, annotation_type: str, body: IgnoreIn, images: ImagesDep
) -> dict[str, Any]:
    """Leave images out of the clusters (a person chose Ignore), or take them back.

    Args:
        project_id: the project.
        annotation_type: the annotation type.
        body: the images and whether to take them back.
        images: the image store.

    Returns:
        ``{image_ids}``, the ones changed. Nothing is labelled or deleted.
    """
    require_type(images.projects.get(project_id), annotation_type)
    ensure_classifier_type(annotation_type)
    known = images.load(project_id)
    chosen = {image_id for image_id in body.image_ids if image_id in known}
    folder = images.projects.path_of(project_id)
    (unignore if body.undo else ignore)(folder, chosen)
    return {"image_ids": sorted(chosen)}
