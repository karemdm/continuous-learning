"""Routes of Curation: what the app finds about the images of a project (read only).

``GET /api/projects/{id}/curation/picks`` picks diverse images to label next (farthest-first on the stored
embeddings; it works with no model). ``GET /api/projects/{id}/curation/label-check`` lists the labelled
images whose class disagrees with a confident prediction from the embeddings (classification and anomaly).

``GET /api/projects/{id}/curation/findings`` gives the duplicate groups, the similar groups and the leaks (a
duplicate group that holds an image taught and an image kept to measure). The embeddings are grouped by the
embed job, so before the first embed the answer says ``ready: false``. Nothing here changes an image:
excluding or moving one is a person's action (``images_exclusions_api.py``).
"""

from typing import Annotated

from fastapi import APIRouter, Query

from continuous_learning.core.storage import JsonObject
from continuous_learning.ml.curation.label_report import build_label_check
from continuous_learning.ml.curation.picks_report import build_picks
from continuous_learning.ml.curation.report import build_report
from continuous_learning.projects.project_models import default_type
from continuous_learning.web.api.deps import ImagesDep, LabelsDep, TasksDep

router = APIRouter(prefix="/api")


@router.get("/projects/{project_id}/curation/label-check")
def curation_label_check(
    project_id: str,
    images: ImagesDep,
    labels: LabelsDep,
    tasks: TasksDep,
    annotation_type: Annotated[str | None, Query(alias="type")] = None,
) -> JsonObject:
    """Give the possible mislabels of a project (classification and anomaly).

    Args:
        project_id: the project id.
        images: the image store.
        labels: the label store.
        tasks: the task store.
        annotation_type: the annotation type (the default type of the project when not given).

    Returns:
        ``supported``, ``ready``, ``reason``, ``checked``, ``count`` and the ``suspects`` (see
        ``ml/curation/label_report.py``); 404 ``project_not_found`` or ``type_not_found``.
    """
    project = images.projects.get(project_id)
    return build_label_check(images, labels, tasks, project_id, annotation_type or default_type(project))


@router.get("/projects/{project_id}/curation/picks")
def curation_picks(
    project_id: str,
    images: ImagesDep,
    labels: LabelsDep,
    tasks: TasksDep,
    count: Annotated[int, Query(ge=1, le=500)] = 20,
    task: Annotated[int | None, Query(ge=1)] = None,
    annotation_type: Annotated[str | None, Query(alias="type")] = None,
) -> JsonObject:
    """Pick diverse images to label next, before any model exists.

    Args:
        project_id: the project id.
        images: the image store.
        labels: the label store.
        tasks: the task store.
        count: how many images to pick (1 to 500).
        task: only the images of this task (all when not given).
        annotation_type: the annotation type (the default type of the project when not given).

    Returns:
        ``ready``, ``reason``, ``taught`` and the ``picks`` (see ``ml/curation/picks_report.py``); 404
        ``project_not_found``, ``type_not_found`` or ``task_not_found``.
    """
    project = images.projects.get(project_id)
    kind = annotation_type or default_type(project)
    return build_picks(images, labels, tasks, project_id, kind, count, task)


@router.get("/projects/{project_id}/curation/findings")
def curation_findings(
    project_id: str,
    images: ImagesDep,
    labels: LabelsDep,
    tasks: TasksDep,
    annotation_type: Annotated[str | None, Query(alias="type")] = None,
) -> JsonObject:
    """Give the duplicates, similar images and leaks of a project.

    Args:
        project_id: the project id.
        images: the image store.
        labels: the label store.
        tasks: the task store.
        annotation_type: the annotation type whose roles are read (the default type of the project when not
            given).

    Returns:
        ``ready``, the thresholds, ``counts`` and the lists ``duplicates``, ``similar`` and ``leaks`` (see
        ``ml/curation/report.py``); 404 ``project_not_found`` or ``type_not_found``.
    """
    project = images.projects.get(project_id)
    return build_report(images, labels, tasks, project_id, annotation_type or default_type(project))
