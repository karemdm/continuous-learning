"""Routes that exclude images from the project's learning and measuring, and bring them back.

An excluded image stays in the project (its task, job, file, labels, suggestions and embeddings are untouched)
but is hidden from learning, measuring, counts, queues and exports; ``GET /api/projects/{id}/images?
image_state=excluded`` lists it. Both routes are refused with 409 ``project_busy`` while a job uses the
project. See ``data/media/exclusions.py``.
"""

from typing import Literal

from fastapi import APIRouter
from pydantic import Field

from continuous_learning.core.errors_projects import ProjectBusy
from continuous_learning.web.api.deps import ImagesDep, LabelsDep
from continuous_learning.web.api.images.images_schemas import REMOVE_MAX, ImageIds
from continuous_learning.web.api.images.images_trash_api import IdsOut

router = APIRouter(prefix="/api")

Reason = Literal["duplicate", "blurry", "unusable", "off_topic", "other"]


class ExcludeIn(ImageIds):
    """Body of ``POST /api/projects/{id}/images/exclude``: the ids and an optional reason."""

    ids: list[str] = Field(max_length=REMOVE_MAX)
    reason: Reason = "other"


def ensure_idle(images: ImagesDep, project_id: str) -> None:
    """Refuse while a job uses the project.

    Args:
        images: the image store.
        project_id: the project id.

    Raises:
        ProjectNotFound: if there is no such project.
        ProjectBusy: if a job (an import included) is using the project.
    """
    project = images.projects.get(project_id)
    reason = images.projects.busy_reason(project_id)
    if reason is not None:
        raise ProjectBusy(project.name, reason, project_id)


@router.post("/projects/{project_id}/images/exclude")
def exclude_images(project_id: str, body: ExcludeIn, images: ImagesDep, labels: LabelsDep) -> IdsOut:
    """Exclude images: hidden from learning and measuring, recoverable.

    Args:
        project_id: the project id.
        body: the ids (ids the project does not list are ignored) and the reason.
        images: the image store.
        labels: the label store (it says which images are kept to measure).

    Returns:
        The ids that became excluded now; 409 ``project_busy`` while a job uses the project.
    """
    ensure_idle(images, project_id)
    project = images.projects.get(project_id)
    listed = images.load(project_id)
    wanted = [key for key in dict.fromkeys(body.ids) if key in listed]
    measured: set[str] = set()
    for annotation_type in project.types:
        measured |= labels.reference_ids(project_id, annotation_type)
    roles = {key: "measure" if key in measured else "teach" for key in wanted}
    return IdsOut(ids=images.exclusions.exclude(project_id, wanted, body.reason, roles=roles))


@router.post("/projects/{project_id}/images/restore")
def restore_excluded_images(project_id: str, body: ImageIds, images: ImagesDep) -> IdsOut:
    """Bring excluded images back as they were (their labels and role were never touched).

    Args:
        project_id: the project id.
        body: the ids; ids that are not excluded are ignored.
        images: the image store.

    Returns:
        The ids that are active again; 409 ``project_busy`` while a job uses the project.
    """
    ensure_idle(images, project_id)
    return IdsOut(ids=images.exclusions.restore(project_id, body.ids))
