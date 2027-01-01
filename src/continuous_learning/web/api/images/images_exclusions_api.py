"""Routes that exclude images from the project's learning and measuring, and bring them back.

``POST .../images/keep-one-in`` excludes all but one frame in N of each video among chosen images.

An excluded image stays in the project (its task, job, file, labels, suggestions and embeddings are untouched)
but is hidden from learning, measuring, counts, queues and exports; ``GET /api/projects/{id}/images?
image_state=excluded`` lists it. Both routes are refused with 409 ``project_busy`` while a job uses the
project; no job starts between that check and the change. See ``data/media/exclusions.py``.
"""

from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel, Field

from continuous_learning.core.errors_projects import ProjectBusy
from continuous_learning.data.video_thin import EVERY_MAX, EVERY_MIN, thin_frames
from continuous_learning.web.api.deps import ImagesDep, LabelsDep, SchedulerDep, TasksDep
from continuous_learning.web.api.images.images_schemas import REMOVE_MAX, ImageIds
from continuous_learning.web.api.schemas import IdsOut, Strict

router = APIRouter(prefix="/api")

THIN_MAX = 100_000  # the most ids one "keep one in N" takes: the frames of a video are thinned together

Reason = Literal["duplicate", "blurry", "unusable", "off_topic", "other"]


class ExcludeIn(ImageIds):
    """Body of ``POST /api/projects/{id}/images/exclude``: the ids and an optional reason."""

    ids: list[str] = Field(max_length=REMOVE_MAX)
    reason: Reason = "other"


class RestoreIn(Strict):
    """Body of ``POST /api/projects/{id}/images/restore``: the ids, or none for every excluded image.

    Without ids, ``task`` keeps only the excluded images of that task (the list of one scope).
    """

    ids: list[str] | None = Field(default=None, max_length=REMOVE_MAX)
    task: int | None = Field(default=None, ge=1)


class KeepOneInIn(Strict):
    """Body of ``POST .../images/keep-one-in``: the chosen images, N, and whether to exclude or only count.

    The ids come in one request (up to ``THIN_MAX``), so the frames of a video are thinned together.
    """

    ids: list[str] = Field(max_length=THIN_MAX)
    every: int = Field(ge=EVERY_MIN, le=EVERY_MAX)
    apply: bool = False


class KeepOneInOut(BaseModel):
    """What keeping one frame in N of the chosen images does (or did).

    ``videos`` and ``frames``: the videos and the active frames of videos among the chosen images; ``kept``
    and ``left_out``: how many stay and how many are (or would be) excluded; ``ids``: the images excluded
    now (empty when only counting).
    """

    videos: int
    frames: int
    kept: int
    left_out: int
    ids: list[str]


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


def roles_of(images: ImagesDep, labels: LabelsDep, project_id: str, image_ids: list[str]) -> dict[str, str]:
    """Say whether each image teaches or is kept to measure, for its exclusion (``role_before``).

    Args:
        images: the image store.
        labels: the label store (it says which images are kept to measure).
        project_id: the project id.
        image_ids: the images.

    Returns:
        ``measure`` or ``teach`` by image id.
    """
    measured: set[str] = set()
    for annotation_type in images.projects.get(project_id).types:
        measured |= labels.reference_ids(project_id, annotation_type)
    return {key: "measure" if key in measured else "teach" for key in image_ids}


@router.post("/projects/{project_id}/images/exclude")
def exclude_images(
    project_id: str, body: ExcludeIn, images: ImagesDep, labels: LabelsDep, scheduler: SchedulerDep
) -> IdsOut:
    """Exclude images: hidden from learning and measuring, recoverable.

    Args:
        project_id: the project id.
        body: the ids (ids the project does not list are ignored) and the reason.
        images: the image store.
        labels: the label store (it says which images are kept to measure).
        scheduler: the job queue (no job starts while the images change).

    Returns:
        The ids that became excluded now; 409 ``project_busy`` while a job uses the project.
    """
    with scheduler.hold():
        ensure_idle(images, project_id)
        listed = images.load(project_id)
        wanted = [key for key in dict.fromkeys(body.ids) if key in listed]
        roles = roles_of(images, labels, project_id, wanted)
        return IdsOut(ids=images.exclusions.exclude(project_id, wanted, body.reason, roles=roles))


@router.post("/projects/{project_id}/images/restore")
def restore_excluded_images(
    project_id: str, body: RestoreIn, images: ImagesDep, tasks: TasksDep, scheduler: SchedulerDep
) -> IdsOut:
    """Bring excluded images back as they were (their labels and role were never touched).

    Args:
        project_id: the project id.
        body: the ids (ids that are not excluded are ignored), or none for every excluded image the project
            lists (not those in the trash), of ``task`` when it is given (404 ``task_not_found``).
        images: the image store.
        tasks: the task store.
        scheduler: the job queue (no job starts while the images change).

    Returns:
        The ids that are active again; 409 ``project_busy`` while a job uses the project.
    """
    with scheduler.hold():
        ensure_idle(images, project_id)
        if body.ids is not None:
            return IdsOut(ids=images.exclusions.restore(project_id, body.ids))
        listed = images.excluded(project_id)  # an excluded image in the trash keeps its exclusion
        scope = listed if body.task is None else set(tasks.image_ids(project_id, body.task))
        return IdsOut(ids=images.exclusions.restore(project_id, [key for key in listed if key in scope]))


@router.post("/projects/{project_id}/images/keep-one-in")
def keep_one_in(
    project_id: str, body: KeepOneInIn, images: ImagesDep, labels: LabelsDep, scheduler: SchedulerDep
) -> KeepOneInOut:
    """Keep one frame in N of each video among the chosen images and exclude the others (or only count them).

    The frames of a video are taken in the order of their frame numbers; the first is kept, then one in every
    N. Excluded frames keep their task, file and labels, are listed by the Excluded filter and come back with
    ``POST .../images/restore``. Images that are not frames of a video, and excluded ones, are left as they
    are.

    Args:
        project_id: the project id.
        body: the ids, ``every`` (N, 2 to 100) and ``apply`` (false: only count).
        images: the image store.
        labels: the label store (it says which images are kept to measure).
        scheduler: the job queue (no job starts while the images change).

    Returns:
        The counts and the ids excluded now.

    Raises:
        ProjectNotFound: (404) if there is no such project.
        ProjectBusy: (409) if ``apply`` is asked while a job uses the project.
    """
    with scheduler.hold():
        images.projects.get(project_id)
        thinning = thin_frames(images.active(project_id), body.ids, body.every)
        done: list[str] = []
        if body.apply and thinning.left_out:
            ensure_idle(images, project_id)
            roles = roles_of(images, labels, project_id, thinning.left_out)
            done = images.exclusions.exclude(project_id, thinning.left_out, "duplicate", "keep_one_in", roles)
        return KeepOneInOut(
            videos=thinning.videos,
            frames=thinning.frames,
            kept=len(thinning.kept),
            left_out=len(thinning.left_out),
            ids=done,
        )
