"""Routes that change the tasks of a project after they exist: job states, tasks from images, moving images.

``PATCH /api/projects/{id}/tasks/{tid}/jobs/{n}`` marks a job ``new``, ``in_progress`` or ``done``; the jobs
route (``GET .../tasks/{tid}/jobs``) gives the state of every job.
``POST /api/projects/{id}/tasks/{tid}/images`` moves images to the end of a task and
``POST /api/projects/{id}/tasks/from-images`` makes a task of images the project already has (they leave
the tasks they were in).
"""

from typing import Annotated

from fastapi import APIRouter, Query, status
from pydantic import BaseModel, Field

from continuous_learning.projects.project_models import CLASSIFICATION
from continuous_learning.projects.task_edits import TaskEdits
from continuous_learning.projects.task_models import JobState, job_state
from continuous_learning.web.api.deps import LabelsDep, TasksDep
from continuous_learning.web.api.projects.projects_api import Strict
from continuous_learning.web.api.projects.tasks_api import TaskOut, task_out

router = APIRouter(prefix="/api")


class JobPatch(Strict):
    """Body of ``PATCH /api/projects/{id}/tasks/{tid}/jobs/{n}``."""

    state: JobState


class JobStateOut(BaseModel):
    """Answer of ``PATCH /api/projects/{id}/tasks/{tid}/jobs/{n}``: the job and its state now."""

    task: int
    n: int
    state: JobState


class TaskFromImages(Strict):
    """Body of ``POST /api/projects/{id}/tasks/from-images``."""

    image_ids: list[str] = Field(min_length=1)
    name: str | None = None
    job_size: int | None = None


class ImagesIn(Strict):
    """Body of ``POST /api/projects/{id}/tasks/{tid}/images``."""

    image_ids: list[str] = Field(min_length=1)


@router.patch("/projects/{project_id}/tasks/{task_id}/jobs/{number}")
def patch_task_job(
    project_id: str, task_id: int, number: int, body: JobPatch, tasks: TasksDep
) -> JobStateOut:
    """Mark the state of one job of a task.

    Args:
        project_id: the project id.
        task_id: the task id.
        number: the job number from 1.
        body: ``state``: ``new``, ``in_progress`` or ``done`` (anything else is 422).
        tasks: the task store.

    Returns:
        The job with its state.

    Raises:
        TaskNotFound: (404) if the project has no such task.
        TaskJobNotFound: (404) if the task has no such job.
    """
    task = TaskEdits(tasks).set_job_state(project_id, task_id, number, body.state)
    return JobStateOut(task=task.id, n=number, state=job_state(task, number))


@router.post("/projects/{project_id}/tasks/from-images", status_code=status.HTTP_201_CREATED)
def create_task_from_images(
    project_id: str,
    body: TaskFromImages,
    tasks: TasksDep,
    labels: LabelsDep,
    annotation_type: Annotated[str, Query(alias="type")] = CLASSIFICATION,
) -> TaskOut:
    """Make a task of images the project already has (a selection, a filter result, a saved view).

    The images leave the tasks they were in; a task left without images is removed.

    Args:
        project_id: the project id.
        body: ``image_ids`` (in the order of the task), ``name`` (default ``Task <n>``) and ``job_size``
            (1 to 100000; none for one job).
        tasks: the task store.
        labels: the label store.
        annotation_type: the query parameter ``type``: whose labels give ``labeled``.

    Returns:
        The new task (201).

    Raises:
        ImageNotFound: (404) if an id is not an image of the project.
        TaskNameTaken: (409) if another task has the name.
        JobSizeInvalid: (422) if ``job_size`` is not a whole number from 1 to 100000.
    """
    task = TaskEdits(tasks).create_from(project_id, body.image_ids, body.name, body.job_size)
    return task_out(
        task,
        labels.labeled_ids(project_id, annotation_type),
        labels.reference_ids(project_id, annotation_type),
    )


@router.post("/projects/{project_id}/tasks/{task_id}/images")
def move_images_to_task(
    project_id: str,
    task_id: int,
    body: ImagesIn,
    tasks: TasksDep,
    labels: LabelsDep,
    annotation_type: Annotated[str, Query(alias="type")] = CLASSIFICATION,
) -> TaskOut:
    """Move images to the end of a task; they leave the tasks they were in (a task left empty is removed).

    Args:
        project_id: the project id.
        task_id: the task that receives the images.
        body: ``image_ids``, in the order they are appended; images the task has already stay where they are.
        tasks: the task store.
        labels: the label store.
        annotation_type: the query parameter ``type``: whose labels give ``labeled``.

    Returns:
        The task after the change.

    Raises:
        TaskNotFound: (404) if the project has no such task.
        ImageNotFound: (404) if an id is not an image of the project.
    """
    task = TaskEdits(tasks).move_images(project_id, task_id, body.image_ids)
    return task_out(
        task,
        labels.labeled_ids(project_id, annotation_type),
        labels.reference_ids(project_id, annotation_type),
    )
