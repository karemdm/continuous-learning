"""Routes that change the tasks of a project after they exist: the state of a job.

``PATCH /api/projects/{id}/tasks/{tid}/jobs/{n}`` marks a job ``new``, ``in_progress`` or ``done``; the jobs
route (``GET .../tasks/{tid}/jobs``) gives the state of every job.
"""

from fastapi import APIRouter
from pydantic import BaseModel

from continuous_learning.projects.task_edits import TaskEdits
from continuous_learning.projects.task_models import JobState, job_state
from continuous_learning.web.api.deps import TasksDep
from continuous_learning.web.api.projects.projects_api import Strict

router = APIRouter(prefix="/api")


class JobPatch(Strict):
    """Body of ``PATCH /api/projects/{id}/tasks/{tid}/jobs/{n}``."""

    state: JobState


class JobStateOut(BaseModel):
    """Answer of ``PATCH /api/projects/{id}/tasks/{tid}/jobs/{n}``: the job and its state now."""

    task: int
    n: int
    state: JobState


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
