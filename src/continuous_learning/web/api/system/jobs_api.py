"""Routes of the job queue: the interface polls these for progress and sends the cancel."""

from typing import Annotated, Any

from fastapi import APIRouter, Query
from pydantic import BaseModel

from continuous_learning.core.scheduler import Job
from continuous_learning.web.api.deps import SchedulerDep

router = APIRouter(prefix="/api")


class ProgressOut(BaseModel):
    """Work done and total (``total`` is 0 while it is not known), and what the units count.

    ``unit`` is ``items``, ``bytes`` (a download, in bytes) or ``labels`` (the classes set after an import).
    ``phase`` names the step the job is in (``download``, ``predict``, ``measure``...) or is null when the
    job does not say; ``done`` and ``total`` count that step only.
    """

    done: int
    total: int
    unit: str = "items"
    phase: str | None = None


class JobOut(BaseModel):
    """A job. ``error_code`` and ``error_params`` are translated by the interface (``error.<code>``).

    ``device`` is the device a heavy job runs on (its lane), null for a light job. ``resumed`` counts the
    times the job went back to the queue because the app ended abruptly while it ran (it then went on from
    where it stopped).
    """

    id: str
    kind: str
    lane: str
    project: str | None
    state: str
    progress: ProgressOut
    eta_seconds: int | None
    created: str
    started: str | None
    finished: str | None
    params: dict[str, str | int]
    result: dict[str, Any] | None
    error_code: str | None
    error_params: dict[str, str | int]
    device: str | None
    resumed: int = 0


class JobListOut(BaseModel):
    """Answer of ``GET /api/jobs``: newest first."""

    jobs: list[JobOut]


def job_out(job: Job) -> JobOut:
    """Turn a job of the domain into its JSON shape.

    Args:
        job: the job.

    Returns:
        The response model.
    """
    return JobOut(
        id=job.id,
        kind=job.kind,
        lane=job.lane,
        project=job.project,
        state=job.state,
        progress=ProgressOut(done=job.done, total=job.total, unit=job.unit, phase=job.phase),
        eta_seconds=job.eta_seconds,
        created=job.created,
        started=job.started,
        finished=job.finished,
        params=job.params,
        result=job.result,
        error_code=job.error_code,
        error_params=job.error_params,
        device=job.device,
        resumed=job.resumed,
    )


@router.get("/jobs")
def list_jobs(scheduler: SchedulerDep, project: Annotated[str | None, Query()] = None) -> JobListOut:
    """List the jobs (the running and waiting ones and the recent history), newest first.

    Args:
        scheduler: the job queue.
        project: only the jobs of this project id.

    Returns:
        The jobs.
    """
    return JobListOut(jobs=[job_out(job) for job in scheduler.list(project)])


@router.get("/jobs/{job_id}")
def get_job(job_id: str, scheduler: SchedulerDep) -> JobOut:
    """Read one job; poll it for progress.

    Args:
        job_id: the job id.
        scheduler: the job queue.

    Returns:
        The job; 404 ``job_not_found`` for an id that does not exist or left the history.
    """
    return job_out(scheduler.get(job_id))


@router.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str, scheduler: SchedulerDep) -> JobOut:
    """Cancel a job: at once when it is queued, at its next check when it is running.

    Args:
        job_id: the job id.
        scheduler: the job queue.

    Returns:
        The job after the request (a running job stays ``running`` until it stops); 404 ``job_not_found``, or
        409 ``job_finished`` when it already ended.
    """
    return job_out(scheduler.cancel(job_id))
