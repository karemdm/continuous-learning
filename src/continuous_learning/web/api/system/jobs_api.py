"""Routes of the job queue: the interface polls these for progress and sends the cancel and the resume."""

import dataclasses
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Query
from pydantic import BaseModel

from continuous_learning.core.errors_jobs import JobFinished
from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.core.job import ACTIVE_STATES, FAILED, FINISHED_STATES, RUNNING, Job
from continuous_learning.core.restart import ran_seconds
from continuous_learning.ml.core.run_folder import ask_to_keep_best
from continuous_learning.ml.core.train_run import TRAIN
from continuous_learning.ml.segmentation.sam import SAM_ENCODE
from continuous_learning.projects.project_models import CLASSIFICATION
from continuous_learning.web.api.deps import SchedulerDep

router = APIRouter(prefix="/api")

JobState = Literal["queued", "running", "done", "failed", "cancelled"]
LIMIT_MAX = 500
FILTER_MAX = 20
FILE_LISTS = (
    "refused",
    "duplicates",
    "ignored",
    "unreadable",
)  # the files an import names: ``GET /api/jobs/{id}`` only


class ProgressOut(BaseModel):
    """Work done and total (``total`` is 0 while it is not known), and what the units count.

    ``unit`` is ``items``, ``bytes`` (a download, in bytes) or ``labels`` (the classes set after an import).
    ``phase`` names the step the job is in (``download``, ``predict``, ``measure``...) or is null when the
    job does not say; ``done`` and ``total`` count that step only. ``kept`` is the part of ``done`` an earlier
    attempt finished: a job that resumed after a restart did not do those again (0 otherwise).
    """

    done: int
    total: int
    unit: str = "items"
    phase: str | None = None
    kept: int = 0


class JobOut(BaseModel):
    """A job. ``error_code`` and ``error_params`` are translated by the interface (``error.<code>``).

    A value of ``error_params`` is any JSON value (``core.errors.Params``): a text, an int, a decimal,
    or one given per language (``{"pt": ..., "en": ...}``, the name of a component), which is
    shown in the language of the reader.

    ``device`` is the device a heavy job runs on (its lane), null for a light job. ``resumed`` counts the
    times the job went on from where it stopped: the app ended while it ran and it went back to the queue,
    or a person resumed it. ``resumable`` is true for a cancelled or interrupted job that keeps what it had
    done and can go on from there (``POST /api/jobs/{id}/resume``); the interface shows it as Paused.
    ``pausable`` is true for a job that a cancel stops without losing its work (the interface calls the cancel
    Pause); false for one that would start again from the beginning. ``ahead`` (only in
    ``GET /api/jobs/{id}``) counts the jobs a queued job waits for in its lane: the running one and those
    queued before it. ``cancel_requested`` is true once a person asked to cancel a running job: it is still
    ``running`` until its next check; screens show it as cancelling.
    ``earlier_seconds`` is how long the attempts before the last one ran: a run took this plus
    ``finished - started``.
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
    error_params: dict[str, Any]
    device: str | None
    resumed: int = 0
    cancel_requested: bool = False
    earlier_seconds: int = 0
    resumable: bool = False
    pausable: bool = False
    ahead: int = 0


class JobListOut(BaseModel):
    """Answer of ``GET /api/jobs``: a page of the jobs, newest first, and how many match in all.

    With ``actions`` the page lists the jobs as the person started them: the running and waiting ones
    first, then the ended ones by the time they ended, newest first; a finished step of a bigger action
    (the embedding a learning or a suggestion reads first, ``params.step_of``) is left out once the job
    it queued (``next_job``) is in the history, and the time it ran is added to that job's
    ``earlier_seconds``. The result of a job leaves out the files and folders an import names (``refused``,
    ``duplicates``, ``ignored``, ``unreadable``: up to 200 names each); its counts stay and
    ``GET /api/jobs/{id}`` has them.
    """

    jobs: list[JobOut]
    total: int


class ForgottenOut(BaseModel):
    """Answer of ``DELETE /api/jobs``: the ids of the finished jobs taken out of the history."""

    removed: list[str]


def job_out(job: Job, ahead: int = 0, listed: bool = False) -> JobOut:
    """Turn a job of the domain into its JSON shape.

    Args:
        job: the job.
        ahead: the jobs it waits for in its lane.
        listed: the job is one of a list, whose results leave out the files an import names (the lists under
            ``FILE_LISTS``; a count under one of those keys stays).

    Returns:
        The response model.
    """
    result = job.result
    if listed and result is not None:
        result = {
            key: value
            for key, value in result.items()
            if key not in FILE_LISTS or not isinstance(value, list)
        }
    return JobOut(
        id=job.id,
        kind=job.kind,
        lane=job.lane,
        project=job.project,
        state=job.state,
        progress=ProgressOut(done=job.done, total=job.total, unit=job.unit, phase=job.phase, kept=job.kept),
        eta_seconds=job.eta_seconds,
        created=job.created,
        started=job.started,
        finished=job.finished,
        params=job.params,
        result=result,
        error_code=job.error_code,
        error_params=job.error_params,
        device=job.device,
        resumed=job.resumed,
        cancel_requested=job.cancel_requested,
        earlier_seconds=job.earlier_seconds,
        resumable=job.resumable,
        pausable=job.pausable,
        ahead=ahead,
    )


def step_seconds(step: Job) -> int:
    """Give how long a step of an action ran, all its attempts added.

    Args:
        step: the finished step.

    Returns:
        Whole seconds.
    """
    return step.earlier_seconds + ran_seconds(step.started, step.finished or "")


def as_actions(jobs: list[Job]) -> list[Job]:
    """Order the jobs as the person reads them, one per action.

    Args:
        jobs: the jobs, newest first.

    Returns:
        The running and waiting jobs first (newest first), then the ended ones by the time they ended, newest
        first; a finished step whose next job is listed is left out and its time added to that job.
    """
    ids = {job.id for job in jobs}
    steps = {
        str((job.result or {}).get("next_job")): job
        for job in jobs
        if job.params.get("step_of")
        and job.state in FINISHED_STATES
        and str((job.result or {}).get("next_job")) in ids
    }
    taken = {step.id for step in steps.values()}
    shown = [
        dataclasses.replace(job, earlier_seconds=job.earlier_seconds + step_seconds(steps[job.id]))
        if job.id in steps
        else job
        for job in jobs
        if job.id not in taken
    ]
    ended = sorted(
        (job for job in shown if job.state not in ACTIVE_STATES),
        key=lambda job: job.finished or "",
        reverse=True,
    )
    return [job for job in shown if job.state in ACTIVE_STATES] + ended


def is_internal(job: Job) -> bool:
    """Tell whether the app started a job by itself, for a page a person opened, and it did not fail.

    Args:
        job: the job.

    Returns:
        True for a job queued with ``by_app`` (a check or a comparison a page asked for) and for the encoding
        that prepares click segmentation when it downloads nothing, unless it failed: an error stays visible.
    """
    if job.state == FAILED:
        return False
    return bool(job.params.get("by_app")) or (job.kind == SAM_ENCODE and not job.params.get("download"))


@router.get("/jobs")
def list_jobs(
    scheduler: SchedulerDep,
    project: Annotated[str | None, Query()] = None,
    state: Annotated[list[JobState] | None, Query()] = None,
    kind: Annotated[list[str] | None, Query(max_length=FILTER_MAX)] = None,
    limit: Annotated[int | None, Query(ge=1, le=LIMIT_MAX)] = None,
    offset: Annotated[int, Query(ge=0)] = 0,
    actions: bool = False,
    hide_internal: bool = False,
) -> JobListOut:
    """List the jobs (the running and waiting ones and the recent history), newest first.

    Args:
        scheduler: the job queue.
        project: only the jobs of this project id.
        state: only the jobs in one of these states (repeat the parameter for several).
        kind: only the jobs of one of these kinds (``import_images``, ``ml_train``...).
        limit: at most this many jobs; None gives all.
        offset: how many matching jobs to skip first.
        actions: list them as the person started them, by the time they ended (see ``JobListOut``).
        hide_internal: leave out the jobs the app started by itself that did not fail (see ``is_internal``).

    Returns:
        The page of jobs and how many match in all.
    """
    listed = scheduler.list(project)
    found = [
        job
        for job in (as_actions(listed) if actions else listed)
        if (not state or job.state in state)
        and (not kind or job.kind in kind)
        and not (hide_internal and is_internal(job))
    ]
    page = found[offset:] if limit is None else found[offset : offset + limit]
    return JobListOut(jobs=[job_out(job, listed=True) for job in page], total=len(found))


@router.delete("/jobs")
def forget_finished_jobs(
    scheduler: SchedulerDep, project: Annotated[str | None, Query()] = None
) -> ForgottenOut:
    """Clear the finished jobs (done, failed, canceled) from the history.

    Waiting, running, paused and interrupted jobs (the ones Resume can go on with) stay.

    Args:
        scheduler: the job queue.
        project: only the jobs of this project id.

    Returns:
        The ids taken out.
    """
    return ForgottenOut(removed=list(scheduler.forget_finished(project)))


@router.delete("/jobs/{job_id}")
def forget_job(job_id: str, scheduler: SchedulerDep) -> JobOut:
    """Take one finished job out of the history.

    Args:
        job_id: the job id.
        scheduler: the job queue.

    Returns:
        The job as it was; 404 ``job_not_found``, or 409 ``job_active`` while it waits or runs.
    """
    return job_out(scheduler.forget(job_id))


@router.get("/jobs/{job_id}")
def get_job(job_id: str, scheduler: SchedulerDep) -> JobOut:
    """Read one job; poll it for progress.

    Args:
        job_id: the job id.
        scheduler: the job queue.

    Returns:
        The job with the jobs it waits for; 404 ``job_not_found`` for an id that does not exist or left the
        history.
    """
    job = scheduler.get(job_id)
    return job_out(job, scheduler.ahead(job_id))


@router.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str, scheduler: SchedulerDep) -> JobOut:
    """Cancel a job (Pause in the interface): at once when it is queued, at its next check when it is running.

    A ``pausable`` job keeps what it did and ends ``resumable``: ``POST .../resume`` goes on from there.

    Args:
        job_id: the job id.
        scheduler: the job queue.

    Returns:
        The job after the request (a running job stays ``running`` until it stops); 404 ``job_not_found``, or
        409 ``job_finished`` when it already ended.
    """
    return job_out(scheduler.cancel(job_id))


@router.post("/jobs/{job_id}/resume")
def resume_job(job_id: str, scheduler: SchedulerDep) -> JobOut:
    """Put a cancelled or interrupted job back in the queue, to go on from the phase and item it reached.

    Args:
        job_id: the job id.
        scheduler: the job queue.

    Returns:
        The job, ``queued`` with the same id; 404 ``job_not_found``, 409 ``job_active`` while it waits or
        runs, 409 ``job_not_resumable`` when it is not ``resumable``, or 409 ``job_twin_active`` while
        another job does the same work.
    """
    job = scheduler.resume(job_id)
    return job_out(job, scheduler.ahead(job_id))


@router.post("/jobs/{job_id}/keep-best")
def keep_best_epoch(job_id: str, scheduler: SchedulerDep) -> JobOut:
    """Ask a running fine-tuning of classes to stop now and make a version from its best epoch so far.

    The epoch in progress is dropped; the version is then made and measured like any other. Cancel keeps its
    meaning: it makes nothing.

    Args:
        job_id: the job id.
        scheduler: the job queue.

    Returns:
        The job (it stays ``running`` while the version is made); 404 ``job_not_found``, 409 ``job_finished``
        when it already ended, or 422 ``invalid_request`` when it is not a fine-tuning of classes that runs.
    """
    job = scheduler.get(job_id)
    if job.state in FINISHED_STATES:
        raise JobFinished(job_id, job.state)
    if job.state != RUNNING or job.kind != TRAIN or job.params.get("type") != CLASSIFICATION:
        raise InvalidRequest("job")
    ask_to_keep_best(scheduler.workspace.root, job_id)
    return job_out(job)
