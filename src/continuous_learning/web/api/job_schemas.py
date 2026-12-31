"""The shape of a job in the answers of the job routes, and the function that makes it from a job."""

from typing import Any, Literal

from pydantic import BaseModel

from continuous_learning.core.job import Job

JobState = Literal["queued", "running", "done", "failed", "cancelled"]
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
