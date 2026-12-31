"""What the scheduler keeps about a job besides its record: the run, the cancel flags, the steps and the ETA.

A job reports its progress by step (phase, unit and total). Each step remembers when it was first reported,
so the estimate of the time left counts from the start of the current step, and two steps that alternate
(``masks`` and ``matching`` on every image, ``train`` and ``validate`` once per epoch) each keep their own
start.
"""

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from continuous_learning.core.errors import Params
from continuous_learning.core.job import (
    CANCELLED,
    DONE,
    FAILED,
    INTERRUPTED,
    QUEUED,
    RUNNING,
    UNIT_ITEMS,
    Job,
)
from continuous_learning.core.restart import Resume, goes_on
from continuous_learning.core.storage import JsonObject, utc_now

LOGGER = logging.getLogger(__name__)

RUNS_DIR = "runs"  # ``<workspace>/runs/<job id>``: what a job keeps for an attempt that goes on (short paths)
ETA_AFTER_SECONDS = 5.0  # no estimate before the job has run this long...
ETA_AFTER_FRACTION = 0.05  # ...and has done this fraction of its work

# A step of a job as the ETA tells them apart: its phase, its unit and its total.
StepKey = tuple[str | None, str, int]
# (done, total) after each file
Progress = Callable[[int, int], None]
# True when the job should stop (asked between two files)
Cancelled = Callable[[], bool]
# Called once when the job is over or was cancelled before it started (remove temporary files).
Cleanup = Callable[[], None]


def run_dir(workspace_root: Path, job_id: str) -> Path:
    """Give the run folder of a job: it stays while the job can go on, and goes with the job.

    Args:
        workspace_root: the workspace.
        job_id: the job id.

    Returns:
        ``<workspace>/runs/<job id>``.
    """
    return workspace_root / RUNS_DIR / job_id


@dataclass
class Step:
    """When a step of a job was first reported, so its ETA counts from there.

    Attributes:
        started_at: clock value of the first report of the step.
        first_done: the units done at that report.
        last_done: the units done at the latest report (a smaller count means the step started again).
    """

    started_at: float
    first_done: int
    last_done: int


@dataclass
class Entry:
    """A job with what only this process knows about it.

    Attributes:
        job: the public record.
        run: the function to run (None for a job read from ``queue.json`` until its remake gives it one).
        cleanup: called when the job is over, whatever the outcome.
        resume: how to make the job again after a restart (``core/restart.py``), or None.
        app_stop: the stop was asked by the app closing, not by a person.
        cancel_requested: a cancel was asked.
        cancel_seen: the job saw the cancel through ``cancelled()`` (so it really stopped early).
        started_at: clock value when it began to run.
        first: a person waits for it: it runs before the queued jobs of its lane that are not ``first``.
        steps: the steps the job reported, by phase, unit and total (the ETA of the current one counts from
            its first report).
    """

    job: Job
    run: "Run | None" = None
    cleanup: Cleanup | None = None
    resume: Resume | None = None
    app_stop: bool = False
    cancel_requested: bool = False
    cancel_seen: bool = False
    started_at: float = 0.0
    steps: dict[StepKey, Step] = field(default_factory=dict)
    first: bool = False


class JobHost(Protocol):
    """Where a running job reports: the scheduler that runs it."""

    def report_progress(
        self,
        entry: Entry,
        done: int,
        total: int,
        unit: str = UNIT_ITEMS,
        phase: str | None = None,
        kept: int = 0,
    ) -> None:
        """Record the progress of a running job."""

    def report_params(self, entry: Entry, params: Params) -> None:
        """Add what the interface needs to describe a running job to its params."""

    def poll_cancel(self, entry: Entry) -> bool:
        """Tell a running job whether it must stop."""

    def device_busy(self) -> bool:
        """Tell whether a heavy job runs in a device lane."""


class JobContext:
    """What a running job gets: where to report progress and how to learn that it must stop."""

    def __init__(self, scheduler: JobHost, entry: Entry) -> None:
        self._scheduler = scheduler
        self._entry = entry

    @property
    def job_id(self) -> str:
        """Give the id of the running job (a worker names its run folder after it).

        Returns:
            The job id.
        """
        return self._entry.job.id

    def progress(
        self, done: int, total: int, unit: str = UNIT_ITEMS, phase: str | None = None, kept: int = 0
    ) -> None:
        """Report the work done so far.

        Args:
            done: units of work done.
            total: units of work in all.
            unit: what the units count (``items``, ``bytes`` or ``labels``); the interface words the progress
                with it.
            phase: the step of the job (``download``, ``predict``...), or None when it has no named steps.
            kept: units of ``done`` an earlier attempt of the job finished (it resumed after a restart and did
                not do them again); 0 when it did all of them.
        """
        self._scheduler.report_progress(self._entry, done, total, unit, phase, kept)

    def describe(self, **params: str | int) -> None:
        """Add to the params of the job what the interface tells of it while it runs (for example the epochs).

        Args:
            **params: the values, by name; a name already there is replaced.
        """
        self._scheduler.report_params(self._entry, params)

    def cancelled(self) -> bool:
        """Tell whether the job was asked to stop. Once it says True the job ends as ``cancelled``.

        Returns:
            True when a cancel was requested (or the app is shutting down).
        """
        return self._scheduler.poll_cancel(self._entry)

    def device_busy(self) -> bool:
        """Tell whether a heavy job (training, a fit, a prediction) is running, so a light job spares the CPU.

        Returns:
            True when some job of a device lane is running now.
        """
        return self._scheduler.device_busy()

    def resumes_later(self) -> bool:
        """Tell whether a stop now is the app closing and sends the job back to the queue (keep its files).

        Returns:
            True when the job can be made again and the app, not a person, stops it.
        """
        return self._entry.app_stop and goes_on(self._entry.resume)

    def keeps_files(self) -> bool:
        """Tell whether a job that stops now keeps its run folder, so it goes on from there when it resumes.

        Returns:
            True when the job can be made again and was asked to stop, by the app closing or by a person
            (a cancelled job stays ``resumable``).
        """
        return self._entry.cancel_requested and goes_on(self._entry.resume)


# What a job runs: it gets the context and returns the result stored in the job.
Run = Callable[[JobContext], JsonObject]


def record_step(entry: Entry, key: StepKey, done: int, now: float, kept: int = 0) -> None:
    """Remember the step a progress report belongs to.

    Args:
        entry: the job.
        key: the phase, unit and total of the report.
        done: the units done.
        now: the clock value of the report.
        kept: units of ``done`` an earlier attempt finished: they took no time in this one, so the ETA counts
            from the last of them (a worker passes them one by one, as fast as it reads they are there).
    """
    step = entry.steps.get(key)
    if step is None and not entry.steps:  # the first step counts from the start of the job
        entry.steps[key] = Step(entry.started_at, min(kept, done), done)
    elif step is None or done < step.last_done:  # a new step, or the same one started again
        entry.steps[key] = Step(now, done, done)
    else:
        step.first_done = max(step.first_done, min(kept, done))
        step.last_done = done


def eta_seconds(entry: Entry, now: float) -> int | None:
    """Estimate the seconds left of a running job.

    Args:
        entry: the job.
        now: the clock value.

    Returns:
        The estimate for the current phase, or None before it has run 5 s and done 5% of its total (or when
        the total is unknown).
    """
    job = entry.job
    if job.state != RUNNING or job.total <= 0 or job.done <= 0:
        return None
    step = entry.steps.get((job.phase, job.unit, job.total))
    started_at, first_done = (entry.started_at, 0) if step is None else (step.started_at, step.first_done)
    elapsed = now - started_at
    progressed = job.done - first_done
    if elapsed < ETA_AFTER_SECONDS or job.done / job.total < ETA_AFTER_FRACTION or progressed <= 0:
        return None
    return round(elapsed / progressed * max(job.total - job.done, 0))


def lane_queue(entries: Iterable[Entry], lane: str) -> list[Entry]:
    """List the queued jobs of a lane in the order they will run.

    Args:
        entries: the jobs, in the order they were submitted.
        lane: the lane.

    Returns:
        The ``first`` jobs, then the others, each in the order they were submitted.
    """
    queued = [entry for entry in entries if entry.job.state == QUEUED and entry.job.lane == lane]
    return sorted(queued, key=lambda entry: not entry.first)


def record_end(
    entry: Entry, result: JsonObject | None, code: str | None, params: Params, resumable: bool = False
) -> None:
    """Record how a job ended: ``failed`` with an error code, ``cancelled`` if it saw a cancel, else ``done``.

    A job that stopped because the app was closing (and cannot go back to the queue) ends ``failed`` with the
    code ``interrupted``, as after a crash: it was not canceled by a person and it did not finish. A cancelled
    or interrupted job that can be made again stays ``resumable``, and so does one that failed with an error
    that allows it (``AppError.resumable``).

    Args:
        entry: the job (its record is changed in place).
        result: what the job returned, or None.
        code: the error code, or None when it raised no error.
        params: the public params of the error.
        resumable: the error lets the job resume once its cause is fixed.
    """
    job = entry.job
    job.finished = utc_now()
    job.result = result
    if code is not None:
        job.state, job.error_code, job.error_params = FAILED, code, params
    elif entry.cancel_seen and entry.app_stop:
        job.state, job.error_code, job.error_params = FAILED, INTERRUPTED, {}
    else:
        job.state = CANCELLED if entry.cancel_seen else DONE
    stopped = job.state == CANCELLED or job.error_code == INTERRUPTED
    job.resumable = goes_on(entry.resume) and (stopped or (code is not None and resumable))
    if job.state == DONE:  # a job that ended well is in no step; a failed one keeps its step
        job.phase = None
        finish_progress(entry)


def finish_progress(entry: Entry) -> None:
    """Give a job that ended well in steps of unknown size the progress of its last step that had a size.

    Such a job announces its closing steps as 0 of 0 and would else end at 0 of 0.

    Args:
        entry: the job (its progress is changed in place).
    """
    job = entry.job
    if job.total > 0:
        return
    sized = [(key, step) for key, step in entry.steps.items() if key[2] > 0]
    if sized:
        (_, job.unit, job.total), last = sized[-1]
        job.done = last.last_done


def clean_up(cleanup: Cleanup | None) -> None:
    """Run the cleanup of a job; a failure is logged and goes no further.

    Args:
        cleanup: the function, or None.
    """
    if cleanup is None:
        return
    try:
        cleanup()
    except Exception:
        LOGGER.exception("cleanup of a job failed")
