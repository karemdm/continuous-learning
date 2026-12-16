"""The job queue: an in-process scheduler with lanes, progress, cooperative cancel and ``queue.json``.

A job is a function that gets a ``JobContext`` (to report progress and to ask whether it should stop) and
returns a JSON result. Each lane has one worker thread, so a lane runs one job at a time and runs the jobs in
the order they were submitted, except that a job submitted with ``first`` (one a person is waiting for, such
as the image encoding of click-to-segment) runs before the queued jobs without it. Lanes: ``light`` (short
work in the server) and one lane per device (``cpu``, ``mps``, ``cuda:N``) for the heavy jobs that run a
worker, so a computer with a GPU runs one heavy job on the GPU and one on the CPU at the same time, never two
on the same device. A device lane starts with its first job; a heavy job records its ``device`` (the lane),
never the project configuration.

State of a job: ``queued -> running -> done | failed | cancelled``.

- Cancelling a queued job takes effect at once. Cancelling a running job only asks: the job stops at its next
  check of ``context.cancelled()`` and then ends as ``cancelled``, with whatever result it returned. A job
  whose last check came before the request ends as ``done``: it was not stopped.
- An error inside a job ends it as ``failed`` with the code and params of the ``AppError``; any other
  exception is logged and becomes the code ``unknown``. A traceback never reaches the API.
- The queue is written to ``<workspace>/queue.json`` on every state change and, while a job runs, at most
  once a second for its progress. On start the jobs that can resume go back to the queue and every other job
  that was queued or running is marked ``failed`` with the code ``interrupted`` (``core/restart.py``). The
  history of finished jobs (the last ``RETAIN``) is kept.
"""

import logging
import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace

from continuous_learning.core.disk_space import WRITING_KINDS, require_free_space
from continuous_learning.core.errors import UNKNOWN_CODE, AppError, Params
from continuous_learning.core.errors_install import MlEnvBusy
from continuous_learning.core.errors_jobs import JobActive, JobFinished, JobNotFound
from continuous_learning.core.errors_projects import DamagedFile
from continuous_learning.core.finish_listeners import FinishListeners
from continuous_learning.core.job import (  # the job and its states are imported from here too
    ACTIVE_STATES as ACTIVE_STATES,
)
from continuous_learning.core.job import CANCELLED as CANCELLED
from continuous_learning.core.job import DONE as DONE
from continuous_learning.core.job import FAILED as FAILED
from continuous_learning.core.job import FINISHED_STATES as FINISHED_STATES
from continuous_learning.core.job import QUEUED as QUEUED
from continuous_learning.core.job import RUNNING as RUNNING
from continuous_learning.core.job import Job as Job
from continuous_learning.core.logs import CURRENT_JOB
from continuous_learning.core.restart import Remakes, Resume, goes_back, stored, written_at
from continuous_learning.core.storage import JsonObject, read_json, replace_file, utc_now, write_json
from continuous_learning.core.workspace import Workspace

LOGGER = logging.getLogger(__name__)

FORMAT_VERSION = 1
QUEUE_FILE = "queue.json"
DAMAGED_FILE = "queue.damaged.json"
JOB_COUNTER = "job"
LIGHT = "light"
LANES: tuple[str, ...] = (LIGHT,)  # started with the scheduler; device lanes start with their first job
DEVICE_LANE = re.compile(r"^(cpu|mps|cuda:\d+)$")

INTERRUPTED = "interrupted"
RETAIN = 200  # finished jobs kept in the history
PERSIST_INTERVAL = 1.0  # seconds between two writes caused only by progress
ETA_AFTER_SECONDS = 5.0  # no estimate before the job has run this long...
ETA_AFTER_FRACTION = 0.05  # ...and has done this fraction of its work
SHUTDOWN_TIMEOUT = 10.0  # seconds to wait for a running job to stop on a clean shutdown

Clock = Callable[[], float]


class JobContext:
    """What a running job gets: where to report progress and how to learn that it must stop."""

    def __init__(self, scheduler: "Scheduler", entry: "_Entry") -> None:
        self._scheduler = scheduler
        self._entry = entry

    @property
    def job_id(self) -> str:
        """Give the id of the running job (a worker names its run folder after it).

        Returns:
            The job id.
        """
        return self._entry.job.id

    def progress(self, done: int, total: int, unit: str = "items", phase: str | None = None) -> None:
        """Report the work done so far.

        Args:
            done: units of work done.
            total: units of work in all.
            unit: what the units count (``items``, ``bytes`` or ``labels``); the interface words the progress
                with it.
            phase: the step of the job (``download``, ``predict``...), or None when it has no named steps.
        """
        self._scheduler.report_progress(self._entry, done, total, unit, phase)

    def cancelled(self) -> bool:
        """Tell whether the job was asked to stop. Once it says True the job ends as ``cancelled``.

        Returns:
            True when a cancel was requested (or the app is shutting down).
        """
        return self._scheduler.poll_cancel(self._entry)

    def resumes_later(self) -> bool:
        """Tell whether a stop now is the app closing and sends the job back to the queue (keep its files).

        Returns:
            True when the job can be made again and the app, not a person, stops it.
        """
        return self._entry.app_stop and self._entry.resume is not None


# What a job runs: it gets the context and returns the result stored in the job.
Run = Callable[[JobContext], JsonObject]
# Called once when the job is over or was cancelled before it started (remove temporary files).
Cleanup = Callable[[], None]
# A step of a job as the ETA tells them apart: its phase, its unit and its total.
StepKey = tuple[str | None, str, int]


@dataclass
class _Step:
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
class _Entry:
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
            its first report). Two phases that alternate on every image (``masks`` and ``matching``) or once
            per epoch (``train`` and ``validate``) each keep their own start, so the estimate stays steady.
    """

    job: Job
    run: Run | None = None
    cleanup: Cleanup | None = None
    resume: Resume | None = None
    app_stop: bool = False
    cancel_requested: bool = False
    cancel_seen: bool = False
    started_at: float = 0.0
    steps: dict[StepKey, _Step] = field(default_factory=dict)
    first: bool = False


def is_lane(name: str) -> bool:
    """Tell whether a lane exists.

    Args:
        name: the lane.

    Returns:
        True for ``light`` and for a device lane (``cpu``, ``mps``, ``cuda:N``).
    """
    return name in LANES or bool(DEVICE_LANE.match(name))


class Scheduler:
    """The job queue of an open workspace. Thread-safe; call ``start`` once and ``shutdown`` at the end."""

    def __init__(self, workspace: Workspace, clock: Clock = time.monotonic) -> None:
        self.workspace = workspace
        self._clock = clock
        self._path = workspace.root / QUEUE_FILE
        self._cond = threading.Condition()  # guards everything below
        self._entries: dict[str, _Entry] = {}
        self._threads: dict[str, threading.Thread] = {}
        self.finished: FinishListeners[Job] = FinishListeners()  # told after each job ends (``finished.add``)
        self.remakes = Remakes(self._cond)  # makes the jobs of queue.json again (``add`` before ``start``)
        self._started = False
        self._stopping = False
        self._saved_at = 0.0
        self._recover()

    def start(self) -> None:
        """Start the light lane and every lane that already has jobs. Calling it again does nothing."""
        with self._cond:
            if self._started:
                return
            self._started = True
            self._stopping = False
            for lane in (*LANES, *(entry.job.lane for entry in self._entries.values())):
                self._start_lane(lane)

    def lanes(self) -> list[str]:
        """List the lanes that have a worker.

        Returns:
            The lane names, ``light`` first.
        """
        with self._cond:
            return list(self._threads)

    def shutdown(self, timeout: float = SHUTDOWN_TIMEOUT) -> None:
        """Stop the workers: running jobs are asked to cancel and waited for, up to a timeout.

        Jobs still queued stay in ``queue.json`` for the next start (``core/restart.py``), as does a job that
        did not stop in time; a running job that can resume and stops goes back to the queue.

        Args:
            timeout: seconds to wait for each lane.
        """
        with self._cond:
            self._stopping = True
            for entry in self._entries.values():
                if entry.job.state == RUNNING:
                    entry.app_stop = entry.app_stop or not entry.cancel_requested  # a person's cancel stays
                    entry.cancel_requested = True
            self._cond.notify_all()
            threads = dict(self._threads)
        for thread in threads.values():
            thread.join(timeout)
        with self._cond:
            self._threads = {lane: thread for lane, thread in threads.items() if thread.is_alive()}
            self._started = False
            self._save()

    def submit(
        self,
        kind: str,
        run: Run,
        project: str | None = None,
        params: Params | None = None,
        lane: str = LIGHT,
        cleanup: Cleanup | None = None,
        resume: Resume | None = None,
        first: bool = False,
    ) -> Job:
        """Add a job to the end of its lane; a device lane gets its worker with its first job.

        Args:
            kind: what the job does.
            run: the function to run; it gets a ``JobContext`` and returns the result.
            project: the project it works on, if any.
            params: what the interface needs to describe the job.
            lane: the lane to run it in: ``light`` or a device (``cpu``, ``mps``, ``cuda:N``), which is then
                recorded as the ``device`` of the job.
            cleanup: called once when the job is over (any outcome) or cancelled before it started.
            resume: how to make the job again after a restart (``core/restart.py``); None: never by itself.
            first: a person waits for it: it runs before the queued jobs of the lane submitted without it.

        Returns:
            The new job, ``queued`` (or the job of ``queue.json`` that the remake on this thread fills).

        Raises:
            ValueError: if the lane does not exist (a programming error).
            DiskSpaceLow: if a new job that writes (``WRITING_KINDS``) finds the drive of the workspace short.
        """
        if not is_lane(lane):
            raise ValueError(f"unknown lane {lane}")
        with self._cond:
            remade = self._entries.get(self.remakes.claim() or "")
            if remade is not None and remade.job.kind == kind:
                remade.run, remade.cleanup, remade.first = run, cleanup, first
                return self._view(remade)
            if kind in WRITING_KINDS:
                require_free_space(self.workspace.root)
            number = self.workspace.next_id(JOB_COUNTER)
            job = Job(f"j{number:04d}", kind, lane, project, QUEUED, utc_now(), dict(params or {}))
            job.device = None if lane == LIGHT else lane
            self._entries[job.id] = _Entry(job, run, cleanup, resume, first=first)
            if self._started and not self._stopping:
                self._start_lane(lane)
            self._save()
            self._cond.notify_all()
            return self._view(self._entries[job.id])

    def submit_exclusive(self, kind: str, run: Run, params: Params, lane: str) -> Job:
        """Add a job that needs the ML environment to itself, unless the same work is already queued.

        The check and the submit happen under one lock, so two requests never both pass the check.

        Args:
            kind: what the job does.
            run: the function to run.
            params: what identifies the work; a job of the same ``kind`` with equal ``params`` that is
                waiting or running is returned instead of a new one.
            lane: the device lane to run it in.

        Returns:
            The job already waiting or running for the same work, or the new one.

        Raises:
            MlEnvBusy: if any other job is waiting or running in a device lane.
        """
        with self._cond:
            same = self.find_active(kind, None, params)
            if same is not None:
                return same
            if any(e.job.lane != LIGHT and e.job.state in ACTIVE_STATES for e in self._entries.values()):
                raise MlEnvBusy
            return self.submit(kind, run, None, params, lane=lane)

    def get(self, job_id: str) -> Job:
        """Read a job.

        Args:
            job_id: the job id.

        Returns:
            A copy of the job, with its ETA.

        Raises:
            JobNotFound: if there is no such job (it may have left the history).
        """
        with self._cond:
            return self._view(self._entry(job_id))

    def list(self, project: str | None = None) -> list[Job]:
        """List the jobs, newest first.

        Args:
            project: only the jobs of this project; None lists all.

        Returns:
            Copies of the jobs, with their ETA.
        """
        with self._cond:
            entries = reversed(list(self._entries.values()))
            return [self._view(entry) for entry in entries if project is None or entry.job.project == project]

    def find_active(self, kind: str, project: str | None, params: Mapping[str, object]) -> Job | None:
        """Find a job that is still waiting or running and asks for the same work.

        Args:
            kind: what the job does.
            project: the project it works on.
            params: values that must all be equal in the ``params`` of the job (a subset is enough).

        Returns:
            A copy of the newest such job, or None when there is none.
        """
        with self._cond:
            remade = self.remakes.making()  # a job being made again is not a twin of itself
            for entry in reversed([item for item in self._entries.values() if item.job.id not in remade]):
                job = entry.job
                if job.kind != kind or job.project != project or job.state not in ACTIVE_STATES:
                    continue
                if all(job.params.get(name) == value for name, value in params.items()):
                    return self._view(entry)
        return None

    def busy_reasons(self, project: str) -> Sequence[str]:
        """Tell which jobs of a project are queued or running (what keeps it from being deleted or emptied).

        Args:
            project: the project id.

        Returns:
            The kind of each active job, once (for example ``ml_train``; the interface puts it in words, see
            ``ui.reason.<kind>``); empty when none.
        """
        with self._cond:
            return sorted(
                {
                    entry.job.kind
                    for entry in self._entries.values()
                    if entry.job.project == project and entry.job.state in ACTIVE_STATES
                }
            )

    def cancel(self, job_id: str) -> Job:
        """Cancel a job: a queued one at once, a running one at its next check.

        Asking again for a running job that is already stopping does nothing.

        Args:
            job_id: the job id.

        Returns:
            The job as it is after the request (a running job is still ``running`` until it stops).

        Raises:
            JobNotFound: if there is no such job.
            JobFinished: if the job is already ``done``, ``failed`` or ``cancelled``.
        """
        cleanup: Cleanup | None = None
        with self._cond:
            entry = self._entry(job_id)
            state = entry.job.state
            if state in FINISHED_STATES:
                raise JobFinished(job_id, state)
            if state == RUNNING:
                entry.cancel_requested = True
            else:
                entry.job.state = CANCELLED
                entry.job.finished = utc_now()
                cleanup, entry.cleanup = entry.cleanup, None
                self._prune()
                self._save()
                self._cond.notify_all()
            view = self._view(entry)
        self._clean(cleanup)
        return view

    def forget(self, job_id: str) -> Job:
        """Take a finished job out of the history.

        Args:
            job_id: the job id.

        Returns:
            The job as it was.

        Raises:
            JobNotFound: if there is no such job.
            JobActive: if the job is still queued or running.
        """
        with self._cond:
            entry = self._entry(job_id)
            if entry.job.state not in FINISHED_STATES:
                raise JobActive(job_id, entry.job.state)
            view = self._view(entry)
            del self._entries[job_id]
            self._save()
        return view

    def forget_finished(self, project: str | None = None) -> tuple[str, ...]:
        """Take every finished job out of the history; waiting and running jobs stay.

        Args:
            project: only the jobs of this project; None takes them from every project.

        Returns:
            The ids taken out, oldest first.
        """
        with self._cond:
            gone = tuple(
                key
                for key, entry in self._entries.items()
                if entry.job.state in FINISHED_STATES and (project is None or entry.job.project == project)
            )
            for key in gone:
                del self._entries[key]
            if gone:
                self._save()
        return gone

    def wait(self, job_id: str, timeout: float | None = None) -> Job:
        """Block until a job is finished (or the timeout passes).

        Args:
            job_id: the job id.
            timeout: seconds to wait; None waits as long as it takes.

        Returns:
            The job, finished unless the timeout passed first.

        Raises:
            JobNotFound: if there is no such job.
        """
        with self._cond:
            entry = self._entry(job_id)
            self._cond.wait_for(lambda: entry.job.state in FINISHED_STATES, timeout)
            return self._view(entry)

    def report_progress(
        self, entry: _Entry, done: int, total: int, unit: str = "items", phase: str | None = None
    ) -> None:
        """Record the progress of a running job; the file is written at most once per interval.

        Args:
            entry: the job.
            done: units of work done.
            total: units of work in all.
            unit: what the units count (``items``, ``bytes`` or ``labels``).
            phase: the step of the job, or None.
        """
        with self._cond:
            job = entry.job
            key: StepKey = (phase, unit, total)
            step = entry.steps.get(key)
            if step is None and not entry.steps:  # the first step counts from the start of the job, as before
                entry.steps[key] = _Step(entry.started_at, 0, done)
            elif step is None or done < step.last_done:  # a new step, or the same one started again
                entry.steps[key] = _Step(self._clock(), done, done)
            else:
                step.last_done = done
            job.phase = phase
            job.done = done
            job.total = total
            job.unit = unit
            if self._clock() - self._saved_at >= PERSIST_INTERVAL:
                self._save()

    def poll_cancel(self, entry: _Entry) -> bool:
        """Tell a running job whether it must stop, and remember that it saw it.

        Args:
            entry: the job.

        Returns:
            True when a cancel was requested.
        """
        with self._cond:
            if entry.cancel_requested:
                entry.cancel_seen = True
            return entry.cancel_requested

    def _start_lane(self, lane: str) -> None:
        """Start the worker thread of a lane unless it has one. The caller holds the lock.

        Args:
            lane: the lane.
        """
        if lane in self._threads or not is_lane(lane):
            return
        thread = threading.Thread(target=self._work, args=(lane,), name=f"lane-{lane}", daemon=True)
        self._threads[lane] = thread
        thread.start()

    def _entry(self, job_id: str) -> _Entry:
        """Find a job.

        Args:
            job_id: the job id.

        Returns:
            Its entry.

        Raises:
            JobNotFound: if there is no such job.
        """
        entry = self._entries.get(job_id)
        if entry is None:
            raise JobNotFound(job_id)
        return entry

    def _view(self, entry: _Entry) -> Job:
        """Copy a job for a reader, with its ETA.

        Args:
            entry: the job.

        Returns:
            A copy that nobody else changes.
        """
        job = entry.job
        return replace(
            job, params=dict(job.params), error_params=dict(job.error_params), eta_seconds=self._eta(entry)
        )

    def _eta(self, entry: _Entry) -> int | None:
        """Estimate the seconds left of a running job.

        Args:
            entry: the job.

        Returns:
            The estimate for the current phase, or None before it has run 5 s and done 5% of its total (or
            when the total is unknown).
        """
        job = entry.job
        if job.state != RUNNING or job.total <= 0 or job.done <= 0:
            return None
        step = entry.steps.get((job.phase, job.unit, job.total))
        started_at, first_done = (entry.started_at, 0) if step is None else (step.started_at, step.first_done)
        elapsed = self._clock() - started_at
        progressed = job.done - first_done
        if elapsed < ETA_AFTER_SECONDS or job.done / job.total < ETA_AFTER_FRACTION or progressed <= 0:
            return None
        return round(elapsed / progressed * max(job.total - job.done, 0))

    def _recover(self) -> None:
        """Read ``queue.json``: what was queued or running goes back to the queue or is marked interrupted.

        A damaged file is moved aside as ``queue.damaged.json`` (not lost) and the queue starts empty.

        Raises:
            UnsupportedFormatVersion: if the file was written by a newer version (it is left untouched).
        """
        if not self._path.exists():
            return
        try:
            data = read_json(self._path, FORMAT_VERSION, backup=True)
            items = data.get("jobs", [])
            jobs = [(Job.from_json(item), Resume.from_json(item.get("resume"))) for item in items]
        except (DamagedFile, KeyError, TypeError, ValueError, AttributeError):
            LOGGER.warning("queue.json is damaged; moved aside as %s", DAMAGED_FILE)
            replace_file(self._path, self._path.with_name(DAMAGED_FILE))
            return
        finished = written_at(self._path)  # the last write while the jobs ran, never the restart
        changed = False
        for job, resume in jobs:
            if job.state in ACTIVE_STATES and goes_back(job.state == QUEUED, job.resumed, resume):
                if (
                    job.state == RUNNING
                ):  # it starts again from the beginning: the old progress is not true any more
                    job.resumed += 1
                    job.done, job.total, job.phase = 0, 0, None
                job.state, job.started, changed = QUEUED, None, True
            elif job.state in ACTIVE_STATES:
                job.state, job.finished, job.error_code, job.error_params = FAILED, finished, INTERRUPTED, {}
                changed = True
            self._entries[job.id] = _Entry(job, resume=resume)
        self._prune()
        if changed:
            self._save()

    def _prune(self) -> None:
        """Forget the oldest finished jobs beyond ``RETAIN``; waiting and running ones always stay."""
        finished = [key for key, entry in self._entries.items() if entry.job.state in FINISHED_STATES]
        for key in finished[: max(len(finished) - RETAIN, 0)]:
            del self._entries[key]

    def _save(self) -> None:
        """Write ``queue.json``. A failure is logged: a full disk must not kill the worker.

        The caller holds the lock.
        """
        data: JsonObject = {
            "format_version": FORMAT_VERSION,
            "jobs": [stored(entry.job.to_json(), entry.resume) for entry in self._entries.values()],
        }
        try:
            write_json(self._path, data, backup=True)
        except (AppError, OSError):
            LOGGER.exception("could not write %s", self._path)
        self._saved_at = self._clock()

    def _work(self, lane: str) -> None:
        """Run the jobs of a lane, one at a time, until the scheduler stops.

        Args:
            lane: the lane of this worker.
        """
        while True:
            entry = self._take(lane)
            if entry is None:
                return
            self._execute(entry)

    def _take(self, lane: str) -> _Entry | None:
        """Wait for the next queued job of a lane (``_next``) and mark it running.

        Args:
            lane: the lane.

        Returns:
            The job, or None when the scheduler is stopping.
        """
        with self._cond:
            while not self._stopping:
                entry = self._next(lane)
                if entry is not None:
                    entry.job.state = RUNNING
                    entry.job.started = utc_now()
                    entry.started_at = self._clock()
                    self._save()
                    self._cond.notify_all()
                    return entry
                self._cond.wait()
            return None

    def _queued(self, lane: str) -> Sequence[_Entry]:
        """List the queued jobs of a lane in the order they will run. The caller holds the lock.

        Args:
            lane: the lane.

        Returns:
            The ``first`` jobs, then the others, each in the order they were submitted.
        """
        queued = [
            entry for entry in self._entries.values() if entry.job.state == QUEUED and entry.job.lane == lane
        ]
        return sorted(queued, key=lambda entry: not entry.first)

    def _next(self, lane: str) -> _Entry | None:
        """Give the queued job of a lane that runs next. The caller holds the lock.

        Args:
            lane: the lane.

        Returns:
            The job, or None when nothing is queued in the lane.
        """
        queued = self._queued(lane)
        return queued[0] if queued else None

    def ahead(self, job_id: str) -> int:
        """Count the jobs that run before a queued job: the one running in its lane and those queued first.

        Args:
            job_id: the job.

        Returns:
            How many jobs it waits for (0 for a job that is not queued).

        Raises:
            JobNotFound: if the job does not exist.
        """
        with self._cond:
            entry = self._entries.get(job_id)
            if entry is None:
                raise JobNotFound(job_id)
            if entry.job.state != QUEUED:
                return 0
            lane = entry.job.lane
            running = sum(
                1 for other in self._entries.values() if other.job.lane == lane and other.job.state == RUNNING
            )
            return running + [other.job.id for other in self._queued(lane)].index(job_id)

    def _execute(self, entry: _Entry) -> None:
        """Run a job and record how it ended.

        Args:
            entry: the job, already ``running``.
        """
        result: JsonObject | None = None
        code: str | None = None
        params: Params = {}
        CURRENT_JOB.set(entry.job.id)  # the log lines of this thread name the job until the next one
        if entry.run is None:  # read from queue.json: the function that queued it makes its run again
            error = self.remakes.call(entry.resume, entry.job.id)
            if entry.run is None:
                code, params = (INTERRUPTED, {}) if error is None else (error.code, error.public_params)
        try:
            if entry.run is not None:
                result = entry.run(JobContext(self, entry))
        except AppError as error:
            code, params = error.code, error.public_params
        except Exception:
            LOGGER.exception("job %s (%s) failed", entry.job.id, entry.job.kind)
            code, params = UNKNOWN_CODE, {"code": "job"}
        back = code is None and entry.cancel_seen and entry.app_stop and entry.resume is not None
        if not back:  # a job that goes back to the queue is not over: it keeps its files
            self._clean(entry.cleanup)
        with self._cond:
            job = entry.job
            if back:  # stopped by the app closing: it goes on at the next start
                job.state, job.started, entry.run, entry.cleanup = QUEUED, None, None, None
                self._save()
                return
            job.finished = utc_now()
            job.result = result
            if code is not None:
                job.state, job.error_code, job.error_params = FAILED, code, params
            else:
                job.state = CANCELLED if entry.cancel_seen else DONE
            if job.state == DONE:  # a job that ended well is in no step; a failed one keeps its step
                job.phase = None
            self._prune()
            self._save()
            self._cond.notify_all()
        self.finished.call(job)

    @staticmethod
    def _clean(cleanup: Cleanup | None) -> None:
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
