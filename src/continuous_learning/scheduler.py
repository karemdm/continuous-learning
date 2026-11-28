"""The job queue: an in-process scheduler with lanes, progress, cooperative cancel and ``queue.json``.

A job is a function that gets a ``JobContext`` (to report progress and to ask whether it should stop) and
returns a JSON result. Each lane has one worker thread, so a lane runs one job at a time and runs the jobs in
the order they were submitted (``light`` only for now; one lane per device comes with the ML jobs).

State of a job: ``queued -> running -> done | failed | cancelled``.

- Cancelling a queued job takes effect at once. Cancelling a running job only asks: the job stops at its next
  check of ``context.cancelled()`` and then ends as ``cancelled``, with whatever result it returned. A job
  whose last check came before the request ends as ``done``: it was not stopped.
- An error inside a job ends it as ``failed`` with the code and params of the ``AppError``; any other
  exception is logged and becomes the code ``unknown``. A traceback never reaches the API.
- The queue is written to ``<workspace>/queue.json`` on every state change and, while a job runs, at most
  once a second for its progress. On start every job that was queued or running is marked ``failed`` with the
  code ``interrupted``: an import is never run again behind the user's back. The history of finished jobs
  (the last ``RETAIN``) is kept.
"""

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace

from continuous_learning.errors import UNKNOWN_CODE, AppError, DamagedFile, JobFinished, JobNotFound, Params
from continuous_learning.storage import JsonObject, read_json, replace_file, write_json
from continuous_learning.workspace import Workspace, now_iso

LOGGER = logging.getLogger(__name__)

FORMAT_VERSION = 1
QUEUE_FILE = "queue.json"
DAMAGED_FILE = "queue.damaged.json"
JOB_COUNTER = "job"
LIGHT = "light"
LANES: tuple[str, ...] = (LIGHT,)

QUEUED = "queued"
RUNNING = "running"
DONE = "done"
FAILED = "failed"
CANCELLED = "cancelled"
ACTIVE_STATES: tuple[str, ...] = (QUEUED, RUNNING)
FINISHED_STATES: tuple[str, ...] = (DONE, FAILED, CANCELLED)

INTERRUPTED = "interrupted"
RETAIN = 200  # finished jobs kept in the history
PERSIST_INTERVAL = 1.0  # seconds between two writes caused only by progress
ETA_AFTER_SECONDS = 5.0  # no estimate before the job has run this long...
ETA_AFTER_FRACTION = 0.05  # ...and has done this fraction of its work
SHUTDOWN_TIMEOUT = 10.0  # seconds to wait for a running job to stop on a clean shutdown

Clock = Callable[[], float]


@dataclass
class Job:
    """A job as the API shows it.

    Attributes:
        id: the id (``j0001``, ...), from a counter of the workspace that never repeats.
        kind: what it does (``import_images``, ...).
        lane: the lane it runs in.
        project: the project it works on, or None.
        state: ``queued``, ``running``, ``done``, ``failed`` or ``cancelled``.
        created: UTC time it was submitted.
        params: what the interface needs to describe it (for example the folder), never secrets.
        done: units of work done.
        total: units of work in all (0 while unknown).
        started: UTC time it began to run, or None.
        finished: UTC time it ended, or None.
        result: what the job returned, or None.
        error_code: the code of the failure (``failed`` jobs), or None.
        error_params: values for the text of the code.
        eta_seconds: seconds left; only set on a running job after 5 s and 5% of the work, else None. It is
            computed when the job is read and never stored.
    """

    id: str
    kind: str
    lane: str
    project: str | None
    state: str
    created: str
    params: Params = field(default_factory=dict)
    done: int = 0
    total: int = 0
    started: str | None = None
    finished: str | None = None
    result: JsonObject | None = None
    error_code: str | None = None
    error_params: Params = field(default_factory=dict)
    eta_seconds: int | None = None

    def to_json(self) -> JsonObject:
        """Give the shape written to ``queue.json`` (without the ETA).

        Returns:
            The JSON object of the job.
        """
        return {
            "id": self.id,
            "kind": self.kind,
            "lane": self.lane,
            "project": self.project,
            "state": self.state,
            "created": self.created,
            "params": self.params,
            "progress": {"done": self.done, "total": self.total},
            "started": self.started,
            "finished": self.finished,
            "result": self.result,
            "error_code": self.error_code,
            "error_params": self.error_params,
        }

    @classmethod
    def from_json(cls, data: JsonObject) -> "Job":
        """Read a job from ``queue.json``.

        Args:
            data: the JSON object of the job.

        Returns:
            The job.

        Raises:
            KeyError: if a required field is missing.
            TypeError: if a field has the wrong type.
            ValueError: if a number is not a number.
        """
        progress = data.get("progress") or {}
        project = data.get("project")
        return cls(
            id=str(data["id"]),
            kind=str(data["kind"]),
            lane=str(data["lane"]),
            project=None if project is None else str(project),
            state=str(data["state"]),
            created=str(data["created"]),
            params=dict(data.get("params") or {}),
            done=int(progress.get("done", 0)),
            total=int(progress.get("total", 0)),
            started=data.get("started"),
            finished=data.get("finished"),
            result=data.get("result"),
            error_code=data.get("error_code"),
            error_params=dict(data.get("error_params") or {}),
        )


class JobContext:
    """What a running job gets: where to report progress and how to learn that it must stop."""

    def __init__(self, scheduler: "Scheduler", entry: "_Entry") -> None:
        self._scheduler = scheduler
        self._entry = entry

    def progress(self, done: int, total: int) -> None:
        """Report the work done so far.

        Args:
            done: units of work done.
            total: units of work in all.
        """
        self._scheduler.report_progress(self._entry, done, total)

    def cancelled(self) -> bool:
        """Tell whether the job was asked to stop. Once it says True the job ends as ``cancelled``.

        Returns:
            True when a cancel was requested (or the app is shutting down).
        """
        return self._scheduler.poll_cancel(self._entry)


# What a job runs: it gets the context and returns the result stored in the job.
Run = Callable[[JobContext], JsonObject]
# Called once when the job is over or was cancelled before it started (remove temporary files).
Cleanup = Callable[[], None]


@dataclass
class _Entry:
    """A job with what only this process knows about it.

    Attributes:
        job: the public record.
        run: the function to run (None for a job read from ``queue.json``, which is already finished).
        cleanup: called when the job is over, whatever the outcome.
        cancel_requested: a cancel was asked.
        cancel_seen: the job saw the cancel through ``cancelled()`` (so it really stopped early).
        started_at: clock value when it began to run.
    """

    job: Job
    run: Run | None = None
    cleanup: Cleanup | None = None
    cancel_requested: bool = False
    cancel_seen: bool = False
    started_at: float = 0.0


def interrupted(job: Job, finished: str) -> None:
    """Mark a job that was waiting or running when the app stopped.

    Args:
        job: the job, changed in place.
        finished: the time to record.
    """
    job.state = FAILED
    job.finished = finished
    job.error_code = INTERRUPTED
    job.error_params = {}


class Scheduler:
    """The job queue of an open workspace. Thread-safe; call ``start`` once and ``shutdown`` at the end."""

    def __init__(self, workspace: Workspace, clock: Clock = time.monotonic) -> None:
        self.workspace = workspace
        self._clock = clock
        self._path = workspace.root / QUEUE_FILE
        self._cond = threading.Condition()  # guards everything below
        self._entries: dict[str, _Entry] = {}
        self._threads: list[threading.Thread] = []
        self._stopping = False
        self._saved_at = 0.0
        self._recover()

    def start(self) -> None:
        """Start the worker of each lane. Calling it again does nothing."""
        with self._cond:
            if self._threads:
                return
            self._stopping = False
            for lane in LANES:
                thread = threading.Thread(target=self._work, args=(lane,), name=f"lane-{lane}", daemon=True)
                self._threads.append(thread)
                thread.start()

    def shutdown(self, timeout: float = SHUTDOWN_TIMEOUT) -> None:
        """Stop the workers: running jobs are asked to cancel and waited for, up to a timeout.

        Jobs still queued stay in ``queue.json`` and become ``interrupted`` at the next start, as does
        a job that did not stop in time.

        Args:
            timeout: seconds to wait for each lane.
        """
        with self._cond:
            self._stopping = True
            for entry in self._entries.values():
                if entry.job.state == RUNNING:
                    entry.cancel_requested = True
            self._cond.notify_all()
            threads = list(self._threads)
        for thread in threads:
            thread.join(timeout)
        with self._cond:
            self._threads = [thread for thread in threads if thread.is_alive()]
            self._save()

    def submit(
        self,
        kind: str,
        run: Run,
        project: str | None = None,
        params: Params | None = None,
        lane: str = LIGHT,
        cleanup: Cleanup | None = None,
    ) -> Job:
        """Add a job to the end of its lane.

        Args:
            kind: what the job does.
            run: the function to run; it gets a ``JobContext`` and returns the result.
            project: the project it works on, if any.
            params: what the interface needs to describe the job.
            lane: the lane to run it in.
            cleanup: called once when the job is over (any outcome) or cancelled before it started.

        Returns:
            The new job, ``queued``.

        Raises:
            ValueError: if the lane does not exist (a programming error).
        """
        if lane not in LANES:
            raise ValueError(f"unknown lane {lane}")
        with self._cond:
            number = self.workspace.next_id(JOB_COUNTER)
            job = Job(f"j{number:04d}", kind, lane, project, QUEUED, now_iso(), dict(params or {}))
            self._entries[job.id] = _Entry(job, run, cleanup)
            self._save()
            self._cond.notify_all()
            return self._view(self._entries[job.id])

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
                entry.job.finished = now_iso()
                cleanup, entry.cleanup = entry.cleanup, None
                self._prune()
                self._save()
                self._cond.notify_all()
            view = self._view(entry)
        self._clean(cleanup)
        return view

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

    def report_progress(self, entry: _Entry, done: int, total: int) -> None:
        """Record the progress of a running job; the file is written at most once per interval.

        Args:
            entry: the job.
            done: units of work done.
            total: units of work in all.
        """
        with self._cond:
            entry.job.done = done
            entry.job.total = total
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
            The estimate, or None before 5 s of work and 5% of the total (or when the total is unknown).
        """
        job = entry.job
        if job.state != RUNNING or job.total <= 0 or job.done <= 0:
            return None
        elapsed = self._clock() - entry.started_at
        if elapsed < ETA_AFTER_SECONDS or job.done / job.total < ETA_AFTER_FRACTION:
            return None
        return round(elapsed / job.done * max(job.total - job.done, 0))

    def _recover(self) -> None:
        """Read ``queue.json`` and mark what was queued or running as interrupted.

        A damaged file is moved aside as ``queue.damaged.json`` (not lost) and the queue starts empty.

        Raises:
            UnsupportedFormatVersion: if the file was written by a newer version (it is left untouched).
        """
        if not self._path.exists():
            return
        try:
            data = read_json(self._path, FORMAT_VERSION)
            jobs = [Job.from_json(item) for item in data.get("jobs", [])]
        except (DamagedFile, KeyError, TypeError, ValueError, AttributeError):
            LOGGER.warning("queue.json is damaged; moved aside as %s", DAMAGED_FILE)
            replace_file(self._path, self._path.with_name(DAMAGED_FILE))
            return
        finished = now_iso()
        changed = False
        for job in jobs:
            if job.state in ACTIVE_STATES:
                interrupted(job, finished)
                changed = True
            self._entries[job.id] = _Entry(job)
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
            "jobs": [entry.job.to_json() for entry in self._entries.values()],
        }
        try:
            write_json(self._path, data)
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
        """Wait for the oldest queued job of a lane and mark it running.

        Args:
            lane: the lane.

        Returns:
            The job, or None when the scheduler is stopping.
        """
        with self._cond:
            while not self._stopping:
                for entry in self._entries.values():
                    if entry.job.state == QUEUED and entry.job.lane == lane:
                        entry.job.state = RUNNING
                        entry.job.started = now_iso()
                        entry.started_at = self._clock()
                        self._save()
                        self._cond.notify_all()
                        return entry
                self._cond.wait()
            return None

    def _execute(self, entry: _Entry) -> None:
        """Run a job and record how it ended.

        Args:
            entry: the job, already ``running``.
        """
        result: JsonObject | None = None
        code: str | None = None
        params: Params = {}
        try:
            if entry.run is not None:
                result = entry.run(JobContext(self, entry))
        except AppError as error:
            code, params = error.code, dict(error.params)
        except Exception:
            LOGGER.exception("job %s (%s) failed", entry.job.id, entry.job.kind)
            code, params = UNKNOWN_CODE, {"code": "job"}
        self._clean(entry.cleanup)
        with self._cond:
            job = entry.job
            job.finished = now_iso()
            job.result = result
            if code is not None:
                job.state, job.error_code, job.error_params = FAILED, code, params
            else:
                job.state = CANCELLED if entry.cancel_seen else DONE
            self._prune()
            self._save()
            self._cond.notify_all()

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
