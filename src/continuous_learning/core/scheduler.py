"""The job queue: an in-process scheduler with lanes, progress, cooperative cancel and ``queue.json``.

A job is a function that gets a ``JobContext`` (to report progress and to ask whether it should stop) and
returns a JSON result. Each lane has one worker thread, so a lane runs one job at a time and runs the jobs in
the order they were submitted, except that a job submitted with ``first`` (one a person is waiting for, such
as the image encoding of click-to-segment) runs before the queued jobs without it. Lanes: ``light`` (short
work in the server), ``scan`` (the health measures of the images, which the app queues by itself when Curation
opens: a long scan never holds up an import a person asked for) and one lane per device (``cpu``, ``mps``,
``cuda:N``) for the heavy jobs that run a worker, so a computer with a GPU runs one heavy job on the GPU and
one on the CPU at the same time, never two on the same device. A device lane starts with its first job; a
heavy job records its ``device`` (the lane), never the project configuration.

State of a job: ``queued -> running -> done | failed | cancelled``.

- Cancelling a queued job takes effect at once. Cancelling a running job only asks: the job stops at its next
  check of ``context.cancelled()`` and then ends as ``cancelled``, with whatever result it returned. A job
  whose last check came before the request ends as ``done``: it was not stopped. A stop because the app closes
  is no cancel by a person: the job goes back to the queue if it can resume, else it ends ``failed`` with the
  code ``interrupted``, as after a crash.
- An error inside a job ends it as ``failed`` with the code and params of the ``AppError``; any other
  exception is logged and becomes the code ``unknown``. A traceback never reaches the API.
- The queue is written to ``<workspace>/queue.json`` on every state change and, while a job runs, at most
  once a second for its progress (``core/queue_file.py``). On start the jobs that can resume go back to the
  queue and every other job that was queued or running is marked ``failed`` with the code ``interrupted``
  (``core/restart.py``). The history of the last finished jobs is kept.
"""

import logging
import re
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace

from continuous_learning.core.disk_space import WRITING_KINDS, require_free_space
from continuous_learning.core.errors import UNKNOWN_CODE, AppError, Params
from continuous_learning.core.errors_install import MlEnvBusy
from continuous_learning.core.errors_jobs import (
    JobActive,
    JobFinished,
    JobNotFound,
    JobNotResumable,
    JobTwinActive,
)
from continuous_learning.core.finish_listeners import FinishListeners
from continuous_learning.core.job import (
    ACTIVE_STATES,
    CANCELLED,
    FINISHED_STATES,
    INTERRUPTED,
    QUEUED,
    RUNNING,
    UNIT_ITEMS,
    Job,
)
from continuous_learning.core.job_entry import (
    Cleanup,
    Entry,
    JobContext,
    Run,
    StepKey,
    clean_up,
    eta_seconds,
    lane_queue,
    record_end,
    record_step,
)
from continuous_learning.core.logs import CURRENT_JOB
from continuous_learning.core.queue_file import QUEUE_FILE, prune, read_queue, write_queue
from continuous_learning.core.restart import Remakes, Resume, goes_on, ran_seconds
from continuous_learning.core.storage import JsonObject, utc_now
from continuous_learning.core.workspace import Workspace

LOGGER = logging.getLogger(__name__)

JOB_COUNTER = "job"
LIGHT = "light"
SCAN = "scan"  # reads every image of a project in the background, beside the light lane
LANES: tuple[str, ...] = (LIGHT, SCAN)  # started with the scheduler; device lanes start with their first job
DEVICE_LANE = re.compile(r"^(cpu|mps|cuda:\d+)$")

PERSIST_INTERVAL = 1.0  # seconds between two writes caused only by progress
SHUTDOWN_TIMEOUT = 10.0  # seconds to wait for a running job to stop on a clean shutdown

Clock = Callable[[], float]


def is_lane(name: str) -> bool:
    """Tell whether a lane exists.

    Args:
        name: the lane.

    Returns:
        True for ``light``, ``scan`` and a device lane (``cpu``, ``mps``, ``cuda:N``).
    """
    return name in LANES or bool(DEVICE_LANE.match(name))


def belongs_to(job: Job, project: str) -> bool:
    """Tell whether a job is one of a project's: it works on the project, or it made the project.

    Args:
        job: the job.
        project: the project id.

    Returns:
        True when the project of the job, or the project its result names, is this one.
    """
    made = job.result.get("project") if isinstance(job.result, dict) else None
    return (job.project or made) == project


class Scheduler:
    """The job queue of an open workspace. Thread-safe; call ``start`` once and ``shutdown`` at the end."""

    def __init__(self, workspace: Workspace, clock: Clock = time.monotonic) -> None:
        self.workspace = workspace
        self._clock = clock
        self._path = workspace.root / QUEUE_FILE
        self._cond = threading.Condition()  # guards everything below
        self._entries: dict[str, Entry] = {}
        self._threads: dict[str, threading.Thread] = {}
        self.finished: FinishListeners[Job] = FinishListeners()  # told after each job ends (``finished.add``)
        self.forgotten: FinishListeners[Job] = FinishListeners()  # told after a job leaves the history
        self.remakes = Remakes(self._cond)  # makes the jobs of queue.json again (``add`` before ``start``)
        self._started = False
        self._stopping = False
        self._held = 0  # while above zero, no lane starts a job (``hold``)
        self._left: frozenset[str] = frozenset()  # the jobs of queue.json a command leaves to the server
        self._saved_at = 0.0
        self._recover()

    def start(self, only_mine: bool = False) -> None:
        """Start the light and scan lanes and every lane that already has jobs.

        Calling it again does nothing.

        Args:
            only_mine: a command that runs the app inside itself: the jobs waiting in ``queue.json`` stay as
                they are for the server, and the lanes start only the jobs this process queues or resumes.
        """
        with self._cond:
            if self._started:
                return
            self._started = True
            if only_mine:  # read from queue.json: no run yet (``remakes`` makes it again when it starts)
                waiting = (entry for entry in self._entries.values() if entry.job.state == QUEUED)
                self._left = frozenset(entry.job.id for entry in waiting if entry.run is None)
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

    def request_stop(self) -> None:
        """Ask the lanes to stop without waiting: running jobs are asked to cancel, no job starts any more.

        ``shutdown`` waits for them; a caller that stops other things too asks here first, so the lanes
        stop while it waits for the rest.
        """
        with self._cond:
            self._stopping = True
            for entry in self._entries.values():
                if entry.job.state == RUNNING:
                    entry.app_stop = entry.app_stop or not entry.cancel_requested  # a person's cancel stays
                    entry.cancel_requested = True
            self._cond.notify_all()

    def shutdown(self, timeout: float = SHUTDOWN_TIMEOUT, deadline: float | None = None) -> None:
        """Stop the workers: running jobs are asked to cancel and waited for, up to one deadline for all.

        Jobs still queued stay in ``queue.json`` for the next start (``core/restart.py``), as does a job that
        did not stop in time; a running job that can resume and stops goes back to the queue.

        Args:
            timeout: seconds to wait for all the lanes together, when no deadline is given.
            deadline: the ``time.monotonic()`` value by which every lane must have stopped.
        """
        self.request_stop()
        end = time.monotonic() + timeout if deadline is None else deadline
        with self._cond:
            threads = dict(self._threads)
        for thread in threads.values():
            thread.join(max(0.0, end - time.monotonic()))
        with self._cond:
            self._threads = {lane: thread for lane, thread in threads.items() if thread.is_alive()}
            self._started = False
            self._save()

    @contextmanager
    def hold(self) -> Iterator[None]:
        """Keep every lane from starting a job until the block ends; jobs submitted meanwhile wait.

        A caller checks that nothing is queued or running inside the block and then acts, so no job starts
        between the check and the act. Blocks may nest.

        Yields:
            Nothing; no job starts inside the ``with`` block.
        """
        with self._cond:
            self._held += 1
        try:
            yield
        finally:
            with self._cond:
                self._held -= 1
                self._cond.notify_all()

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
            lane: the lane to run it in: ``light``, ``scan`` or a device (``cpu``, ``mps``, ``cuda:N``), which
                is then recorded as the ``device`` of the job.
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
            job.device = lane if DEVICE_LANE.match(lane) else None
            self._entries[job.id] = Entry(job, run, cleanup, resume, first=first)
            if self._started and not self._stopping:
                self._start_lane(lane)
            self._save()
            self._cond.notify_all()
            return self._view(self._entries[job.id])

    def submit_once(
        self,
        kind: str,
        run: Run,
        project: str | None = None,
        params: Params | None = None,
        lane: str = LIGHT,
        cleanup: Cleanup | None = None,
        resume: Resume | None = None,
        first: bool = False,
        same: Mapping[str, object] | None = None,
        covers: Callable[[Job], bool] | None = None,
    ) -> Job:
        """Add a job like ``submit``, unless a job asking for the same work is already waiting or running.

        The check and the submit happen under the lock of the queue, so two requests at the same moment queue
        one job and both get it. Do the slow work (device probe, consent check) before calling it.

        Args:
            kind: what the job does.
            run: the function to run; it gets a ``JobContext`` and returns the result.
            project: the project it works on, if any.
            params: what the interface needs to describe the job.
            lane: the lane to run it in (see ``submit``).
            cleanup: called once when the job is over (see ``submit``).
            resume: how to make the job again after a restart (see ``submit``).
            first: a person waits for it (see ``submit``).
            same: the values that identify the work (see ``find_active``); None takes all of ``params``.
            covers: also asked of the job found; it is taken only when this answers True.

        Returns:
            The newest job of the same ``kind`` and ``project`` with equal ``same`` values that is waiting or
            running (and that ``covers`` accepts), or the new job.

        Raises:
            ValueError: if the lane does not exist (a programming error).
            DiskSpaceLow: if a new job that writes (``WRITING_KINDS``) finds the drive of the workspace short.
        """
        with self._cond:
            twin = self.find_active(kind, project, dict(params or {}) if same is None else same)
            if twin is not None and (covers is None or covers(twin)):
                return twin
            return self.submit(kind, run, project, params, lane, cleanup, resume, first)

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
            if any(
                DEVICE_LANE.match(e.job.lane) and e.job.state in ACTIVE_STATES for e in self._entries.values()
            ):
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
            project: only the jobs of this project; None lists all. A job that made the project (an archive
                import) belongs to it too: its result names it.

        Returns:
            Copies of the jobs, with their ETA.
        """
        with self._cond:
            entries = reversed(list(self._entries.values()))
            return [
                self._view(entry) for entry in entries if project is None or belongs_to(entry.job, project)
            ]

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
            ``ui.reason.<kind>``); a job that is a step of a bigger action (``step_of`` in its params) gives
            the kind of that action. Empty when none.
        """
        with self._cond:
            return sorted(
                {
                    str(entry.job.params.get("step_of", entry.job.kind))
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
                entry.cancel_requested = entry.job.cancel_requested = True
                self._save()
            else:
                entry.job.state = CANCELLED
                entry.job.finished = utc_now()
                entry.job.resumable = entry.resume is not None
                cleanup, entry.cleanup = entry.cleanup, None
                prune(self._entries)
                self._save()
                self._cond.notify_all()
            view = self._view(entry)
        if state != RUNNING:
            clean_up(cleanup)
            self.finished.call(entry.job)
        return view

    def resume(self, job_id: str) -> Job:
        """Put a cancelled or interrupted job back in the queue, so it goes on from where it stopped.

        The job keeps its id and with it its run folder: its function makes the run again when the lane takes
        it (``core/restart.py``), and the worker keeps what the earlier attempts finished.

        Args:
            job_id: the job id.

        Returns:
            The job, ``queued``.

        Raises:
            JobNotFound: if there is no such job.
            JobActive: if the job is still waiting or running.
            JobNotResumable: if it ended done or failed for another reason, or cannot be made again.
            JobTwinActive: if another job doing the same work is waiting or running.
        """
        with self._cond:
            entry = self._entry(job_id)
            job = entry.job
            if job.state not in FINISHED_STATES:
                raise JobActive(job_id, job.state)
            if not job.resumable or not self.remakes.knows(entry.resume):
                raise JobNotResumable(job_id)
            twin = self.find_active(job.kind, job.project, job.params)
            if twin is not None:
                raise JobTwinActive(job_id, twin.id)
            job.earlier_seconds += ran_seconds(job.started, job.finished or utc_now())
            job.state, job.started, job.finished, job.result = QUEUED, None, None, None
            job.error_code, job.error_params, job.cancel_requested, job.resumable = None, {}, False, False
            job.done, job.total, job.phase, job.kept, job.eta_seconds = 0, 0, None, 0, None
            job.resumed += 1  # the Runs and Activity screens tell it went on from where it stopped
            entry.run, entry.cleanup, entry.steps = None, None, {}
            entry.app_stop = entry.cancel_requested = entry.cancel_seen = False
            if self._started and not self._stopping:
                self._start_lane(job.lane)
            self._save()
            self._cond.notify_all()
            return self._view(entry)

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
        self.forgotten.call(view)
        return view

    def forget_finished(self, project: str | None = None) -> tuple[str, ...]:
        """Take every finished job out of the history; waiting, running and resumable (paused) jobs stay.

        A resumable job keeps its run folder for Resume: only deleting its run throws that work away.

        Args:
            project: only the jobs of this project; None takes them from every project.

        Returns:
            The ids taken out, oldest first.
        """
        with self._cond:
            gone = [
                self._view(entry)
                for entry in self._entries.values()
                if entry.job.state in FINISHED_STATES
                and not entry.job.resumable
                and (project is None or belongs_to(entry.job, project))
            ]
            for job in gone:
                del self._entries[job.id]
            if gone:
                self._save()
        for job in gone:
            self.forgotten.call(job)
        return tuple(job.id for job in gone)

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
        self,
        entry: Entry,
        done: int,
        total: int,
        unit: str = UNIT_ITEMS,
        phase: str | None = None,
        kept: int = 0,
    ) -> None:
        """Record the progress of a running job; the file is written at most once per interval.

        Args:
            entry: the job.
            done: units of work done.
            total: units of work in all.
            unit: what the units count (``items``, ``bytes`` or ``labels``).
            phase: the step of the job, or None.
            kept: units of ``done`` an earlier attempt finished (a job that resumed after a restart).
        """
        with self._cond:
            job = entry.job
            key: StepKey = (phase, unit, total)
            record_step(entry, key, done, self._clock(), kept)
            job.phase = phase
            job.done = done
            job.total = total
            job.unit = unit
            job.kept = min(kept, done)  # a worker may name its kept images before it passes them
            if self._clock() - self._saved_at >= PERSIST_INTERVAL:
                self._save()

    def report_params(self, entry: Entry, params: Params) -> None:
        """Add values to the params of a running job; they reach ``queue.json`` with its next progress.

        Args:
            entry: the job.
            params: the values, by name.
        """
        with self._cond:
            entry.job.params.update(params)

    def poll_cancel(self, entry: Entry) -> bool:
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

    def device_busy(self) -> bool:
        """Tell whether a heavy job (training, a fit, a prediction) is running in a device lane right now.

        Returns:
            True when some job of a ``cpu``, ``mps`` or ``cuda:N`` lane is running.
        """
        with self._cond:
            return any(
                DEVICE_LANE.match(entry.job.lane) and entry.job.state == RUNNING
                for entry in self._entries.values()
            )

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
            entry = self._entry(job_id)
            if entry.job.state != QUEUED:
                return 0
            lane = entry.job.lane
            running = sum(
                1 for other in self._entries.values() if other.job.lane == lane and other.job.state == RUNNING
            )
            return running + [other.job.id for other in lane_queue(self._entries.values(), lane)].index(
                job_id
            )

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

    def _entry(self, job_id: str) -> Entry:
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

    def _view(self, entry: Entry) -> Job:
        """Copy a job for a reader, with its ETA.

        Args:
            entry: the job.

        Returns:
            A copy that nobody else changes.
        """
        job = entry.job
        return replace(
            job,
            params=dict(job.params),
            error_params=dict(job.error_params),
            eta_seconds=eta_seconds(entry, self._clock()),
            pausable=goes_on(entry.resume),
        )

    def _recover(self) -> None:
        """Read ``queue.json`` (``core/queue_file.py``) and write it back when a job changed.

        Raises:
            UnsupportedFormatVersion: if the file was written by a newer version (it is left untouched).
        """
        self._entries, changed = read_queue(self._path)
        prune(self._entries)
        if changed:
            self._save()

    def _save(self) -> None:
        """Write ``queue.json``; a failure is logged. The caller holds the lock."""
        write_queue(self._path, self._entries)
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

    def _take(self, lane: str) -> Entry | None:
        """Wait for the next queued job of a lane (``_next``) and mark it running.

        Args:
            lane: the lane.

        Returns:
            The job, or None when the scheduler is stopping.
        """
        with self._cond:
            while not self._stopping:
                entry = None if self._held else self._next(lane)
                if entry is not None:
                    entry.job.state = RUNNING
                    entry.job.started = utc_now()
                    entry.started_at = self._clock()
                    self._save()
                    self._cond.notify_all()
                    return entry
                self._cond.wait()
            return None

    def _next(self, lane: str) -> Entry | None:
        """Give the queued job of a lane that runs next. The caller holds the lock.

        Args:
            lane: the lane.

        Returns:
            The job, or None when nothing is queued in the lane.
        """
        queued = lane_queue(self._entries.values(), lane)
        return next((entry for entry in queued if entry.job.id not in self._left), None)

    def _execute(self, entry: Entry) -> None:
        """Run a job and record how it ended.

        Args:
            entry: the job, already ``running``.
        """
        result: JsonObject | None = None
        code: str | None = None
        params: Params = {}
        resumable = False  # the job failed with an error that lets it resume once the cause is fixed
        CURRENT_JOB.set(entry.job.id)  # the log lines of this thread name the job until the next one
        if entry.run is None:  # read from queue.json: the function that queued it makes its run again
            error = self.remakes.call(entry.resume, entry.job.id)
            if entry.run is None:
                code, params = (INTERRUPTED, {}) if error is None else (error.code, error.public_params)
        try:
            if entry.run is not None:
                result = entry.run(JobContext(self, entry))
        except AppError as error:
            code, params, resumable = error.code, error.public_params, error.resumable
        except Exception:
            LOGGER.exception("job %s (%s) failed", entry.job.id, entry.job.kind)
            code, params = UNKNOWN_CODE, {"code": "job"}
        back = code is None and entry.cancel_seen and entry.app_stop and goes_on(entry.resume)
        if not back:  # a job that goes back to the queue is not over: it keeps its files
            clean_up(entry.cleanup)
        with self._cond:
            job = entry.job
            if back:  # stopped by the app closing: it goes on at the next start
                job.earlier_seconds += ran_seconds(job.started, utc_now())
                job.state, job.started, entry.run, entry.cleanup = QUEUED, None, None, None
                job.resumed += 1  # the Runs and Activity screens tell it started again
                job.done, job.total, job.phase, job.eta_seconds = (
                    0,
                    0,
                    None,
                    None,
                )  # told again by the next attempt
                job.kept = 0
                self._save()
                return
            record_end(entry, result, code, params, resumable)
            prune(self._entries)
            self._save()
            self._cond.notify_all()
        self.finished.call(job)
