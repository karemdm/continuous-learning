"""Restart: which jobs go back to the queue when the app starts again, and how their run is made again.

A job that can be made again (``Scheduler.submit`` got a ``Resume``: the name of the function that queued it
and its arguments) goes back to the queue on start instead of failing: the ML jobs that only compute and
write their result at the end (a learning, a prediction, a measure), never an import, an export, an install
or anything else that changes the person's data. Its run is made again by calling that function (registered
with ``Scheduler.remakes.add``) with the same arguments, on the thread of its lane (``Remakes.call``): its
call to ``submit`` fills the waiting job instead of adding one, so the job keeps its id, and with it its run
folder ``runs/<job id>``.

- A job found running goes back at most ``MAX_RESUMES`` times (``crashes`` counts them), so a job that itself
  brings the app down does not loop; a job found queued never ran in the last session and keeps waiting.
- A job whose ``Resume`` says it cannot go on from the middle (``midway`` False: an import or an export that
  writes the person's data) is made again only while it never started: found queued it keeps waiting, found
  running (or stopped by the app closing, or cancelled while it ran) it ends as the next items say.
- Every other job that was queued or running is marked ``failed`` with the code ``interrupted``, ``finished``
  being the last time it was written, never the restart: ``queue.json`` is written whole on every change and,
  while a job runs, for its progress, so the time the file was last written (``written_at``) is the last
  write of every job that was still running.
- A job that the function cannot queue again (an ``AppError``: its version was deleted, its examples are
  gone...) fails with that code; any other failure, or a function nobody registered, gives ``interrupted``.
- On a clean shutdown a running job that can be made again is asked to stop and goes back to the queue
  (``JobContext.resumes_later`` tells it to keep its files); it counts in ``resumed`` (the screens say the run
  was resumed) but not in ``crashes``, so it does not use up the crash restart.
- ``earlier_seconds`` adds up the time the attempts before the last one ran, so a run's duration is not only
  the last attempt.
- A job that can be made again and that a person cancelled, or that ended ``interrupted``, stays
  ``resumable``: it keeps its ``resume`` and its run folder, and ``Scheduler.resume`` puts it back in the
  queue with the same id when a person asks, so it goes on from the phase and the item it had reached.
"""

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from continuous_learning.core.errors import AppError
from continuous_learning.core.storage import JsonObject, utc_now

LOGGER = logging.getLogger(__name__)

MAX_RESUMES = 1  # times a job found running at start goes back to the queue (so a crashing job stops)

# Queues a job again from the ``args`` of its ``Resume`` (keyword arguments); its return value is not used.
Remake = Callable[..., object]


@dataclass(frozen=True)
class Resume:
    """How a job is made again after a restart: the function that queued it, by name, and its arguments.

    Attributes:
        name: the name the function was registered under (``Remakes.add``).
        args: its keyword arguments, JSON values only (never secrets); the device is the resolved one, so the
            job goes back to the lane it was in.
        midway: the job can be made again after it started (it keeps or rewrites what it had done); False
            for a job made again only while it never started.
    """

    name: str
    args: JsonObject
    midway: bool = True

    def to_json(self) -> JsonObject:
        """Give the shape written in ``queue.json``.

        Returns:
            ``{name, args}``, with ``midway`` only when it is False.
        """
        shape: JsonObject = {"name": self.name, "args": self.args}
        return shape if self.midway else {**shape, "midway": False}

    @classmethod
    def from_json(cls, data: object) -> "Resume | None":
        """Read the ``resume`` of a job in ``queue.json``.

        Args:
            data: the value, or None for a job that cannot be made again.

        Returns:
            The record, or None when there is none or it is not ``{name, args}``.
        """
        if not isinstance(data, dict):
            return None
        name, args = data.get("name"), data.get("args")
        if not isinstance(name, str) or not isinstance(args, dict):
            return None
        return cls(name, dict(args), data.get("midway") is not False)


def goes_on(resume: Resume | None) -> bool:
    """Tell whether a job that started can be made again (after a restart, a stop or a cancel).

    Args:
        resume: how to make it again, or None.

    Returns:
        True for a ``Resume`` that can be made again after its job started.
    """
    return resume is not None and resume.midway


def stored(job: JsonObject, resume: Resume | None) -> JsonObject:
    """Give a job as ``queue.json`` keeps it: with its ``resume`` until it is over for good.

    Args:
        job: the job (``Job.to_json``).
        resume: how to make it again, or None.

    Returns:
        The job and its ``resume`` (None once the job has its ``finished`` time, unless it can still be
        resumed: ``resumable``).
    """
    kept = resume is not None and (not job.get("finished") or job.get("resumable") is True)
    return {**job, "resume": resume.to_json() if kept and resume is not None else None}


def goes_back(queued: bool, crashes: int, resume: Resume | None) -> bool:
    """Tell whether a job found waiting or running at start goes back to the queue.

    Args:
        queued: the job was waiting (it never ran in the last session).
        crashes: how many times it was already found running after a crash.
        resume: how to make it again, or None.

    Returns:
        True for a job that can be made again, when it was waiting, or when it can go on from the middle and
        went back fewer than ``MAX_RESUMES`` times.
    """
    return resume is not None and (queued or (resume.midway and crashes < MAX_RESUMES))


def ran_seconds(started: str | None, ended: str) -> int:
    """Give how long an attempt of a job ran.

    Args:
        started: the time it began, or None.
        ended: the time it stopped.

    Returns:
        Whole seconds, 0 when a time is missing or unreadable.
    """
    try:
        return max(
            int((datetime.fromisoformat(ended) - datetime.fromisoformat(started or "")).total_seconds()), 0
        )
    except ValueError:
        return 0


def written_at(path: Path) -> str:
    """Give the time a file was last written, as the files of the app write times.

    Args:
        path: the file.

    Returns:
        UTC time in ISO 8601, to the second; now when the file cannot be read.
    """
    try:
        when = datetime.fromtimestamp(path.stat().st_mtime, UTC)
    except OSError:
        return utc_now()
    return when.isoformat(timespec="seconds")


class Remakes:
    """The functions that queue jobs again, by name, and the job each thread is making again.

    The app registers the functions (``add``) before the scheduler starts; the scheduler calls the rest.

    Args:
        lock: the lock of the scheduler; ``making`` and ``claim`` are called with it held.
    """

    def __init__(self, lock: threading.Condition) -> None:
        self._lock = lock
        self._functions: dict[str, Remake] = {}
        self._making: dict[int, str] = {}  # thread id -> the id of the job its call fills

    def knows(self, resume: Resume | None) -> bool:
        """Tell whether a ``Resume`` names a registered function.

        Args:
            resume: how to make a job again, or None.

        Returns:
            True when the job can be made again in this app.
        """
        with self._lock:
            return resume is not None and resume.name in self._functions

    def add(self, name: str, remake: Remake) -> None:
        """Register a function.

        Args:
            name: the name a ``Resume`` gives.
            remake: called with the ``args`` of the ``Resume``.
        """
        with self._lock:
            self._functions[name] = remake

    def making(self) -> set[str]:
        """Give the jobs being made again (``find_active`` does not take them for a twin).

        Returns:
            Their ids.
        """
        return set(self._making.values())

    def claim(self) -> str | None:
        """Take the job this thread is making again, for its first ``submit``.

        Returns:
            Its id, or None when the thread makes no job again.
        """
        return self._making.pop(threading.get_ident(), None)

    def call(self, resume: Resume | None, job_id: str) -> AppError | None:
        """Call the function of a ``Resume`` on this thread, so that its ``submit`` fills the job.

        Args:
            resume: how to make the job again, or None.
            job_id: the job.

        Returns:
            The ``AppError`` that kept the function from queueing the job, else None (whether the job got its
            run is for the scheduler to see).
        """
        remake = None if resume is None else self._functions.get(resume.name)
        if resume is None or remake is None:
            return None
        thread = threading.get_ident()
        with self._lock:
            self._making[thread] = job_id
        try:
            remake(**resume.args)
        except AppError as error:
            return error
        except Exception:
            LOGGER.exception("job %s could not be made again", job_id)
        finally:
            with self._lock:
                self._making.pop(thread, None)
        return None
