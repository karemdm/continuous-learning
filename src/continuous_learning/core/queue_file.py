"""``queue.json``: the jobs of a workspace on disk, read back on start and written on every change.

On start the jobs that can resume go back to the queue and every other job that was queued or running is
marked ``failed`` with the code ``interrupted`` (``core/restart.py``). A damaged file is moved aside as
``queue.damaged.json`` (not lost) and the queue starts empty. The history of finished jobs (the last
``RETAIN``) is kept.
"""

import logging
from pathlib import Path

from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_projects import DamagedFile
from continuous_learning.core.job import (
    ACTIVE_STATES,
    CANCELLED,
    FAILED,
    FINISHED_STATES,
    INTERRUPTED,
    QUEUED,
    RUNNING,
    Job,
)
from continuous_learning.core.job_entry import Entry
from continuous_learning.core.restart import Resume, goes_back, goes_on, ran_seconds, stored, written_at
from continuous_learning.core.storage import JsonObject, read_json, replace_file, write_json

LOGGER = logging.getLogger(__name__)

FORMAT_VERSION = 1
QUEUE_FILE = "queue.json"
DAMAGED_FILE = "queue.damaged.json"
RETAIN = 200  # finished jobs kept in the history


def read_queue(path: Path) -> tuple[dict[str, Entry], bool]:
    """Read ``queue.json``: what was queued or running goes back to the queue or is marked interrupted.

    Args:
        path: the file.

    Returns:
        The entries by job id, in the order of the file, and whether a job changed (so the file must be
        written again). No file, or a damaged one, gives no entries.

    Raises:
        UnsupportedFormatVersion: if the file was written by a newer version (it is left untouched).
    """
    if not path.exists():
        return {}, False
    try:
        data = read_json(path, FORMAT_VERSION, backup=True)
        items = data.get("jobs", [])
        jobs = [(Job.from_json(item), Resume.from_json(item.get("resume"))) for item in items]
    except (DamagedFile, KeyError, TypeError, ValueError, AttributeError):
        LOGGER.warning("queue.json is damaged; moved aside as %s", DAMAGED_FILE)
        replace_file(path, path.with_name(DAMAGED_FILE))
        return {}, False
    finished = written_at(path)  # the last write while the jobs ran, never the restart
    entries: dict[str, Entry] = {}
    changed = False
    for job, resume in jobs:
        changed = _recover(job, resume, finished) or changed
        entries[job.id] = Entry(job, resume=resume)
    return entries, changed


def _recover(job: Job, resume: Resume | None, finished: str) -> bool:
    """Send a job that was queued or running back to the queue, or mark it interrupted.

    A running job a person asked to cancel ends ``cancelled``: it does not run again by itself (a person may
    resume it when it has a ``Resume``).

    Args:
        job: the job read from the file (changed in place).
        resume: how to make it again, or None.
        finished: the time an interrupted job ends at.

    Returns:
        True when the job changed.
    """
    if job.state not in ACTIVE_STATES:
        return False
    if job.cancel_requested:
        job.state, job.finished, job.resumable = CANCELLED, finished, goes_on(resume)
        return True
    if goes_back(job.state == QUEUED, job.crashes, resume):
        if job.state == RUNNING:  # its progress is told again by the next attempt
            job.resumed += 1
            job.crashes += 1
            job.earlier_seconds += ran_seconds(job.started, finished)
            job.done, job.total, job.phase, job.kept = 0, 0, None, 0
        job.state, job.started = QUEUED, None
    else:
        job.state, job.finished, job.error_code, job.error_params = FAILED, finished, INTERRUPTED, {}
        job.resumable = goes_on(resume)  # a person may still resume it (``Scheduler.resume``)
    return True


def prune(entries: dict[str, Entry]) -> None:
    """Forget the oldest finished jobs beyond ``RETAIN``; waiting and running ones always stay.

    Args:
        entries: the entries by job id, oldest first (changed in place).
    """
    finished = [key for key, entry in entries.items() if entry.job.state in FINISHED_STATES]
    for key in finished[: max(len(finished) - RETAIN, 0)]:
        del entries[key]


def write_queue(path: Path, entries: dict[str, Entry]) -> None:
    """Write ``queue.json``. A failure is logged: a full disk must not kill the worker.

    Args:
        path: the file.
        entries: the entries by job id.
    """
    data: JsonObject = {
        "format_version": FORMAT_VERSION,
        "jobs": [stored(entry.job.to_json(), entry.resume) for entry in entries.values()],
    }
    try:
        write_json(path, data, backup=True)
    except (AppError, OSError):
        LOGGER.exception("could not write %s", path)
