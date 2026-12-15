"""What an ML job keeps for when it resumes after a restart, and what goes when it will not resume.

The scheduler (``core/scheduler.py``) puts back in the queue, on start, the ML jobs that only compute and
write their result at the end, and makes their run again from the function that queued them (``Resume``). A
job that resumes keeps its id, so it finds its run folder ``runs/<job id>``: the worker skips the images whose
output file is already there (each file is written whole or not at all), a training takes the number of the
version it had reserved (``reserve_number`` with its job), and its run log keeps its ``seq``.

- ``drop_run`` is what a job calls instead of removing its run folder when it stops early: the folder stays
  when the app is closing and the job goes back to the queue.
- ``clean_interrupted`` runs at start, before any job: the run folders of the jobs that ended ``interrupted``
  or ``cancelled`` and the unfinished versions of the jobs that do not go back to the queue are removed.
  A version with a card is never removed.
"""

import shutil
from collections.abc import Sequence
from pathlib import Path

from continuous_learning.core.scheduler import ACTIVE_STATES, CANCELLED, FAILED, INTERRUPTED, Job, JobContext
from continuous_learning.ml.core.run_folder import run_dir
from continuous_learning.ml.versions.models import drop_unfinished
from continuous_learning.projects.projects import Projects


def drop_run(folder: Path, context: JobContext) -> None:
    """Remove the run folder of a job that stopped early, unless it goes on at the next start.

    Args:
        folder: the run folder.
        context: the job context.
    """
    if not context.resumes_later():
        shutil.rmtree(folder, ignore_errors=True)


def left_behind(job: Job) -> bool:
    """Tell whether a finished job may have left a run folder nobody will use.

    Args:
        job: the job.

    Returns:
        True for a job that ended ``interrupted`` (the app stopped and it does not resume) or ``cancelled``.
    """
    return job.state == CANCELLED or (job.state == FAILED and job.error_code == INTERRUPTED)


def clean_interrupted(root: Path, projects: Projects, jobs: Sequence[Job]) -> list[str]:
    """Remove at start what the jobs that will not resume left: run folders and unfinished versions.

    Call it after the scheduler read ``queue.json`` and before it starts: no job runs yet, so a version folder
    without a card belongs to a job that stopped (``drop_unfinished``). A project whose ``project.json``
    cannot be read is skipped, so the app still starts and lists it as damaged.

    Args:
        root: the workspace.
        projects: the projects.
        jobs: every job of the queue, as the scheduler read it.

    Returns:
        What was removed: ``runs/<job id>`` and ``<project>/models/m<N>``, for the log.
    """
    removed: list[str] = []
    for job in jobs:
        folder = run_dir(root, job.id)
        if left_behind(job) and folder.is_dir():
            shutil.rmtree(folder, ignore_errors=True)
            removed.append(f"runs/{job.id}")
    waiting = {job.id for job in jobs if job.state in ACTIVE_STATES}
    for project in projects.scan().projects:
        for number in drop_unfinished(projects.path_of(project.id), waiting):
            removed.append(f"{project.id}/models/m{number}")
    return removed
