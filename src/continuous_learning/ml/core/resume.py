"""What an ML job keeps for when it resumes after a restart, and what goes when it will not resume.

The scheduler (``core/scheduler.py``) puts back in the queue, on start, the ML jobs that only compute and
write their result at the end, and makes their run again from the function that queued them (``Resume``). A
job that resumes keeps its id, so it finds its run folder ``runs/<job id>``: the worker skips the images whose
output file is already there (each file is written whole or not at all), a training takes the number of the
version it had reserved (``reserve_number`` with its job), and its run log keeps its ``seq``.

- ``drop_run`` is what a job calls instead of removing its run folder when it stops early: the folder stays
  when the app is closing and the job goes back to the queue.
- ``drop_finished_run`` is told by the scheduler after every job that ended (done, failed or cancelled): its
  run folder goes, whatever stopped it (a failed worker leaves the end of its log in the error of the job).
- ``clean_interrupted`` runs at start, before any job: every folder of ``runs/`` that no job going back to the
  queue owns, and the unfinished versions of the jobs that do not go back to the queue, are removed. A version
  with a card is never removed.
- ``settle_all_runs`` runs at start too, so that the Runs screen only reads: every version gets its run and a
  run left ``running`` by a job that will not resume is marked interrupted. ``close_ended_run`` is told after
  every job that ended and ends its run if the job stopped before it could write the end.
"""

import shutil
from collections.abc import Sequence
from pathlib import Path

from continuous_learning.core.errors import AppError
from continuous_learning.core.job import ACTIVE_STATES, Job
from continuous_learning.core.job_entry import JobContext
from continuous_learning.core.storage import utc_now
from continuous_learning.ml.core.run_folder import RUNS_DIR, run_dir
from continuous_learning.ml.versions.models import drop_unfinished
from continuous_learning.ml.versions.versions import close_run, settle_runs
from continuous_learning.projects.projects import Projects


def drop_run(folder: Path, context: JobContext) -> None:
    """Remove the run folder of a job that stopped early, unless it goes on at the next start.

    Args:
        folder: the run folder.
        context: the job context.
    """
    if not context.resumes_later():
        shutil.rmtree(folder, ignore_errors=True)


def drop_finished_run(root: Path, job: Job) -> None:
    """Remove the run folder of a job that ended (a finish listener of the scheduler).

    A job that goes back to the queue when the app closes is not over and is never told, so its folder stays.

    Args:
        root: the workspace.
        job: the job that ended.
    """
    shutil.rmtree(run_dir(root, job.id), ignore_errors=True)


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
        What was removed: ``runs/<name>`` and ``<project>/models/m<N>``, for the log.
    """
    waiting = {job.id for job in jobs if job.state in ACTIVE_STATES}
    removed: list[str] = []
    runs = root / RUNS_DIR
    for folder in sorted(runs.iterdir()) if runs.is_dir() else []:
        if folder.name not in waiting:
            if folder.is_dir() and not folder.is_symlink():
                shutil.rmtree(folder, ignore_errors=True)
            else:
                folder.unlink(missing_ok=True)
            removed.append(f"{RUNS_DIR}/{folder.name}")
    for project in projects.scan().projects:
        for number in drop_unfinished(projects.path_of(project.id), waiting):
            removed.append(f"{project.id}/models/m{number}")
    return removed


def settle_all_runs(projects: Projects, jobs: Sequence[Job]) -> int:
    """Bring the runs of every project up to date at start, before any job runs (``settle_runs``).

    A project whose ``project.json`` cannot be read is skipped, as in ``clean_interrupted``.

    Args:
        projects: the projects.
        jobs: every job of the queue, as the scheduler read it.

    Returns:
        How many run logs were written.
    """
    waiting = {job.id for job in jobs if job.state in ACTIVE_STATES}
    ends = {job.id: job.finished for job in jobs if job.finished}
    now = utc_now()
    return sum(
        settle_runs(projects.path_of(project.id), waiting, now, ends) for project in projects.scan().projects
    )


def close_ended_run(projects: Projects, job: Job) -> None:
    """End the run of a job that ended without writing its end (a finish listener of the scheduler).

    Args:
        projects: the projects.
        job: the job that ended.
    """
    if job.project is None:
        return
    try:
        project_dir = projects.path_of(job.project)
    except AppError:
        return
    close_run(project_dir, job.id, job.state, job.error_code, job.finished or utc_now())
