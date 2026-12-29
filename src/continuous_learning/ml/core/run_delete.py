"""Deleting a cancelled or failed run with everything that is its own, when a person asks.

A run (a row of Models > Runs) owns its job in the history (its row in Activity), its run folder
``runs/<job id>`` (working files and the checkpoint Resume goes on from), the version it reserved and never
finished, and its run log ``<project>/models/runs/<job id>.json``. ``delete_run`` removes all of them, and is
refused while the job waits or runs; ``run_bytes`` says how much that frees. Shared caches (embeddings,
thumbnails), downloaded weights and finished versions are never touched.
"""

import shutil
from pathlib import Path

from continuous_learning.core.errors_jobs import JobActive, JobNotFound
from continuous_learning.core.errors_ml import RunNotDeletable
from continuous_learning.core.job import ACTIVE_STATES, CANCELLED, FAILED, Job
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.ml.core.cleanup import folder_bytes
from continuous_learning.ml.core.run_folder import run_dir
from continuous_learning.ml.versions.models import card_path, reserved_by, version_dir
from continuous_learning.ml.versions.versions import list_runs, run_path

STOPPED_RUNS = (CANCELLED, FAILED)  # the runs a person may delete: they made no version


def own_folders(root: Path, project_dir: Path, job_id: str) -> list[Path]:
    """Give the folders only a run owns: its run folder and the version it reserved and never finished.

    Args:
        root: the workspace.
        project_dir: the project folder.
        job_id: the job of the run.

    Returns:
        The folders that exist (a version with a card is never one of them).
    """
    number = reserved_by(project_dir, job_id)
    unfinished = number is not None and not card_path(project_dir, number).exists()
    reserved = version_dir(project_dir, number) if unfinished and number is not None else None
    return [folder for folder in (run_dir(root, job_id), reserved) if folder is not None and folder.is_dir()]


def run_bytes(root: Path, project_dir: Path, job_id: str) -> int:
    """Tell how much deleting a run frees.

    Args:
        root: the workspace.
        project_dir: the project folder.
        job_id: the job of the run.

    Returns:
        The bytes of its folders and of its run log.
    """
    log = run_path(project_dir, job_id)
    own = sum(folder_bytes(folder) for folder in own_folders(root, project_dir, job_id))
    return own + (log.stat().st_size if log.is_file() else 0)


def delete_run(scheduler: Scheduler, root: Path, project_dir: Path, run: JsonObject) -> int:
    """Delete a cancelled or failed run with what it owns: its job in the history, its folders and its log.

    Args:
        scheduler: the job queue (the job leaves its history, Activity).
        root: the workspace.
        project_dir: the project folder.
        run: the run log.

    Returns:
        The bytes freed.

    Raises:
        JobActive: if its job waits or runs.
        RunNotDeletable: if the run is not cancelled or failed (it made a version).
    """
    job_id = str(run.get("job"))
    try:
        job: Job | None = scheduler.get(job_id)
    except JobNotFound:
        job = None
    if job is not None and job.state in ACTIVE_STATES:
        raise JobActive(job_id, job.state)
    if run.get("state") not in STOPPED_RUNS:
        raise RunNotDeletable(job_id, str(run.get("state")))
    freed = run_bytes(root, project_dir, job_id)  # before the history lets the run folder go
    if job is not None:
        scheduler.forget(job_id)
    for folder in own_folders(root, project_dir, job_id):
        shutil.rmtree(folder, ignore_errors=True)
    run_path(project_dir, job_id).unlink(missing_ok=True)
    return freed


def delete_stopped_runs(
    scheduler: Scheduler, root: Path, project_dir: Path, annotation_type: str
) -> list[int]:
    """Delete every cancelled or failed run of a type whose job does not wait or run (``delete_run``).

    Args:
        scheduler: the job queue.
        root: the workspace.
        project_dir: the project folder.
        annotation_type: the annotation type.

    Returns:
        The bytes freed by each run deleted.
    """
    active = {job.id for job in scheduler.list() if job.state in ACTIVE_STATES}
    return [
        delete_run(scheduler, root, project_dir, run)
        for run in list_runs(project_dir, annotation_type)
        if run.get("state") in STOPPED_RUNS and run.get("job") not in active
    ]
