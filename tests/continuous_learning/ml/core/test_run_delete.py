"""Tests of deleting a cancelled or failed run with what it owns, and only that."""

from pathlib import Path

import pytest

from continuous_learning.core.errors_jobs import JobActive, JobNotFound
from continuous_learning.core.errors_ml import RunNotDeletable
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace
from continuous_learning.ml.core.run_delete import delete_run, delete_stopped_runs, run_bytes
from continuous_learning.ml.core.run_folder import run_dir
from continuous_learning.ml.versions.models import card_path, numbers, reserve_number, version_dir
from continuous_learning.ml.versions.versions import list_runs, write_run
from continuous_learning.projects.projects import Projects

TYPE = "classification"


def no_work(context: object) -> dict[str, object]:
    """Do nothing (the scheduler of the tests is never started).

    Args:
        context: the job context.

    Returns:
        No result.
    """
    return {}


def stopped_run(root: Path) -> tuple[Scheduler, Path, str]:
    """Make a project with a training job that waits, its run log, run folder and reserved version.

    Args:
        root: an empty workspace folder.

    Returns:
        The scheduler (not started), the project folder and the job id.
    """
    workspace = Workspace.open(root)
    projects = Projects(workspace)
    project_dir = projects.path_of(projects.create("Parts", types=[TYPE]).id)
    scheduler = Scheduler(workspace)
    job = scheduler.submit("ml_train", no_work, project=project_dir.name)
    write_run(project_dir, job.id, {"type": TYPE, "state": "cancelled", "seq": 1})
    (version_dir(project_dir, reserve_number(project_dir, job.id)) / "part.bin").write_bytes(b"w" * 100)
    run_dir(root, job.id).mkdir(parents=True)
    (run_dir(root, job.id) / "checkpoint.pt").write_bytes(b"c" * 1000)
    return scheduler, project_dir, job.id


def test_a_cancelled_run_goes_with_what_it_owns_and_never_while_its_job_waits(tmp_path):
    root = tmp_path / "home"
    scheduler, project_dir, job_id = stopped_run(root)
    (root / "cache" / "embeddings").mkdir(parents=True)
    run = list_runs(project_dir, TYPE)[0]
    with pytest.raises(JobActive):
        delete_run(scheduler, root, project_dir, run)
    assert run_dir(root, job_id).is_dir() and numbers(project_dir) == [1]
    scheduler.cancel(job_id)
    freed = run_bytes(root, project_dir, job_id)
    assert freed > 1100 and delete_run(scheduler, root, project_dir, run) == freed
    assert not run_dir(root, job_id).exists() and numbers(project_dir) == [] and list_runs(project_dir) == []
    with pytest.raises(JobNotFound):
        scheduler.get(job_id)  # its row of Activity went too
    assert (root / "cache" / "embeddings").is_dir()  # a shared cache stays


def test_a_finished_version_stays_and_a_run_that_made_one_is_refused(tmp_path):
    root = tmp_path / "home"
    scheduler, project_dir, job_id = stopped_run(root)
    card_path(project_dir, 1).write_text("{}", encoding="utf-8")  # the version it reserved was finished
    write_run(project_dir, "j9999", {"type": TYPE, "state": "done", "seq": 2, "model": 1})
    with pytest.raises(RunNotDeletable):
        delete_run(scheduler, root, project_dir, list_runs(project_dir, TYPE)[0])
    assert delete_stopped_runs(scheduler, root, project_dir, TYPE) == []  # its job still waits
    scheduler.cancel(job_id)
    assert len(delete_stopped_runs(scheduler, root, project_dir, TYPE)) == 1
    assert [run["job"] for run in list_runs(project_dir)] == ["j9999"] and numbers(project_dir) == [1]
