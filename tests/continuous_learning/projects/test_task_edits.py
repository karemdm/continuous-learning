"""Tests of projects.task_edits."""

import pytest

from continuous_learning.core.errors_jobs import TaskJobNotFound, TaskNotFound
from continuous_learning.core.storage import write_json
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.image_records import ImageRecord
from continuous_learning.data.media.images import Images
from continuous_learning.projects.projects import Projects
from continuous_learning.projects.task_edits import TaskEdits
from continuous_learning.projects.tasks import Tasks


def image_id(number):
    return f"{number:016x}"


@pytest.fixture
def setup(tmp_path):
    with Workspace.open(tmp_path / "ws") as workspace:
        projects = Projects(workspace)
        tasks = Tasks(projects, Images(projects))
        pid = projects.create("Flowers").id
        records = {
            image_id(n): ImageRecord(image_id(n), f"{n}.jpg", (), ".jpg", "x", 10, 4, 3, "2026-01-01", "g")
            for n in range(1, 6)
        }
        data = {"format_version": 1, "images": {key: item.to_json() for key, item in records.items()}}
        write_json(projects.path_of(pid) / "images.json", data)
        tasks.register(pid, tasks.target(pid, job_size=2), list(records))
        yield tasks, pid


def test_a_job_state_is_saved_and_read_back(setup):
    tasks, pid = setup
    edits = TaskEdits(tasks)
    assert edits.set_job_state(pid, 1, 3, "done").job_states == ((3, "done"),)
    edits.set_job_state(pid, 1, 1, "in_progress")
    other = Tasks(tasks.projects, Images(tasks.projects))
    assert other.get(pid, 1).job_states == ((1, "in_progress"), (3, "done"))


def test_a_missing_job_or_task_and_an_unknown_state_are_refused(setup):
    tasks, pid = setup
    edits = TaskEdits(tasks)
    with pytest.raises(TaskJobNotFound):
        edits.set_job_state(pid, 1, 4, "done")
    with pytest.raises(TaskNotFound):
        edits.set_job_state(pid, 2, 1, "done")
    with pytest.raises(ValueError, match="unknown job state"):
        edits.set_job_state(pid, 1, 1, "closed")  # type: ignore[arg-type]
    assert tasks.get(pid, 1).job_states == ()
