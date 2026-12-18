"""Tests of projects.task_edits."""

import pytest

from continuous_learning.core.errors_data import ImageNotFound
from continuous_learning.core.errors_jobs import JobSizeInvalid, TaskJobNotFound, TaskNameTaken, TaskNotFound
from continuous_learning.core.storage import write_json
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.images import Images
from continuous_learning.projects.image_records import ImageRecord
from continuous_learning.projects.projects import Projects
from continuous_learning.projects.task_edits import TaskEdits, without_images
from continuous_learning.projects.task_models import Task, jobs_of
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


def test_a_task_is_made_of_images_the_project_has_and_they_leave_their_task(setup):
    tasks, pid = setup
    edits = TaskEdits(tasks)
    edits.set_job_state(pid, 1, 3, "done")
    task = edits.create_from(pid, [image_id(5), image_id(2), image_id(5)], " Picked ", 1)
    assert (task.id, task.name, task.job_size, task.open) == (2, "Picked", 1, False)
    assert task.images == (image_id(5), image_id(2))
    first = tasks.get(pid, 1)
    assert first.images == (image_id(1), image_id(3), image_id(4)) and first.job_states == ()
    assert edits.create_from(pid, [image_id(1)]).name == "Task 2"
    assert [item.id for item in tasks.load(pid)] == [1, 2, 3]


def test_a_task_that_gives_all_its_images_is_removed_and_the_name_is_the_next_default(setup):
    tasks, pid = setup
    task = TaskEdits(tasks).create_from(pid, [image_id(n) for n in range(1, 6)])
    assert task.name == "Task 2" and [item.id for item in tasks.load(pid)] == [2]


def test_a_new_task_from_images_is_checked_before_anything_changes(setup):
    tasks, pid = setup
    edits = TaskEdits(tasks)
    with pytest.raises(ImageNotFound):
        edits.create_from(pid, [image_id(1), "f" * 16])
    with pytest.raises(TaskNameTaken):
        edits.create_from(pid, [image_id(1)], "task 1")
    with pytest.raises(JobSizeInvalid):
        edits.create_from(pid, [image_id(1)], None, 0)
    with pytest.raises(ValueError, match="at least one image"):
        edits.create_from(pid, [])
    assert [len(item.images) for item in tasks.load(pid)] == [5]


def test_without_images_keeps_the_order_and_drops_the_empty_tasks():
    one = Task(1, "a", "t", 1, ("x", "y"), job_states=((2, "done"),))
    two = Task(2, "b", "t", None, ("z",))
    assert without_images([one, two], {"y", "z"}) == [Task(1, "a", "t", 1, ("x",), job_lengths=(1,))]
    assert without_images([one, two], set()) == [one, two]


def test_images_move_to_the_end_of_a_task_and_leave_theirs(setup):
    tasks, pid = setup
    edits = TaskEdits(tasks)
    edits.create_from(pid, [image_id(4), image_id(5)], "Second")
    edits.set_job_state(pid, 1, 1, "done")
    moved = edits.move_images(pid, 2, [image_id(1), image_id(5), image_id(1)])
    assert moved.images == (image_id(4), image_id(5), image_id(1))
    assert tasks.get(pid, 1).images == (image_id(2), image_id(3)) and tasks.get(pid, 1).job_states == (
        (1, "done"),
    )
    assert edits.move_images(pid, 2, [image_id(4)]) == moved  # already there: nothing changes
    edits.move_images(pid, 2, [image_id(2), image_id(3)])
    assert [item.id for item in tasks.load(pid)] == [2]


def test_moving_an_image_out_of_a_job_leaves_the_later_jobs_with_their_images(setup):
    tasks, pid = setup
    edits = TaskEdits(tasks)
    edits.set_job_state(pid, 1, 2, "done")
    edits.create_from(pid, [image_id(1)], "Other")
    jobs = jobs_of(tasks.get(pid, 1))
    assert [job.images for job in jobs] == [(image_id(2),), (image_id(3), image_id(4)), (image_id(5),)]
    assert tasks.get(pid, 1).job_states == ((2, "done"),)


def test_a_move_to_a_missing_task_or_of_an_unknown_image_changes_nothing(setup):
    tasks, pid = setup
    edits = TaskEdits(tasks)
    with pytest.raises(TaskNotFound):
        edits.move_images(pid, 9, [image_id(1)])
    with pytest.raises(ImageNotFound):
        edits.move_images(pid, 1, ["f" * 16])
    assert len(tasks.get(pid, 1).images) == 5
