"""Tests of projects.tasks."""

import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from continuous_learning.core.errors_jobs import (
    JobSizeInvalid,
    TaskClosed,
    TaskJobNotFound,
    TaskNameEmpty,
    TaskNameTaken,
    TaskNameTooLong,
    TaskNotEmptyConfirm,
    TaskNotFound,
)
from continuous_learning.core.errors_projects import DamagedFile, ProjectBusy, ProjectNotFound
from continuous_learning.core.storage import write_json
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.image_records import ImageRecord
from continuous_learning.projects.projects import Projects
from continuous_learning.projects.task_models import jobs_of
from continuous_learning.projects.tasks import Tasks


def image_id(number):
    return f"{number:016x}"


def fake_images(projects, project_id, first, last):
    """Write an ``images.json`` with the images ``first`` to ``last`` (no file: the index is enough)."""
    records = {
        image_id(n): ImageRecord(image_id(n), f"{n}.jpg", (), ".jpg", "x", 10, 4, 3, "2026-01-01", "g")
        for n in range(first, last + 1)
    }
    data = {"format_version": 1, "images": {key: item.to_json() for key, item in records.items()}}
    write_json(projects.path_of(project_id) / "images.json", data)
    return list(records)


def ids_of(first, last):
    return [image_id(n) for n in range(first, last + 1)]


@pytest.fixture
def workspace(tmp_path):
    with Workspace.open(tmp_path / "ws") as opened:
        yield opened


@pytest.fixture
def projects(workspace):
    return Projects(workspace)


@pytest.fixture
def images(projects):
    return Images(projects)


@pytest.fixture
def labels(projects, images):
    store = Labels(projects, images)
    images.add_removal_listener(store.discard)
    return store


@pytest.fixture
def tasks(projects, images):
    store = Tasks(projects, images)
    images.add_removal_listener(store.discard)
    return store


@pytest.fixture
def pid(projects):
    return projects.create("Flowers").id


def import_into(projects, tasks, pid, first, last, **target):
    """What an import does: the images reach ``images.json``, then they are registered in a task."""
    checked = tasks.target(pid, **target)  # when the import is queued, before its images exist
    known = fake_images(projects, pid, 1, last)
    return tasks.register(pid, checked, known[first - 1 : last])


# -- the projects made before tasks ---------------------------------------------------------------------
def test_a_project_without_tasks_json_reads_as_task_1_with_every_image_in_order(projects, tasks, pid):
    ids = fake_images(projects, pid, 1, 5)
    assert not (projects.path_of(pid) / "tasks.json").exists()
    (only,) = tasks.load(pid)
    assert (only.id, only.name, only.job_size, only.open, only.incomplete) == (
        1,
        "Task 1",
        None,
        False,
        False,
    )
    assert list(only.images) == ids
    saved = json.loads((projects.path_of(pid) / "tasks.json").read_text(encoding="utf-8"))
    assert saved["format_version"] == 1 and saved["next_id"] == 2
    assert tasks.load(pid) == [only]  # reading again changes nothing


def test_a_project_without_images_has_no_task_and_no_file(projects, tasks, pid):
    assert tasks.load(pid) == []
    assert not (projects.path_of(pid) / "tasks.json").exists()


def test_the_released_workspace_reads_as_task_1_and_loses_nothing(released_workspace):
    folder = released_workspace / "projects" / "p0001"
    before = {path.name: path.read_bytes() for path in folder.rglob("*") if path.is_file()}
    with Workspace.open(released_workspace) as opened:
        projects = Projects(opened)
        images = Images(projects)
        store = Tasks(projects, images)
        (only,) = store.load("p0001")
        assert (only.name, only.job_size, only.open) == ("Task 1", None, False)
        assert list(only.images) == list(images.load("p0001"))  # the order of the index of the images
        assert len(only.images) == 4
        assert [job.n for job in jobs_of(only)] == [1]
        assert store.membership("p0001") == {item: 1 for item in only.images}
    after = {path.name: path.read_bytes() for path in folder.rglob("*") if path.is_file()}
    added = after.keys() - before.keys()
    assert added == {"tasks.json"}
    assert all(after[name] == data for name, data in before.items())  # every released file is untouched


def test_images_found_in_no_task_go_to_a_new_task_when_the_project_is_free(projects, tasks, pid):
    import_into(projects, tasks, pid, 1, 3)
    fake_images(projects, pid, 1, 5)  # two more images written by code that does not know about tasks
    first, second = tasks.load(pid)
    assert (first.name, len(first.images)) == ("Task 1", 3)
    assert (second.id, second.name, second.images) == (2, "Task 2", (image_id(4), image_id(5)))


def test_the_task_of_each_image_is_kept_until_the_images_change(projects, tasks, pid):
    import_into(projects, tasks, pid, 1, 3)
    kept = tasks.membership(pid)
    assert tasks.membership(pid) is kept  # nothing changed: no image is walked again
    fake_images(projects, pid, 1, 4)
    assert tasks.membership(pid) == {**kept, image_id(4): 2}  # the new image was adopted


def test_nothing_is_adopted_while_a_job_uses_the_project(projects, tasks, pid):
    import_into(projects, tasks, pid, 1, 3)
    fake_images(projects, pid, 1, 5)
    projects.mark_busy(pid, "import")
    assert len(tasks.load(pid)) == 1  # the images of a running import are not in a task yet
    projects.clear_busy(pid, "import")
    assert len(tasks.load(pid)) == 2


def test_an_import_into_an_old_project_leaves_the_old_images_in_task_1(projects, tasks, pid):
    fake_images(projects, pid, 1, 3)  # the old project, tasks never read
    known = fake_images(projects, pid, 1, 5)
    projects.mark_busy(pid, "import")
    tasks.register(pid, tasks.target(pid), known[3:])
    projects.clear_busy(pid, "import")
    first, second = tasks.load(pid)
    assert (first.name, first.images) == ("Task 1", tuple(known[:3]))
    assert (second.name, second.images) == ("Task 2", tuple(known[3:]))


def test_a_damaged_tasks_file_is_reported(projects, tasks, pid):
    fake_images(projects, pid, 1, 2)
    (projects.path_of(pid) / "tasks.json").write_text("{", encoding="utf-8")
    with pytest.raises(DamagedFile):
        tasks.load(pid)
    write_json(
        projects.path_of(pid) / "tasks.json", {"format_version": 1, "next_id": 2, "tasks": [{"id": 1}]}
    )
    with pytest.raises(DamagedFile):
        tasks.load(pid)


def test_an_unknown_project_is_reported(tasks):
    with pytest.raises(ProjectNotFound):
        tasks.load("p9999")


def test_a_name_can_be_given_and_a_name_taken_at_registration_gets_a_number(projects, tasks, pid):
    first = import_into(projects, tasks, pid, 1, 2, name="Field trip")
    assert first.name == "Field trip"
    target = tasks.target(pid, name="Other")
    tasks.rename(pid, first.id, "Other")  # the name was free when the import was queued, not when it ended
    known = fake_images(projects, pid, 1, 3)
    second = tasks.register(pid, target, known[2:])
    assert second.name == "Other (2)"


def test_a_target_checks_the_name_the_size_and_the_task(projects, tasks, pid):
    import_into(projects, tasks, pid, 1, 2, name="Field trip")
    with pytest.raises(TaskNameTaken) as taken:
        tasks.target(pid, name="  FIELD trip ")
    assert taken.value.params == {"name": "Field trip"}
    with pytest.raises(TaskNameTooLong):
        tasks.target(pid, name="x" * 101)
    with pytest.raises(JobSizeInvalid):
        tasks.target(pid, job_size=0)
    with pytest.raises(TaskNotFound):
        tasks.target(pid, task_id=9)
    with pytest.raises(TaskClosed):
        tasks.target(pid, task_id=1)  # closed by the import
    assert tasks.target(pid, name="   ").name is None  # blank is the same as no name


def test_an_import_that_adds_nothing_leaves_no_task(projects, tasks, pid):
    known = fake_images(projects, pid, 1, 2)
    assert tasks.register(pid, tasks.target(pid, name="Empty"), []) is None
    assert tasks.load(pid)[0].images == tuple(known)  # only the adoption of the two images
    assert len(tasks.load(pid)) == 1


def test_a_duplicate_never_enters_another_task(projects, tasks, pid):
    import_into(projects, tasks, pid, 1, 3)
    # the second import found the same files: its report has no added image
    assert tasks.register(pid, tasks.target(pid), []) is None
    assert [len(t.images) for t in tasks.load(pid)] == [3]
    assert tasks.membership(pid) == {image_id(n): 1 for n in (1, 2, 3)}


def test_ids_are_never_reused_even_after_a_delete(projects, images, tasks, pid):
    import_into(projects, tasks, pid, 1, 2)
    second = import_into(projects, tasks, pid, 3, 4)
    assert tasks.delete(pid, second.id, 2) == 2
    third = import_into(projects, tasks, pid, 3, 4)
    assert (third.id, third.name) == (3, "Task 2")  # the id moved on; the name is the first free number


def test_a_batched_upload_appends_to_one_open_task_and_the_last_batch_closes_it(projects, tasks, pid):
    first = import_into(projects, tasks, pid, 1, 3, name="Big", job_size=4, keep_open=True)
    assert first.open and first.touched
    target = tasks.target(pid, task_id=first.id, keep_open=True)  # checked when the batch is queued
    last_target = tasks.target(pid, task_id=first.id)
    known = fake_images(projects, pid, 1, 5)  # each batch reaches the index, then is registered
    middle = tasks.register(pid, target, known[3:5])
    assert middle.open and middle.images == tuple(known[:5]) and middle.job_size == 4
    known = fake_images(projects, pid, 1, 6)
    last = tasks.register(pid, last_target, known[5:])
    assert not last.open and last.touched == "" and last.images == tuple(known)
    assert not last.incomplete and len(tasks.load(pid)) == 1
    with pytest.raises(TaskClosed):
        tasks.target(pid, task_id=first.id)


def test_a_batch_with_only_duplicates_still_closes_the_task_without_adding(projects, tasks, pid):
    first = import_into(projects, tasks, pid, 1, 2, keep_open=True)
    closed = tasks.register(pid, tasks.target(pid, task_id=first.id), [])
    assert closed.images == first.images and not closed.open


def test_a_batch_for_a_task_that_closed_meanwhile_gets_a_new_task(projects, tasks, pid):
    first = import_into(projects, tasks, pid, 1, 2, keep_open=True)
    target = tasks.target(pid, task_id=first.id, keep_open=True)
    tasks.close(pid, first.id)
    known = fake_images(projects, pid, 1, 4)
    task = tasks.register(pid, target, known[2:])
    assert (task.id, task.name, task.images) == (2, "Task 2", tuple(known[2:]))


def test_creating_a_task_closes_the_open_one_as_cut_off(projects, tasks, pid):
    open_one = import_into(projects, tasks, pid, 1, 2, keep_open=True)
    import_into(projects, tasks, pid, 3, 4)
    again = tasks.get(pid, open_one.id)
    assert not again.open and again.incomplete and again.touched == ""


def test_an_open_task_that_got_nothing_for_30_minutes_is_closed_as_incomplete(projects, tasks, pid):
    task = import_into(projects, tasks, pid, 1, 2, keep_open=True)
    assert tasks.close_stale(pid, 1800) == []
    old = (datetime.now(UTC) - timedelta(minutes=31)).isoformat(timespec="seconds")
    state = json.loads((projects.path_of(pid) / "tasks.json").read_text(encoding="utf-8"))
    state["tasks"][0]["touched"] = old
    write_json(projects.path_of(pid) / "tasks.json", state)
    (closed,) = tasks.close_stale(pid, 1800)
    assert (closed.id, closed.open, closed.incomplete) == (task.id, False, True)
    assert tasks.close_stale(pid, 0) == []
    third = import_into(projects, tasks, pid, 3, 3, keep_open=True)
    assert tasks.close_stale(pid, 0)[0].id == third.id  # 0 closes every open task


def test_closing_a_task_is_idempotent_and_ensure_open_refuses_a_closed_one(projects, tasks, pid):
    task = import_into(projects, tasks, pid, 1, 2, keep_open=True)
    assert tasks.ensure_open(pid, task.id).open
    assert not tasks.close(pid, task.id).open and not tasks.close(pid, task.id).open
    with pytest.raises(TaskClosed):
        tasks.ensure_open(pid, task.id)
    with pytest.raises(TaskNotFound):
        tasks.close(pid, 9)


# -- renaming --------------------------------------------------------------------------------------------
def test_rename_keeps_ids_and_refuses_a_name_in_use_ignoring_case(projects, tasks, pid):
    import_into(projects, tasks, pid, 1, 2, name="Alpha")
    second = import_into(projects, tasks, pid, 3, 4, name="Beta")
    assert tasks.rename(pid, second.id, " Gamma ").name == "Gamma"
    assert tasks.get(pid, second.id).id == second.id
    with pytest.raises(TaskNameTaken):
        tasks.rename(pid, second.id, "alpha")
    assert tasks.rename(pid, 1, "ALPHA").name == "ALPHA"  # a task may change the case of its own name
    with pytest.raises(TaskNameEmpty):
        tasks.rename(pid, 1, " ")
    with pytest.raises(TaskNotFound):
        tasks.rename(pid, 9, "Zeta")


def test_names_are_compared_in_unicode_normal_form(projects, tasks, pid):
    import_into(projects, tasks, pid, 1, 2, name="Café")
    with pytest.raises(TaskNameTaken):
        tasks.target(pid, name="Café")


# -- reading ---------------------------------------------------------------------------------------------
def test_the_images_of_a_job_are_found(projects, tasks, pid):
    import_into(projects, tasks, pid, 1, 5, job_size=2)
    import_into(projects, tasks, pid, 6, 6)
    assert tasks.image_ids(pid, 1, 2) == (image_id(3), image_id(4))
    assert tasks.image_ids(pid, 1) == tuple(ids_of(1, 5))
    with pytest.raises(TaskJobNotFound):
        tasks.image_ids(pid, 1, 4)
    with pytest.raises(TaskNotFound):
        tasks.image_ids(pid, 7)


def test_a_change_made_by_another_process_is_seen(projects, tasks, pid):
    import_into(projects, tasks, pid, 1, 2)
    other = Tasks(projects, Images(projects))
    other.rename(pid, 1, "Renamed")
    assert tasks.get(pid, 1).name == "Renamed"


# -- deleting --------------------------------------------------------------------------------------------
def test_deleting_a_task_asks_for_the_count_and_removes_its_images_and_labels(
    projects, images, labels, tasks, pid
):
    Classes(projects, labels.count_class).add(pid, "Rose")
    import_into(projects, tasks, pid, 1, 3, name="Keep")
    doomed = import_into(projects, tasks, pid, 4, 6, name="Doomed")
    labels.set_class(pid, image_id(5), "c001", 0)
    labels.set_class(pid, image_id(1), "c001", 0)
    for wrong in (None, 0, 2, 4):
        with pytest.raises(TaskNotEmptyConfirm) as error:
            tasks.delete(pid, doomed.id, wrong)
        assert error.value.params == {"task": doomed.id, "images": 3}
    assert len(images.load(pid)) == 6  # nothing was touched
    assert tasks.delete(pid, doomed.id, 3) == 3
    assert list(images.load(pid)) == ids_of(1, 3)
    assert [t.name for t in tasks.load(pid)] == ["Keep"]
    assert not labels.path_of(pid, image_id(5)).exists()
    assert labels.path_of(pid, image_id(1)).exists()
    with pytest.raises(TaskNotFound):
        tasks.delete(pid, doomed.id, 3)


def test_a_delete_is_refused_while_a_job_uses_the_project(projects, images, tasks, pid):
    task = import_into(projects, tasks, pid, 1, 2)
    projects.mark_busy(pid, "export")
    with pytest.raises(ProjectBusy):
        tasks.delete(pid, task.id, 2)
    projects.clear_busy(pid, "export")
    assert len(images.load(pid)) == 2 and len(tasks.load(pid)) == 1


def test_a_task_whose_images_were_all_removed_is_removed_too(projects, images, tasks, pid):
    import_into(projects, tasks, pid, 1, 2, name="One")
    import_into(projects, tasks, pid, 3, 4, name="Two")
    images.remove(pid, [image_id(3)])
    assert [(t.name, len(t.images)) for t in tasks.load(pid)] == [("One", 2), ("Two", 1)]
    images.remove(pid, [image_id(4)])
    assert [t.name for t in tasks.load(pid)] == ["One"]
    images.remove(pid, ids_of(1, 2))
    assert tasks.load(pid) == []


def test_removing_images_of_a_project_without_tasks_json_writes_nothing(projects, images, tasks, pid):
    fake_images(projects, pid, 1, 3)
    images.remove(pid, [image_id(1)])
    assert not (projects.path_of(pid) / "tasks.json").exists()
    assert [len(t.images) for t in tasks.load(pid)] == [2]


def test_deleting_the_only_job_removes_the_task(projects, images, tasks, pid):
    task = import_into(projects, tasks, pid, 1, 2)
    assert tasks.delete_job(pid, task.id, 1, 2) == 2
    assert tasks.load(pid) == [] and images.load(pid) == {}


def test_a_job_delete_is_refused_while_a_job_uses_the_project(projects, images, tasks, pid):
    task = import_into(projects, tasks, pid, 1, 2)
    projects.add_busy_source(lambda project_id: ["ml_train j3"])
    with pytest.raises(ProjectBusy) as error:
        tasks.delete_job(pid, task.id, 1, 2)
    assert error.value.params["reason"] == "ml_train j3" and len(images.load(pid)) == 2


def test_deleting_a_job_moves_the_later_states_up(projects, images, tasks, pid):
    import_into(projects, tasks, pid, 1, 6, job_size=2)
    tasks.change(pid, 1, lambda task: replace(task, job_states=((1, "done"), (3, "in_progress"))))
    tasks.delete_job(pid, 1, 2, confirm=2)
    assert tasks.get(pid, 1).job_states == ((1, "done"), (2, "in_progress"))
    tasks.delete_job(pid, 1, 2, confirm=2)
    assert tasks.get(pid, 1).job_states == ((1, "done"),)
