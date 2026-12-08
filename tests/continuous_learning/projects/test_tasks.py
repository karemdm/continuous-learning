import json
import time
from datetime import UTC, datetime, timedelta

import pytest

from continuous_learning.core.errors import (
    DamagedFile,
    InvalidName,
    JobNotEmptyConfirm,
    JobSizeInvalid,
    ProjectBusy,
    ProjectNotFound,
    TaskClosed,
    TaskJobNotFound,
    TaskNameEmpty,
    TaskNameTaken,
    TaskNameTooLong,
    TaskNotEmptyConfirm,
    TaskNotFound,
)
from continuous_learning.core.storage import write_json
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.image_records import ImageRecord
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.projects import Projects
from continuous_learning.projects.tasks import (
    ImportTarget,
    Task,
    Tasks,
    check_job_size,
    clean_task_name,
    default_name,
    job_counts,
    job_of,
    jobs_of,
    parse_job_size,
)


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


def make(task_id=1, count=100, job_size=None, **fields):
    return Task(task_id, f"Task {task_id}", "t", job_size, tuple(ids_of(1, count)), **fields)


def import_into(projects, tasks, pid, first, last, **target):
    """What an import does: the images reach ``images.json``, then they are registered in a task."""
    checked = tasks.target(pid, **target)  # when the import is queued, before its images exist
    known = fake_images(projects, pid, 1, last)
    return tasks.register(pid, checked, known[first - 1 : last])


# -- names, sizes and jobs ----------------------------------------------------------------------------
def test_a_name_is_trimmed_composed_and_checked():
    assert clean_task_name("  Field trip ") == "Field trip"
    assert clean_task_name("é") == "é"
    assert clean_task_name("x" * 100) == "x" * 100
    with pytest.raises(TaskNameEmpty):
        clean_task_name("   ")
    with pytest.raises(TaskNameTooLong) as long:
        clean_task_name("x" * 101)
    assert long.value.params == {"length": 101, "max": 100}
    with pytest.raises(InvalidName):
        clean_task_name("a\nb")
    with pytest.raises(InvalidName):
        clean_task_name("a‮b")
    with pytest.raises(InvalidName):
        clean_task_name("..")


def test_the_job_size_is_a_whole_number_from_1_to_100000_or_empty():
    assert check_job_size(None) is None and check_job_size(1) == 1 and check_job_size(100_000) == 100_000
    for bad in (0, -3, 100_001, True, 2.5, "7"):
        with pytest.raises(JobSizeInvalid) as error:
            check_job_size(bad)
        assert error.value.params == {"max": 100_000}
    assert parse_job_size(None) is None and parse_job_size("  ") is None and parse_job_size(" 20 ") == 20
    for bad in ("0", "abc", "-1", "2.5", "٣", "100001"):
        with pytest.raises(JobSizeInvalid):
            parse_job_size(bad)


def test_the_default_name_is_one_more_than_the_highest_number_in_use():
    assert default_name([]) == "Task 1"
    named = [Task(1, "Task 1", "t", None, ("a",)), Task(2, "Field", "t", None, ("b",)), make(7)]
    assert default_name(named) == "Task 8"
    assert default_name([Task(3, "task 4", "t", None, ("a",))]) == "Task 5"
    assert default_name([Task(3, "Task 4 b", "t", None, ("a",))]) == "Task 1"


def test_job_k_is_the_chunk_k_of_the_images_and_the_last_one_may_be_short():
    task = make(count=25, job_size=10)
    jobs = jobs_of(task)
    assert [(j.n, j.first, j.last, len(j.images)) for j in jobs] == [
        (1, 1, 10, 10),
        (2, 11, 20, 10),
        (3, 21, 25, 5),
    ]
    assert jobs[1].images == task.images[10:20]
    assert job_of(task, 3).images == task.images[20:25]
    assert [len(j.images) for j in jobs_of(make(count=100, job_size=10))] == [10] * 10


def test_without_a_job_size_there_is_one_job_with_every_image_and_an_empty_task_has_none():
    assert [(j.n, j.first, j.last) for j in jobs_of(make(count=7))] == [(1, 1, 7)]
    empty = Task(1, "Task 1", "t", 10, ())
    assert jobs_of(empty) == []
    with pytest.raises(TaskJobNotFound) as error:
        job_of(empty, 1)
    assert error.value.params == {"task": 1, "job": 1, "jobs": 0}


def test_a_job_that_does_not_exist_is_refused_with_the_count_of_jobs():
    task = make(count=25, job_size=10)
    for number in (0, 4, -1):
        with pytest.raises(TaskJobNotFound) as error:
            job_of(task, number)
        assert error.value.params == {"task": 1, "job": number, "jobs": 3}


def test_job_counts_count_the_labelled_images_of_each_job():
    task = make(count=25, job_size=10)
    labeled = {image_id(n) for n in (1, 2, 11, 25, 99)}  # 99 is not in the task
    assert [(c.n, c.images, c.labeled) for c in job_counts(task, labeled)] == [
        (1, 10, 2),
        (2, 10, 1),
        (3, 5, 1),
    ]


def test_job_counts_count_the_reference_images_of_each_job_apart():
    task = make(count=25, job_size=10)
    references = {image_id(n) for n in (3, 4, 25, 99)}  # 99 is not in the task
    counts = job_counts(task, {image_id(11)}, references)
    assert [(c.n, c.images, c.labeled, c.references) for c in counts] == [
        (1, 10, 0, 2),
        (2, 10, 1, 0),
        (3, 5, 0, 1),
    ]


def test_the_jobs_of_50000_images_are_counted_from_a_set_in_a_blink():
    task = make(count=50_000, job_size=100)
    labeled = {image_id(n) for n in range(1, 50_001, 3)}
    start = time.perf_counter()
    counts = job_counts(task, labeled)
    assert time.perf_counter() - start < 2
    assert len(counts) == 500 and sum(c.labeled for c in counts) == len(labeled)


def test_the_task_round_trips_through_json_and_ignores_unknown_fields():
    task = Task(4, "Four", "t", 20, ("a", "b"), True, True, "x")
    assert Task.from_json({**task.to_json(), "future": 1}) == task
    assert Task.from_json({"id": 1, "name": "n", "images": ["a"]}) == Task(1, "n", "", None, ("a",))
    with pytest.raises(KeyError):
        Task.from_json({"id": 1, "name": "n"})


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
        assert store.task_of("p0001", only.images[2]) == only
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


# -- registering the images of an import ------------------------------------------------------------------
def test_each_import_makes_a_task_with_the_next_default_name_and_the_chosen_job_size(projects, tasks, pid):
    first = import_into(projects, tasks, pid, 1, 3, job_size=2)
    second = import_into(projects, tasks, pid, 4, 5)
    assert (first.id, first.name, first.job_size, first.open, first.created) == (
        1,
        "Task 1",
        2,
        False,
        first.created,
    )
    assert (second.id, second.name, second.job_size) == (2, "Task 2", None)
    assert [t.images for t in tasks.load(pid)] == [tuple(ids_of(1, 3)), tuple(ids_of(4, 5))]
    assert [len(job.images) for job in jobs_of(first)] == [2, 1]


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
def test_the_task_and_the_images_of_a_job_are_found(projects, tasks, pid):
    import_into(projects, tasks, pid, 1, 5, job_size=2)
    import_into(projects, tasks, pid, 6, 6)
    assert tasks.task_of(pid, image_id(3)).id == 1 and tasks.task_of(pid, image_id(6)).id == 2
    assert tasks.task_of(pid, "f" * 16) is None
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


# -- speed -----------------------------------------------------------------------------------------------
def test_the_jobs_of_a_task_are_counted_from_the_index_without_reading_label_files(
    projects, images, labels, tasks, pid, monkeypatch
):
    Classes(projects, labels.count_class).add(pid, "Rose")
    ids = fake_images(projects, pid, 1, 300)
    tasks.register(pid, tasks.target(pid, job_size=100), ids)
    for number in (1, 2, 150, 299):
        labels.set_class(pid, ids[number - 1], "c001", 0)
    labels.labeled_ids(pid, "classification")  # builds the index once, as the first request does

    def refuse(*args, **kwargs):
        raise AssertionError("a label file was read")

    monkeypatch.setattr(Labels, "_read_path", staticmethod(refuse))
    monkeypatch.setattr(Labels, "_entry_of", staticmethod(refuse))
    task = tasks.get(pid, 1)
    counts = job_counts(task, labels.labeled_ids(pid, "classification"))
    assert [(c.n, c.images, c.labeled) for c in counts] == [(1, 100, 2), (2, 100, 1), (3, 100, 1)]


def test_the_state_of_50000_images_is_read_and_listed_quickly(projects, tasks, pid):
    fake_images(projects, pid, 1, 50_000)
    start = time.perf_counter()
    (only,) = tasks.load(pid)
    for _ in range(20):
        tasks.load(pid)  # cached: no file is parsed again
    assert time.perf_counter() - start < 10
    assert len(only.images) == 50_000
    assert isinstance(ImportTarget(tasks).keep_open, bool)


def test_deleting_a_job_removes_its_images_and_labels_and_the_later_jobs_move_up(
    projects, images, labels, tasks, pid
):
    Classes(projects, labels.count_class).add(pid, "Rose")
    task = import_into(projects, tasks, pid, 1, 5, job_size=2)
    labels.set_class(pid, image_id(3), "c001", 0)
    labels.set_class(pid, image_id(1), "c001", 0)
    for wrong in (None, 0, 1, 3):
        with pytest.raises(JobNotEmptyConfirm) as error:
            tasks.delete_job(pid, task.id, 2, wrong)
        assert error.value.params == {"task": task.id, "job": 2, "images": 2}
    with pytest.raises(TaskJobNotFound):
        tasks.delete_job(pid, task.id, 4, 1)
    with pytest.raises(TaskNotFound):
        tasks.delete_job(pid, 9, 1, 1)
    assert len(images.load(pid)) == 5  # nothing was touched
    assert tasks.delete_job(pid, task.id, 2, 2) == 2
    assert list(images.load(pid)) == [image_id(1), image_id(2), image_id(5)]
    assert tasks.get(pid, task.id).images == (image_id(1), image_id(2), image_id(5))
    assert [len(job.images) for job in jobs_of(tasks.get(pid, task.id))] == [2, 1]
    assert not labels.path_of(pid, image_id(3)).exists() and labels.path_of(pid, image_id(1)).exists()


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
