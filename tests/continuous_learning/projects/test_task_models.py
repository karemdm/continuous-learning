"""Tests of projects.task_models."""

import pytest
from tests.continuous_learning.projects.conftest import fake_images, ids_of, image_id, import_into

from continuous_learning.core.errors_jobs import (
    JobNotEmptyConfirm,
    JobSizeInvalid,
    TaskJobNotFound,
    TaskNameEmpty,
    TaskNameTooLong,
    TaskNotFound,
)
from continuous_learning.core.errors_projects import InvalidName
from continuous_learning.labeling.labels import Labels
from continuous_learning.projects import tasks as tasks_module
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.task_models import (
    Task,
    check_job_size,
    check_job_state,
    clean_task_name,
    default_name,
    into_job,
    job_counts,
    job_lengths,
    job_of,
    job_state,
    jobs_of,
    parse_job_size,
    revived,
    state_of_json,
    with_job_state,
    with_task_images,
    without_images,
    without_task_images,
)
from continuous_learning.projects.tasks import ImportTarget


def make(task_id=1, count=100, job_size=None, **fields):
    return Task(task_id, f"Task {task_id}", "t", job_size, tuple(ids_of(1, count)), **fields)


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


def test_a_job_nobody_marked_takes_its_state_from_its_progress():
    task = make(count=25, job_size=10)
    labeled = {image_id(n) for n in range(1, 11)} | {image_id(11)}
    counts = job_counts(task, labeled, {image_id(25)})
    assert [c.state for c in counts] == ["done", "in_progress", "new"]
    kept = job_counts(
        task, set(), {image_id(n) for n in range(21, 26)}
    )  # a job of references only is no work
    assert kept[2].state == "new"
    marked = with_job_state(task, 1, "in_progress")  # what a person marked wins
    assert job_counts(marked, labeled)[0].state == "in_progress"


def test_the_jobs_of_50000_images_are_counted_from_a_set():
    task = make(count=50_000, job_size=100)
    labeled = {image_id(n) for n in range(1, 50_001, 3)}
    counts = job_counts(task, labeled)
    assert len(counts) == 500 and sum(c.labeled for c in counts) == len(labeled)


def test_the_task_round_trips_through_json_and_ignores_unknown_fields():
    task = Task(4, "Four", "t", 20, ("a", "b"), True, True, "x")
    assert Task.from_json({**task.to_json(), "future": 1}) == task
    assert Task.from_json({"id": 1, "name": "n", "images": ["a"]}) == Task(1, "n", "", None, ("a",))
    with pytest.raises(KeyError):
        Task.from_json({"id": 1, "name": "n"})


def test_the_state_is_read_from_the_tasks_file_and_a_bad_shape_raises():
    task = Task(2, "Two", "t", None, ("a",))
    state = state_of_json({"next_id": 3, "tasks": [task.to_json()]})
    assert state.next_id == 3 and state.tasks == (task,) and state.placed == {"a": 2}
    with pytest.raises(ValueError):
        state_of_json({"next_id": "a", "tasks": []})
    with pytest.raises(TypeError):
        state_of_json({"next_id": 1, "tasks": [{"id": 1, "name": "n", "images": 5}]})


def test_the_job_states_round_trip_and_an_unknown_state_is_damage():
    task = Task(1, "n", "t", 1, ("a", "b", "c"), job_states=((1, "done"), (3, "in_progress")))
    assert task.to_json()["job_states"] == {"1": "done", "3": "in_progress"}
    assert Task.from_json(task.to_json()) == task
    with pytest.raises(ValueError, match="unknown job state"):
        Task.from_json({**task.to_json(), "job_states": {"1": "closed"}})
    with pytest.raises(TypeError):
        Task.from_json({**task.to_json(), "job_states": ["done"]})
    assert check_job_state("new") == "new"


def test_a_job_state_is_set_and_new_sticks_over_a_finished_progress():
    task = Task(1, "n", "t", 1, ("a", "b", "c"))
    assert job_state(task, 2) == "new"
    marked = with_job_state(with_job_state(task, 3, "done"), 1, "in_progress")
    assert marked.job_states == ((1, "in_progress"), (3, "done"))
    assert [count.state for count in job_counts(marked, set())] == ["in_progress", "new", "done"]
    reopened = with_job_state(marked, 3, "new")
    assert reopened.job_states == ((1, "in_progress"), (3, "new"))
    assert job_counts(reopened, {"a", "b", "c"})[2].state == "new"  # labeled, but the person opened it again


def test_removed_images_shrink_their_own_job_and_never_pull_images_from_the_next():
    task = Task(1, "n", "t", 2, ("a", "b", "c", "d", "e", "f"), job_states=((2, "done"),))
    smaller = without_task_images(task, {"a"})
    assert [job.images for job in jobs_of(smaller)] == [("b",), ("c", "d"), ("e", "f")]
    assert smaller.job_states == ((2, "done"),)
    assert without_task_images(task, {"x"}) is task


def test_a_job_left_empty_goes_with_its_state_and_the_later_jobs_move_up():
    task = Task(1, "n", "t", 1, ("a", "b", "c"), job_states=((1, "done"), (2, "in_progress"), (3, "done")))
    shorter = without_task_images(task, {"b"})
    assert [job.images for job in jobs_of(shorter)] == [("a",), ("c",)]
    assert shorter.job_states == ((1, "done"), (2, "done"))


def test_added_images_fill_a_new_last_job_and_never_a_marked_one():
    task = Task(1, "n", "t", 3, ("a", "b", "c", "d"))
    assert job_lengths(with_task_images(task, ["e", "f", "g"])) == (3, 3, 1)
    done = with_job_state(task, 2, "done")
    grown = with_task_images(done, ["e"])
    assert [job.images for job in jobs_of(grown)] == [("a", "b", "c"), ("d",), ("e",)]
    whole = Task(1, "n", "t", None, ("a", "b"))
    assert job_lengths(with_task_images(whole, ["c"])) == (3,)


def test_an_image_goes_back_to_the_job_of_its_anchor_or_to_the_end_without_one():
    task = Task(1, "n", "t", 2, ("a", "b", "c"), job_lengths=(1, 2))
    assert [job.images for job in jobs_of(into_job(task, "a", ["x"]))] == [("a", "x"), ("b", "c")]
    assert [job.images for job in jobs_of(into_job(task, "", ["x"]))] == [("a",), ("b", "c"), ("x",)]


def test_a_trashed_task_comes_back_once_with_its_jobs_and_a_free_name():
    task = Task(4, "Scans", "t", 2, ("a", "b", "c"), open=True, job_states=((2, "done"),), job_lengths=(2, 1))
    (back,) = revived([task], [Task(5, "scans", "t", None, ("z",))], {"a", "c"})
    assert (back.id, back.name, back.open) == (4, "Scans (2)", False)
    assert [job.images for job in jobs_of(back)] == [("a",), ("c",)] and back.job_states == ((2, "done"),)
    assert revived([task], [task], {"a"}) == [] and revived([task], [], {"z"}) == []


def test_an_image_that_leaves_and_comes_back_never_changes_the_images_of_the_other_jobs():
    task = make(count=30, job_size=10)
    before = [set(job.images) for job in jobs_of(task)]
    eighth = task.images[7]
    back = into_job(without_task_images(task, {eighth}), task.images[0], [eighth])
    assert [set(job.images) for job in jobs_of(back)] == before


def test_the_job_sizes_are_saved_and_a_task_without_them_has_chunks_of_job_size():
    task = Task(1, "n", "t", 2, ("a", "b", "c"), job_lengths=(1, 2))
    assert Task.from_json(task.to_json()) == task
    assert job_lengths(Task.from_json({"id": 1, "name": "n", "images": ["a", "b", "c"], "job_size": 2})) == (
        2,
        1,
    )
    assert job_lengths(Task(1, "n", "t", 2, ("a", "b", "c"), job_lengths=(5,))) == (2, 1)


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


def test_the_state_of_50000_images_is_read_once_and_listed_from_memory(projects, tasks, pid, monkeypatch):
    fake_images(projects, pid, 1, 50_000)
    (only,) = tasks.load(pid)
    reads = []
    original = tasks_module.read_json
    monkeypatch.setattr(
        tasks_module, "read_json", lambda *args, **kwargs: reads.append(args) or original(*args, **kwargs)
    )
    for _ in range(20):
        tasks.load(pid)
    assert reads == []  # cached: no file is parsed again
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


def test_without_images_keeps_the_order_and_drops_the_empty_tasks():
    one = Task(1, "a", "t", 1, ("x", "y"), job_states=((2, "done"),))
    two = Task(2, "b", "t", None, ("z",))
    assert without_images([one, two], {"y", "z"}) == [Task(1, "a", "t", 1, ("x",), job_lengths=(1,))]
    assert without_images([one, two], set()) == [one, two]
