import io
import json
import os
import threading
import time
from functools import partial
from types import SimpleNamespace

import pytest

from continuous_learning.core import folder_walk
from continuous_learning.core.errors_projects import ImportInProgress
from continuous_learning.data.importing import jobs
from continuous_learning.data.importing.import_resume import earlier_file, read_earlier, uploads_folder
from continuous_learning.data.media import image_collect
from continuous_learning.data.media import image_ingest as images_module
from continuous_learning.data.media.image_collect import check_folder
from continuous_learning.projects.image_records import Added, Duplicate, ImportReport, Refusal
from continuous_learning.projects.tasks import Tasks

WAIT = 10


@pytest.fixture
def folder(tmp_path, make_image):
    root = tmp_path / "photos"
    for number in range(6):
        make_image(root / f"{number}.jpg", seed=number)
    return root


@pytest.fixture
def tasks(projects, store):
    return Tasks(projects, store)


def hold(started, gate, context):
    started.set()
    assert gate.wait(WAIT)
    return {}


class StopAt:
    """A stand-in for ``read_image`` that holds the import in the middle of the ``count``-th new image."""

    def __init__(self, count, real):
        self.count = count
        self.real = real
        self.calls = 0
        self.reached = threading.Event()
        self.gate = threading.Event()

    def __call__(self, path, thumb=None, screen=None):
        self.calls += 1
        if self.calls == self.count:
            self.reached.set()
            assert self.gate.wait(WAIT)
        return self.real(path, thumb, screen=screen)


class CancelWhileListing:
    """A stand-in for ``collect`` that asks the job to stop before it lists the folder."""

    def __init__(self, queue):
        self.queue = queue
        self.job_id = ""

    def __call__(self, paths, cancelled, listed):
        self.queue.cancel(self.job_id)
        return image_collect.collect(paths, cancelled, listed)


class RefuseFolder:
    """A stand-in for ``os.scandir`` that is not allowed to list the folders of one name."""

    def __init__(self, name, real):
        self.name = name
        self.real = real

    def __call__(self, path):
        if os.path.basename(path) == self.name:
            raise PermissionError(13, "denied", path)
        return self.real(path)


def wait_until_done(queue, job_id, done):
    """Wait until the job has taken ``done`` files (they are taken in order, so a cancel comes after)."""
    deadline = time.monotonic() + WAIT
    while queue.get(job_id).done < done:
        assert time.monotonic() < deadline
        time.sleep(0.01)


def test_report_result_has_the_counts_and_the_refused_files():
    report = ImportReport(
        added=[Added("a", "a.jpg")],
        duplicates=[Duplicate("a", "b.jpg", True), Duplicate("a", "c.jpg", False, "day/c.jpg")],
        restored=[Added("f", "f.jpg")],
        refused=[Refusal("d.png", "corrupted_image"), Refusal("e.png", "image_too_large", {"pixels": 9})],
        ignored=3,
        unreadable=("locked", "deep/er"),
    )
    assert jobs.report_result(report) == {
        "counts": {
            "added": 1,
            "duplicates": 2,
            "restored": 1,
            "refused": 2,
            "ignored": 3,
            "unreadable": 2,
            "total": 6,
            "masks": 0,
            "masks_unsure": 0,
        },
        "refused": [
            {"name": "d.png", "code": "corrupted_image", "params": {}},
            {"name": "e.png", "code": "image_too_large", "params": {"pixels": 9}},
        ],
        "refused_omitted": 0,
        "duplicates": [
            {"name": "b.jpg", "path": "b.jpg", "alias": True},
            {"name": "c.jpg", "path": "day/c.jpg", "alias": False},
        ],
        "duplicates_omitted": 0,
        "ignored": [],
        "ignored_omitted": 3,
        "unreadable": ["locked", "deep/er"],
        "unreadable_omitted": 0,
        "data_folders": [],
        "cancelled": False,
        "task": None,
    }


def test_report_result_keeps_the_file_small_but_counts_everything(monkeypatch):
    monkeypatch.setattr(jobs, "REFUSED_KEPT", 2)
    report = ImportReport(refused=[Refusal(f"{n}.png", "not_an_image") for n in range(5)], cancelled=True)
    result = jobs.report_result(report)
    assert len(result["refused"]) == 2 and result["refused_omitted"] == 3
    assert result["counts"]["refused"] == 5 and result["cancelled"] is True


def test_import_folder_as_a_job(queue, store, pid, folder):
    (folder / "copy.jpg").write_bytes((folder / "0.jpg").read_bytes())
    (folder / "broken.png").write_bytes(b"not an image")
    (folder / "readme.txt").write_text("x", encoding="utf-8")
    job = jobs.submit_import_folder(queue, store, pid, check_folder(str(folder)))
    assert job.kind == "import_images" and job.project == pid and job.lane == "light"
    assert job.params == {"source": "folder", "path": str(folder.resolve()), "detect_masks": True}
    ended = queue.wait(job.id, WAIT)
    assert ended.state == "done" and (ended.done, ended.total) == (8, 8)
    assert ended.result is not None
    assert ended.result["counts"] == {
        "added": 6,
        "duplicates": 1,
        "restored": 0,
        "refused": 1,
        "ignored": 1,
        "unreadable": 0,
        "total": 8,
        "masks": 0,
        "masks_unsure": 0,
    }
    assert ended.result["refused"] == [{"name": "broken.png", "code": "not_an_image", "params": {}}]
    assert ended.result["duplicates"] == [{"name": "copy.jpg", "path": "copy.jpg", "alias": True}]
    assert ended.result["ignored"] == ["readme.txt"] and ended.result["ignored_omitted"] == 0
    assert len(store.load(pid)) == 6


def test_import_uploads_as_a_job_moves_its_spool_to_its_run_folder(
    queue, store, workspace, pid, make_image, tmp_path
):
    one = make_image(tmp_path / "one.png", seed=1).read_bytes()
    spooled = store.spool_uploads(pid, [("one.png", io.BytesIO(one)), ("bad.jpg", io.BytesIO(b"nope"))])
    job = jobs.submit_import_uploads(queue, store, pid, spooled)
    assert job.params == {"source": "upload", "files": 2, "detect_masks": True}
    ended = queue.wait(job.id, WAIT)
    assert ended.state == "done" and ended.result is not None
    assert ended.result["counts"]["added"] == 1 and ended.result["refused"][0]["name"] == "bad.jpg"
    assert not spooled.folder.exists() and (uploads_folder(workspace.root, job.id) / "00001.png").is_file()


def test_pausing_a_queued_upload_keeps_its_files_for_resume(queue, store, pid, make_image, tmp_path):
    started, gate = threading.Event(), threading.Event()
    queue.submit("demo", partial(hold, started, gate))
    assert started.wait(WAIT)
    data = make_image(tmp_path / "one.png", seed=1).read_bytes()
    spooled = store.spool_uploads(pid, [("one.png", io.BytesIO(data))])
    job = jobs.submit_import_uploads(queue, store, pid, spooled)
    assert queue.cancel(job.id).state == "cancelled"
    folder = uploads_folder(queue.workspace.root, job.id)
    assert not spooled.folder.exists() and folder.is_dir() and len(store.load(pid)) == 0
    gate.set()


def test_cancelling_a_running_import_leaves_the_project_consistent(
    queue, store, projects, pid, tmp_path, make_image, monkeypatch
):
    root = tmp_path / "many"
    for number in range(30):
        make_image(root / f"{number:02d}.jpg", seed=number)
    monkeypatch.setattr(images_module, "worker_count", lambda: 1)  # the files are read in order
    spy = StopAt(5, images_module.read_image)
    monkeypatch.setattr(images_module, "read_image", spy)
    job = jobs.submit_import_folder(queue, store, pid, check_folder(str(root)))
    assert spy.reached.wait(WAIT)  # in the middle of the fifth image, after the four before it were taken
    wait_until_done(queue, job.id, 4)
    assert queue.get(job.id).state == "running" and projects.busy_reason(pid)
    queue.cancel(job.id)
    spy.gate.set()
    ended = queue.wait(job.id, WAIT)
    assert ended.state == "cancelled" and ended.result is not None and ended.result["cancelled"] is True
    added = ended.result["counts"]["added"]
    assert 4 <= added < 30  # the job thread took the four before the held file
    records = store.load(pid)
    assert len(records) == added  # the index lists exactly what was imported
    for image_id in records:
        record, original = store.original_of(image_id)
        assert original.is_file() and store.thumbnail_of(image_id).is_file()
    assert projects.busy_reason(pid) is None
    projects.delete(pid)  # free again


def test_a_failed_import_has_the_error_code_and_cleans_up(queue, store, projects, pid, make_image, tmp_path):
    started, gate = threading.Event(), threading.Event()
    queue.submit("demo", partial(hold, started, gate))
    assert started.wait(WAIT)
    data = make_image(tmp_path / "one.png", seed=1).read_bytes()
    spooled = store.spool_uploads(pid, [("one.png", io.BytesIO(data))])
    job = jobs.submit_import_uploads(queue, store, pid, spooled)
    projects.delete(pid)  # the project goes away while the job waits
    gate.set()
    ended = queue.wait(job.id, WAIT)
    assert ended.state == "failed" and ended.error_code == "project_not_found"
    assert ended.error_params == {"project": pid} and ended.result is None
    assert not spooled.folder.exists()


def test_a_second_import_into_a_project_is_refused_while_one_is_queued_or_running(
    queue, store, projects, pid, folder, tmp_path, make_image
):
    started, gate = threading.Event(), threading.Event()
    queue.submit("demo", partial(hold, started, gate))
    assert started.wait(WAIT)  # the lane is busy, so the import below stays queued
    first = jobs.submit_import_folder(queue, store, pid, check_folder(str(folder)))
    assert queue.get(first.id).state == "queued"
    with pytest.raises(ImportInProgress) as caught:
        jobs.submit_import_folder(queue, store, pid, check_folder(str(folder)))
    assert caught.value.code == "import_in_progress"
    assert caught.value.params == {"project": "Flowers", "project_id": pid}
    data = make_image(tmp_path / "one.png", seed=1).read_bytes()
    spooled = store.spool_uploads(pid, [("one.png", io.BytesIO(data))])
    with pytest.raises(ImportInProgress):
        jobs.submit_import_uploads(queue, store, pid, spooled)
    other = projects.create("Birds").id  # another project is not affected
    assert jobs.submit_import_folder(queue, store, other, check_folder(str(folder))).state == "queued"
    gate.set()
    assert queue.wait(first.id, WAIT).state == "done"
    again = jobs.submit_import_folder(queue, store, pid, check_folder(str(folder)))  # over: accepted
    assert queue.wait(again.id, WAIT).state == "done"


def test_the_check_and_the_queueing_are_one_step_even_with_several_threads(queue, store, pid, folder):
    started, gate = threading.Event(), threading.Event()
    queue.submit("demo", partial(hold, started, gate))
    assert started.wait(WAIT)
    outcomes = []

    def attempt():
        try:
            jobs.submit_import_folder(queue, store, pid, check_folder(str(folder)))
            outcomes.append("queued")
        except ImportInProgress:
            outcomes.append("refused")

    threads = [threading.Thread(target=attempt) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(WAIT)
    assert sorted(outcomes) == ["queued"] + ["refused"] * 7
    gate.set()


def test_target_params_say_where_the_images_go(tasks, pid):
    assert jobs.target_params(None) == {}
    assert jobs.target_params(tasks.target(pid)) == {}
    named = tasks.target(pid, name="Field", job_size=20, keep_open=True)
    assert jobs.target_params(named) == {"task_open": 1, "task_name": "Field", "job_size": 20}


def test_an_import_makes_a_task_named_and_split_as_asked(queue, store, tasks, pid, folder):
    target = tasks.target(pid, name="Field trip", job_size=4)
    job = jobs.submit_import_folder(queue, store, pid, check_folder(str(folder)), target=target)
    assert job.params["task_name"] == "Field trip" and job.params["job_size"] == 4
    ended = queue.wait(job.id, WAIT)
    assert ended.result is not None
    assert ended.result["task"] == {"id": 1, "name": "Field trip", "images": 6, "open": False}
    (task,) = tasks.load(pid)
    assert (task.name, task.job_size, list(task.images)) == ("Field trip", 4, list(store.load(pid)))


def test_a_second_import_of_the_same_files_makes_no_task(queue, store, tasks, pid, folder):
    first = jobs.submit_import_folder(queue, store, pid, check_folder(str(folder)), target=tasks.target(pid))
    queue.wait(first.id, WAIT)
    again = jobs.submit_import_folder(queue, store, pid, check_folder(str(folder)), target=tasks.target(pid))
    ended = queue.wait(again.id, WAIT)
    assert ended.result is not None and ended.result["counts"]["duplicates"] == 6
    assert ended.result["task"] is None and [t.name for t in tasks.load(pid)] == ["Task 1"]


def test_uploads_in_batches_fill_one_open_task_and_the_last_closes_it(
    queue, store, tasks, pid, make_image, tmp_path
):
    data = [make_image(tmp_path / f"{n}.png", seed=n).read_bytes() for n in range(4)]
    first = store.spool_uploads(pid, [(f"{n}.png", io.BytesIO(data[n])) for n in (0, 1)])
    job = jobs.submit_import_uploads(
        queue, store, pid, first, target=tasks.target(pid, job_size=3, keep_open=True)
    )
    started = queue.wait(job.id, WAIT).result["task"]
    assert started == {"id": 1, "name": "Task 1", "images": 2, "open": True}
    second = store.spool_uploads(pid, [(f"{n}.png", io.BytesIO(data[n])) for n in (2, 3)])
    target = tasks.target(pid, task_id=1)
    job = jobs.submit_import_uploads(queue, store, pid, second, target=target)
    assert job.params["task"] == 1
    assert queue.wait(job.id, WAIT).result["task"] == {"id": 1, "name": "Task 1", "images": 2, "open": False}
    (task,) = tasks.load(pid)
    assert len(task.images) == 4 and not task.open and not task.incomplete and task.job_size == 3


def test_a_cancelled_import_keeps_the_images_it_added_in_the_task(
    queue, store, projects, tasks, pid, tmp_path, make_image, monkeypatch
):
    root = tmp_path / "many"
    for number in range(30):
        make_image(root / f"{number:02d}.jpg", seed=number)
    monkeypatch.setattr(images_module, "worker_count", lambda: 1)  # the files are read in order
    spy = StopAt(5, images_module.read_image)
    monkeypatch.setattr(images_module, "read_image", spy)
    job = jobs.submit_import_folder(queue, store, pid, check_folder(str(root)), target=tasks.target(pid))
    assert spy.reached.wait(WAIT)
    wait_until_done(queue, job.id, 4)
    assert tasks.load(pid) == []  # the images of a running import are not adopted into a task meanwhile
    queue.cancel(job.id)
    spy.gate.set()
    ended = queue.wait(job.id, WAIT)
    assert ended.result is not None
    (task,) = tasks.load(pid)
    assert len(task.images) == ended.result["counts"]["added"] == len(store.load(pid))


def test_an_import_still_waiting_is_queued_again_with_its_folder_and_its_task(
    queue, store, tasks, pid, folder
):
    target = tasks.target(pid, name="Field trip", job_size=4, keep_open=True)
    with queue.hold():
        job = jobs.submit_import_folder(queue, store, pid, check_folder(str(folder)), False, target)
        queue.cancel(job.id)
    stored = json.loads((queue.workspace.root / "queue.json").read_text(encoding="utf-8"))["jobs"][-1]
    assert stored["resume"] == {"name": jobs.RESUME_FOLDER, "args": stored["resume"]["args"]}  # goes on
    again = jobs.resume_import_folder(queue, store, tasks, **stored["resume"]["args"])
    assert again.params == job.params
    ended = queue.wait(again.id, WAIT)
    assert ended.result["task"] == {"id": 1, "name": "Field trip", "images": 6, "open": True}


def test_a_cancelled_import_resumed_goes_on_after_the_images_it_finished(
    queue, store, tasks, pid, tmp_path, make_image, monkeypatch
):
    root = tmp_path / "many"
    for number in range(30):
        make_image(root / f"{number:02d}.jpg", seed=number)
    monkeypatch.setattr(images_module, "worker_count", lambda: 1)  # the files are read in order
    spy = StopAt(5, images_module.read_image)
    monkeypatch.setattr(images_module, "read_image", spy)
    queue.remakes.add(jobs.RESUME_FOLDER, partial(jobs.resume_import_folder, queue, store, tasks))
    job = jobs.submit_import_folder(queue, store, pid, check_folder(str(root)), target=tasks.target(pid))
    assert spy.reached.wait(WAIT)
    wait_until_done(queue, job.id, 4)
    queue.cancel(job.id)
    spy.gate.set()
    stopped = queue.wait(job.id, WAIT)
    assert stopped.resumable and (task := tasks.load(pid)[0]).open  # left open for the rest of the images
    finished = stopped.result["counts"]["added"]
    calls = spy.calls
    queue.resume(job.id)
    ended = queue.wait(job.id, WAIT)
    assert ended.state == "done" and spy.calls - calls == 30 - finished  # finished images are not read again
    assert (ended.done, ended.total, ended.kept) == (30, 30, finished)
    assert ended.result["counts"] == {**ended.result["counts"], "added": 30, "duplicates": 0}
    (task,) = tasks.load(pid)
    assert ended.result["task"] == {"id": task.id, "name": task.name, "images": 30, "open": False}
    assert len(task.images) == 30 and not task.open


def test_a_running_import_keeps_what_the_index_holds_so_a_kill_loses_nothing(
    queue, store, pid, tmp_path, make_image, monkeypatch
):
    root = tmp_path / "many"
    for number in range(10):
        make_image(root / f"{number:02d}.jpg", seed=number)
    monkeypatch.setattr(images_module, "worker_count", lambda: 1)  # the files are read in order
    monkeypatch.setattr(images_module, "batch_size", lambda known: 2)  # the index is written every 2 images
    spy = StopAt(6, images_module.read_image)
    monkeypatch.setattr(images_module, "read_image", spy)
    job = jobs.submit_import_folder(queue, store, pid, check_folder(str(root)))
    assert spy.reached.wait(WAIT)
    wait_until_done(queue, job.id, 5)
    keeping = earlier_file(queue.workspace.root, job.id)
    kept = read_earlier(keeping)  # what a resume after a kill would read now
    assert kept is not None and kept.images == 4 and len(kept.report.added) == 4
    assert {item.id for item in kept.report.added} == set(store.load(pid))
    spy.gate.set()
    assert queue.wait(job.id, WAIT).state == "done"
    assert not keeping.exists()  # a finished import keeps nothing


def test_a_folder_import_names_the_subfolders_it_could_not_read(
    queue, store, pid, folder, make_image, monkeypatch
):
    make_image(folder / "locked" / "b.jpg", seed=40)
    monkeypatch.setattr(folder_walk.os, "scandir", RefuseFolder("locked", folder_walk.os.scandir))
    job = jobs.submit_import_folder(queue, store, pid, check_folder(str(folder)))
    ended = queue.wait(job.id, WAIT)
    assert ended.result["counts"]["added"] == 6 and ended.result["counts"]["unreadable"] == 1
    assert ended.result["unreadable"] == ["locked"]


def test_a_folder_import_leaves_out_a_data_folder_of_the_app_inside_and_says_so(
    queue, store, pid, folder, make_image
):
    make_image(folder / "cl-data" / "projects" / "p0001" / "cache" / "thumbs" / "x.webp", seed=41)
    (folder / "cl-data" / "workspace.json").write_text("{}", encoding="utf-8")
    job = jobs.submit_import_folder(queue, store, pid, check_folder(str(folder)))
    ended = queue.wait(job.id, WAIT)
    assert ended.result["counts"]["added"] == 6 and ended.result["counts"]["ignored"] == 0
    assert ended.result["data_folders"] == ["cl-data"]


def test_an_import_cancelled_while_its_folder_is_listed_stops_there(queue, store, pid, folder, monkeypatch):
    spy = CancelWhileListing(queue)
    monkeypatch.setattr(jobs, "collect", spy)
    with queue.hold():
        spy.job_id = jobs.submit_import_folder(queue, store, pid, check_folder(str(folder))).id
    ended = queue.wait(spy.job_id, WAIT)
    assert ended.state == "cancelled" and ended.result["cancelled"] and store.load(pid) == {}


def test_the_listing_of_a_folder_is_reported_as_its_own_phase():
    calls = []
    context = SimpleNamespace(progress=lambda *args, **named: calls.append((args, named)))
    jobs.listing_progress(context, 6)
    assert calls == [((6, 0), {"phase": jobs.LISTING})]


def test_a_paused_upload_resumed_goes_on_after_the_images_it_finished(
    queue, store, tasks, pid, tmp_path, make_image, monkeypatch
):
    data = [make_image(tmp_path / f"{n:02d}.jpg", seed=n).read_bytes() for n in range(12)]
    spooled = store.spool_uploads(pid, [(f"{n:02d}.jpg", io.BytesIO(data[n])) for n in range(12)])
    monkeypatch.setattr(images_module, "worker_count", lambda: 1)  # the files are read in order
    spy = StopAt(5, images_module.read_image)
    monkeypatch.setattr(images_module, "read_image", spy)
    queue.remakes.add(jobs.RESUME_UPLOADS, partial(jobs.resume_import_uploads, queue, store, tasks))
    job = jobs.submit_import_uploads(queue, store, pid, spooled, target=tasks.target(pid))
    assert spy.reached.wait(WAIT)
    wait_until_done(queue, job.id, 4)
    queue.cancel(job.id)
    spy.gate.set()
    stopped = queue.wait(job.id, WAIT)
    assert stopped.resumable and tasks.load(pid)[0].open
    finished, calls = stopped.result["counts"]["added"], spy.calls
    queue.resume(job.id)
    ended = queue.wait(job.id, WAIT)
    assert ended.state == "done" and spy.calls - calls == 12 - finished  # finished images are not read again
    assert (ended.done, ended.total, ended.kept) == (12, 12, finished)
    assert ended.result["counts"]["added"] == 12 and ended.result["counts"]["duplicates"] == 0
    (task,) = tasks.load(pid)
    assert len(task.images) == 12 and not task.open
