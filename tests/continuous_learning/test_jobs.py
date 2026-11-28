import io
import threading
from functools import partial

import pytest

from continuous_learning import images as images_module
from continuous_learning import jobs
from continuous_learning.errors import ImportInProgress
from continuous_learning.images import Added, Duplicate, Images, ImportReport, Refusal, check_folder
from continuous_learning.projects import Projects
from continuous_learning.scheduler import Scheduler
from continuous_learning.workspace import Workspace

WAIT = 10


@pytest.fixture
def workspace(tmp_path):
    with Workspace.open(tmp_path / "ws") as opened:
        yield opened


@pytest.fixture
def projects(workspace):
    return Projects(workspace)


@pytest.fixture
def store(projects):
    return Images(projects)


@pytest.fixture
def pid(projects):
    return projects.create("Flowers").id


@pytest.fixture
def queue(workspace):
    scheduler = Scheduler(workspace)
    scheduler.start()
    yield scheduler
    scheduler.shutdown()


@pytest.fixture
def folder(tmp_path, make_image):
    root = tmp_path / "photos"
    for number in range(6):
        make_image(root / f"{number}.jpg", seed=number)
    return root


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

    def __call__(self, path, thumb=None):
        self.calls += 1
        if self.calls == self.count:
            self.reached.set()
            assert self.gate.wait(WAIT)
        return self.real(path, thumb)


def test_report_result_has_the_counts_and_the_refused_files():
    report = ImportReport(
        added=[Added("a", "a.jpg")],
        duplicates=[Duplicate("a", "b.jpg", True), Duplicate("a", "c.jpg", False)],
        refused=[Refusal("d.png", "corrupted_image"), Refusal("e.png", "image_too_large", {"pixels": 9})],
        ignored=3,
    )
    assert jobs.report_result(report) == {
        "counts": {
            "added": 1,
            "duplicates": 2,
            "refused": 2,
            "ignored": 3,
            "total": 5,
            "masks": 0,
            "masks_unsure": 0,
        },
        "refused": [
            {"name": "d.png", "code": "corrupted_image", "params": {}},
            {"name": "e.png", "code": "image_too_large", "params": {"pixels": 9}},
        ],
        "refused_omitted": 0,
        "cancelled": False,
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
        "refused": 1,
        "ignored": 1,
        "total": 8,
        "masks": 0,
        "masks_unsure": 0,
    }
    assert ended.result["refused"] == [{"name": "broken.png", "code": "not_an_image", "params": {}}]
    assert len(store.load(pid)) == 6


def test_import_uploads_as_a_job_removes_its_spool(queue, store, workspace, pid, make_image, tmp_path):
    one = make_image(tmp_path / "one.png", seed=1).read_bytes()
    spooled = store.spool_uploads(pid, [("one.png", io.BytesIO(one)), ("bad.jpg", io.BytesIO(b"nope"))])
    job = jobs.submit_import_uploads(queue, store, pid, spooled)
    assert job.params == {"source": "upload", "files": 2, "detect_masks": True}
    ended = queue.wait(job.id, WAIT)
    assert ended.state == "done" and ended.result is not None
    assert ended.result["counts"]["added"] == 1 and ended.result["refused"][0]["name"] == "bad.jpg"
    assert not spooled.folder.exists()


def test_cancelling_a_queued_upload_removes_its_spool(queue, store, pid, make_image, tmp_path):
    started, gate = threading.Event(), threading.Event()
    queue.submit("demo", partial(hold, started, gate))
    assert started.wait(WAIT)
    data = make_image(tmp_path / "one.png", seed=1).read_bytes()
    spooled = store.spool_uploads(pid, [("one.png", io.BytesIO(data))])
    job = jobs.submit_import_uploads(queue, store, pid, spooled)
    assert spooled.folder.is_dir()
    assert queue.cancel(job.id).state == "cancelled"
    assert not spooled.folder.exists() and len(store.load(pid)) == 0
    gate.set()


def test_cancelling_a_running_import_leaves_the_project_consistent(
    queue, store, projects, pid, tmp_path, make_image, monkeypatch
):
    root = tmp_path / "many"
    for number in range(30):
        make_image(root / f"{number:02d}.jpg", seed=number)
    spy = StopAt(5, images_module.read_image)
    monkeypatch.setattr(images_module, "read_image", spy)
    job = jobs.submit_import_folder(queue, store, pid, check_folder(str(root)))
    assert spy.reached.wait(WAIT)  # in the middle of the fifth image
    assert queue.get(job.id).state == "running" and projects.busy_reason(pid)
    queue.cancel(job.id)
    spy.gate.set()
    ended = queue.wait(job.id, WAIT)
    assert ended.state == "cancelled" and ended.result is not None and ended.result["cancelled"] is True
    added = ended.result["counts"]["added"]
    assert 5 <= added < 30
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
