import hashlib
from dataclasses import replace
from functools import partial

import pytest

from continuous_learning.core.download import DownloadCancelled
from continuous_learning.core.errors_install import (
    ExampleConsentRequired,
    ExampleDownloadFailed,
    ExampleInvalid,
)
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.example_download import (
    EXAMPLE_DOWNLOAD,
    ensure_example,
    example_root,
    folder_of,
    is_ready,
    submit_example_download,
)


def fetch(root, example, url, consent=True, cancelled=lambda: False, seen=None):
    progress = (lambda done, total: seen.append((done, total))) if seen is not None else (lambda *_: None)
    return ensure_example(root, example, consent, progress, cancelled, url)


def test_without_consent_nothing_is_downloaded(tmp_path, example_kit):
    example = example_kit.build().get("tiles")
    with pytest.raises(ExampleConsentRequired) as raised:
        fetch(tmp_path / "ws", example, example_kit.url, consent=False)
    assert raised.value.params["licence"] == "CC BY 4.0" and raised.value.params["source"]
    assert not (tmp_path / "ws").exists()


def test_a_consented_download_is_verified_unpacked_marked_ready_and_not_repeated(tmp_path, example_kit):
    example = example_kit.build().get("tiles")
    root, seen = tmp_path / "ws", []
    folder = fetch(root, example, example_kit.url, seen=seen)
    assert folder == folder_of(root, example) and is_ready(root, example)
    assert sorted(path.name for path in folder.iterdir()) == ["cracked", "healthy"]
    assert len(list((folder / "cracked").iterdir())) == 3 and len(list((folder / "healthy").iterdir())) == 4
    assert not list(folder.rglob("*.txt")) and not (folder.parent.parent / "other").exists()
    assert seen[-1] == (example.bytes, example.bytes)
    assert not list(example_root(root, example).glob("*.zip*"))  # the archive is not kept
    assert (
        fetch(root, example, "http://127.0.0.1:1/never", consent=False) == folder
    )  # ready: no consent, no network


def test_a_cancel_stops_the_download_and_deletes_everything(tmp_path, example_kit):
    example = example_kit.build().get("tiles")
    with pytest.raises(DownloadCancelled):
        fetch(tmp_path / "ws", example, example_kit.url, cancelled=lambda: True)
    assert not example_root(tmp_path / "ws", example).exists() and not is_ready(tmp_path / "ws", example)


def test_a_file_that_is_not_the_pinned_one_is_deleted(tmp_path, example_kit):
    example = replace(example_kit.build().get("tiles"), sha256="0" * 64)
    with pytest.raises(ExampleInvalid):
        fetch(tmp_path / "ws", example, example_kit.url)
    assert not example_root(tmp_path / "ws", example).exists()


def test_a_different_size_is_deleted(tmp_path, example_kit):
    example = replace(example_kit.build().get("tiles"), bytes=5)
    with pytest.raises(ExampleInvalid):
        fetch(tmp_path / "ws", example, example_kit.url)


def test_a_server_that_does_not_answer_fails_without_keeping_anything(tmp_path, example_kit):
    example = example_kit.build().get("tiles")
    with pytest.raises(ExampleDownloadFailed) as raised:
        fetch(tmp_path / "ws", example, example_kit.address + "/missing.zip")
    assert "reason" not in raised.value.public_params
    assert not example_root(tmp_path / "ws", example).exists()


@pytest.mark.parametrize(
    "name",
    ["top/processed/../../x/a.jpg", "/abs/a.jpg", "top\\processed\\x\\a.jpg", "top/processed/c:x/a.jpg"],
)
def test_an_archive_with_an_entry_that_leaves_the_folder_is_refused(tmp_path, example_kit, name):
    example = example_kit.build(bad=name).get("tiles")
    with pytest.raises(ExampleInvalid):
        fetch(tmp_path / "ws", example, example_kit.url)
    assert not example_root(tmp_path / "ws", example).exists()
    assert not (tmp_path / "ws" / "x").exists()


def test_an_archive_that_does_not_hold_the_classes_of_the_entry_is_refused(tmp_path, example_kit):
    example = replace(
        example_kit.build({"cracked": 2, "other": 2}).get("tiles"), classes=("cracked", "healthy")
    )
    with pytest.raises(ExampleInvalid):
        fetch(tmp_path / "ws", example, example_kit.url)


def test_an_archive_that_is_not_a_zip_is_refused(tmp_path, example_kit):
    example = example_kit.build().get("tiles")
    data = b"not a zip" * 10
    (tmp_path / "site" / "archive.zip").write_bytes(data)
    example = replace(example, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    with pytest.raises(ExampleInvalid):
        fetch(tmp_path / "ws", example, example_kit.url)


def test_the_download_job_asks_consent_before_it_is_queued_and_needs_none_when_ready(tmp_path, example_kit):
    example = example_kit.build().get("tiles")
    workspace = Workspace.open(tmp_path / "ws")
    scheduler = Scheduler(workspace)
    scheduler.start()
    try:
        with pytest.raises(ExampleConsentRequired):
            submit_example_download(scheduler, workspace.root, example, False, example_kit.url)
        job = submit_example_download(scheduler, workspace.root, example, True, example_kit.url)
        finished = scheduler.wait(job.id, 20)
        assert finished.state == "done" and finished.result == {"example": "tiles", "cancelled": False}
        assert is_ready(workspace.root, example)
        again = submit_example_download(scheduler, workspace.root, example, False, example_kit.url)
        assert scheduler.wait(again.id, 20).state == "done"
    finally:
        scheduler.shutdown()
        workspace.close()


def test_a_download_job_cancelled_before_it_starts_ends_cancelled_with_nothing_kept(tmp_path, example_kit):
    example = example_kit.build().get("tiles")
    workspace = Workspace.open(tmp_path / "ws")
    scheduler = Scheduler(workspace)
    try:
        job = submit_example_download(scheduler, workspace.root, example, True, example_kit.url)
        scheduler.cancel(job.id)
        scheduler.start()
        assert scheduler.wait(job.id, 20).state == "cancelled"
        assert not is_ready(workspace.root, example)
    finally:
        scheduler.shutdown()
        workspace.close()


def test_only_the_pinned_images_are_unpacked_and_the_unlabelled_ones_have_their_own_folder(
    tmp_path, example_kit
):
    pinned = {
        "labeled": ["cracked/cracked_0.jpg", "healthy/healthy_1.jpg"],
        "unlabeled": ["cracked/cracked_2.jpg", "healthy/healthy_3.jpg"],
        "images": 4,
    }
    example = example_kit.build(**pinned).get("tiles")
    folder = fetch(tmp_path / "ws", example, example_kit.url)
    found = sorted(path.relative_to(folder).as_posix() for path in folder.rglob("*.jpg"))
    assert found == [
        "_unlabeled/cracked_2.jpg",
        "_unlabeled/healthy_3.jpg",
        "cracked/cracked_0.jpg",
        "healthy/healthy_1.jpg",
    ]


def test_a_detection_example_keeps_the_voc_files_of_its_labelled_images_only(tmp_path, example_kit):
    pinned = {"labeled": ["img_0.jpg", "img_1.jpg"], "unlabeled": ["img_2.jpg", "img_3.jpg"], "images": 4}
    example = example_kit.build_boxes(**pinned).get("tiles")
    folder = fetch(tmp_path / "ws", example, example_kit.url)
    found = sorted(path.relative_to(folder).as_posix() for path in folder.rglob("*.*"))
    assert found == [
        "_unlabeled/img_2.jpg",
        "_unlabeled/img_3.jpg",
        "annotations/img_0.xml",
        "annotations/img_1.xml",
        "images/img_0.jpg",
        "images/img_1.jpg",
    ]


def test_a_detection_example_without_pins_keeps_every_image_and_voc_file(tmp_path, example_kit):
    example = example_kit.build_boxes(count=3).get("tiles")
    folder = fetch(tmp_path / "ws", example, example_kit.url)
    assert sorted(path.name for path in folder.iterdir()) == ["annotations", "images"]
    assert [len(list((folder / name).iterdir())) for name in ("annotations", "images")] == [3, 3]


def test_two_downloads_asked_at_once_queue_one_job_and_a_later_ask_follows_it(
    example_kit, idle_queue, at_once
):
    example = example_kit.build().get("tiles")
    root = idle_queue.workspace.root
    jobs = at_once(
        idle_queue, partial(submit_example_download, idle_queue, root, example, True, example_kit.url)
    )
    assert len(jobs) == 2 and jobs[0].id == jobs[1].id
    assert (
        submit_example_download(idle_queue, root, example, False).id == jobs[0].id
    )  # no consent asked again
    assert [job.kind for job in idle_queue.list()] == [EXAMPLE_DOWNLOAD]
