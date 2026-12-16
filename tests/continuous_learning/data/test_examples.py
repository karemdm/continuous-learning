import hashlib
import json
from dataclasses import replace

import pytest

from continuous_learning.core.errors_install import (
    ExampleConsentRequired,
    ExampleDownloadFailed,
    ExampleInvalid,
    ExampleNotFound,
)
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.examples import (
    EXAMPLES_DIR,
    ExampleError,
    Examples,
    ensure_example,
    example_root,
    folder_of,
    is_ready,
    submit_example_download,
    validate_example,
)
from continuous_learning.ml.catalog.weights import DownloadCancelled


def fetch(root, example, url, consent=True, cancelled=lambda: False, seen=None):
    progress = (lambda done, total: seen.append((done, total))) if seen is not None else (lambda *_: None)
    return ensure_example(root, example, consent, progress, cancelled, url)


def test_the_catalogue_entry_of_the_package_is_valid_and_pins_what_it_downloads():
    examples = Examples()
    assert not examples.damaged
    example = examples.get("concrete-surface")
    assert example.licence == "CC BY 4.0" and example.type == "classification"
    assert example.url.startswith("https://") and len(example.sha256) == 64 and example.bytes > 0
    assert (
        sorted(example.classes) == ["cracked", "healthy"]
        and example.images == 132
        and example.teach_per_class == 10
        and (len(example.labeled), len(example.unlabeled)) == (60, 72)
    )
    assert not set(example.labeled) & set(example.unlabeled)
    assert example.folders == ["_unlabeled", "cracked", "healthy"]
    assert [path.name for path in EXAMPLES_DIR.glob("*.json")] == ["concrete-surface.json"]


def test_an_example_that_is_not_in_the_catalogue_is_not_found(example_kit):
    with pytest.raises(ExampleNotFound):
        example_kit.build().get("other")


def test_a_damaged_entry_is_set_aside_with_its_reason(example_kit):
    example_kit.build()
    (example_kit.folder / "broken.json").write_text("{not json", encoding="utf-8")
    (example_kit.folder / "short.json").write_text(json.dumps({"id": "short"}), encoding="utf-8")
    examples = Examples((example_kit.folder,))
    assert set(examples.examples) == {"tiles"} and set(examples.damaged) == {"broken", "short"}


@pytest.mark.parametrize(
    ("change", "field"),
    [
        ({"sha256": "abc"}, "sha256"),
        ({"bytes": 0}, "bytes"),
        ({"bytes": True}, "bytes"),
        ({"classes": ["only"]}, "classes"),
        ({"url": "http://example.org/a.zip"}, "url"),
        ({"file": "../a.zip"}, "file"),
        ({"folder": "../up"}, "folder"),
        ({"folder": "/abs"}, "folder"),
        ({"name": {"en": "x"}}, "name"),
        ({"id": "other"}, "id"),
        ({"author": " "}, "author"),
    ],
)
def test_an_entry_that_breaks_the_contract_names_the_field(example_kit, change, field):
    example_kit.build()
    path = example_kit.folder / "tiles.json"
    data = {**json.loads(path.read_text(encoding="utf-8")), **change}
    with pytest.raises(ExampleError) as raised:
        validate_example(data, path)
    assert raised.value.field == field


def test_an_entry_must_be_an_object(tmp_path):
    with pytest.raises(ExampleError):
        validate_example([], tmp_path / "x.json")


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


@pytest.mark.parametrize("name", ["top/processed/../../x/a.jpg", "/abs/a.jpg", "top\\processed\\x\\a.jpg"])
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


def test_without_pinned_images_every_labelled_image_teaches(example_kit, tmp_path):
    entry = json.loads(next(example_kit.build().roots[0].glob("*.json")).read_text(encoding="utf-8"))
    path = tmp_path / "tiles.json"
    assert validate_example(entry, path).teach_per_class is None
    assert validate_example({**entry, "teach": 2}, path).teach_per_class == 2
    for bad in (-1, True, "4"):
        with pytest.raises(ExampleError):
            validate_example({**entry, "teach": bad}, path)


@pytest.mark.parametrize(
    "change",
    [
        {"labeled": "cracked/a.jpg"},
        {"labeled": ["other/a.jpg"], "images": 1},
        {"labeled": ["cracked/a.jpg", "cracked/a.jpg"], "images": 2},
        {"unlabeled": ["cracked/.hidden"], "images": 1},
        {"unlabeled": ["cracked/x/a.jpg"], "images": 1},
        {"labeled": ["cracked/cracked_0.jpg"], "images": 5},
    ],
)
def test_pinned_images_must_be_distinct_files_of_a_class_folder_counted_in_images(
    example_kit, tmp_path, change
):
    entry = json.loads(next(example_kit.build().roots[0].glob("*.json")).read_text(encoding="utf-8"))
    with pytest.raises(ExampleError):
        validate_example({**entry, **change}, tmp_path / "tiles.json")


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
