import json
import zipfile
from pathlib import Path

import pytest

from continuous_learning.core.errors_archive import ArchiveExists
from continuous_learning.data.archive import scrub
from continuous_learning.data.archive.contents import DATA, Planned
from continuous_learning.data.archive.manifest import ARCHIVE_FORMAT_VERSION, MANIFEST_NAME, ArchiveEntry
from continuous_learning.data.archive.media import IMAGE_MISSING
from continuous_learning.data.archive.scrub import user_names
from continuous_learning.data.archive.writer import (
    PART_SUFFIX,
    Counter,
    ExportOptions,
    file_bytes,
    never_cancelled,
    no_progress,
    write_archive,
)
from continuous_learning.data.media.tags import Tags

FAKE_USER = "ana-test-user"


@pytest.fixture
def kit(auto_kit, tmp_path, monkeypatch):
    """A project with a version, labels, images kept to measure and a tag, imported from a folder named after
    a user (``ana-test-user``), so its paths name that user."""
    monkeypatch.setattr(scrub, "user_names", lambda: (*user_names(), FAKE_USER))
    auto_kit.folder = tmp_path / "Users" / FAKE_USER / "Pictures"
    auto_kit.ready()
    extra = auto_kit.add(2)
    for image_id in extra[:2]:
        auto_kit.labels.import_reference(auto_kit.pid, image_id, auto_kit.class_ids[0], "measure_some")
    Tags(auto_kit.projects).add(auto_kit.pid, extra[:3], "sunny")
    return auto_kit


def archived(path):
    with zipfile.ZipFile(path) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def project_json(files, name):
    return json.loads(files[f"project/{name}"].decode("utf-8"))


def test_export_keeps_labels_classes_check_set_and_measure(kit, tmp_path):
    report = write_archive(kit.projects, kit.pid, tmp_path / "flowers.zip")
    files = archived(tmp_path / "flowers.zip")
    folder = kit.project_dir
    labels = sorted((folder / "labels").glob("*.json"))
    assert labels
    for path in labels:
        assert project_json(files, f"labels/{path.name}") == json.loads(path.read_text(encoding="utf-8"))
    original = json.loads((folder / "project.json").read_text(encoding="utf-8"))
    assert project_json(files, "project.json")["classes"] == original["classes"]
    for name in ("models/m1/check.json", "models/m1/support.json", "models/runs/j0001.json"):
        assert project_json(files, name) == json.loads((folder / name).read_text(encoding="utf-8"))
    card = json.loads((folder / "models/m1/card.json").read_text(encoding="utf-8"))
    assert project_json(files, "models/m1/card.json")["measure"] == card.get("measure")
    counts = report.counts
    assert counts["classes"] == 3 and counts["references"] == 2 and counts["tags"] == 1
    assert (
        counts["versions"] == 1 and counts["runs"] == 1 and counts["images"] == len(kit.images.load(kit.pid))
    )
    assert counts["labels"] == 36


def test_the_manifest_lists_every_file_with_its_hash(kit, tmp_path):
    report = write_archive(kit.projects, kit.pid, tmp_path / "flowers.zip")
    files = archived(tmp_path / "flowers.zip")
    manifest = json.loads(files.pop(MANIFEST_NAME))
    assert manifest["format_version"] == ARCHIVE_FORMAT_VERSION
    assert manifest["project"] == {
        "id": kit.pid,
        "name": "Flowers",
        "description": "",
        "types": ["classification"],
    }
    assert manifest["content"] == {"images": False, "weights": False}
    listed = {entry["path"]: entry for entry in manifest["files"]}
    assert set(listed) == set(files)
    assert all(ArchiveEntry.of(name, data).to_json() == listed[name] for name, data in files.items())
    assert manifest["counts"] == report.counts | {"snapshots": 0}
    assert manifest["skipped"]["weights"] == 1  # head.npz of m1
    assert manifest["weights"] == []
    assert not any(name.startswith("images/") for name in files)
    assert "project/models/m1/head.npz" not in files
    assert "project/labels.index.json" not in files
    assert report.files == len(files) and report.size == (tmp_path / "flowers.zip").stat().st_size


def test_no_local_path_and_no_user_name_go_into_the_archive(kit, tmp_path):
    source = json.loads((kit.project_dir / "images.json").read_text(encoding="utf-8"))
    assert FAKE_USER in json.dumps(source)  # the project itself names the folder of the user
    write_archive(kit.projects, kit.pid, tmp_path / "flowers.zip")
    text = b"".join(archived(tmp_path / "flowers.zip").values()).decode("utf-8", errors="replace").lower()
    escaped = json.dumps(str(tmp_path))[1:-1].lower()
    for secret in (
        str(tmp_path).lower(),
        escaped,
        str(Path.home()).lower(),
        *[n.lower() for n in user_names()],
    ):
        assert secret not in text
    assert FAKE_USER not in text
    images = json.loads(archived(tmp_path / "flowers.zip")["project/images.json"])["images"]
    assert {entry["group"] for entry in images.values()} == {"folder-1"}
    assert all(entry["source"] == entry["name"] for entry in images.values())


def test_an_existing_file_is_never_overwritten(kit, tmp_path):
    target = tmp_path / "flowers.zip"
    target.write_bytes(b"mine")
    with pytest.raises(ArchiveExists):
        write_archive(kit.projects, kit.pid, target)
    assert target.read_bytes() == b"mine"


def test_a_cancel_leaves_nothing(kit, tmp_path):
    seen = []
    progress = lambda done, total: seen.append(done)  # noqa: E731
    found = write_archive(kit.projects, kit.pid, tmp_path / "a.zip", None, progress, lambda: len(seen) >= 3)
    assert found is None
    assert seen == [1, 2, 3]
    assert not (tmp_path / "a.zip").exists()
    assert not (tmp_path / ("a.zip" + PART_SUFFIX)).exists()


def broken(*_):
    raise OSError("disk")


def test_a_failure_removes_the_partial_archive(kit, tmp_path, monkeypatch):
    monkeypatch.setattr("continuous_learning.data.archive.writer.file_bytes", broken)
    with pytest.raises(OSError):
        write_archive(kit.projects, kit.pid, tmp_path / "a.zip")
    assert list(tmp_path.glob("a.zip*")) == []


def test_helpers(tmp_path):
    counter = Counter()
    counter.see("snapshots/s1.json", b"{}")
    counter.see("labels/x.json", b"not json")
    counter.see("models/m1/answers.json", b"{}")
    assert counter.counts == {"snapshots": 1, "labels": 0, "references": 0}
    no_progress(1, 2)
    assert never_cancelled() is False
    bad = tmp_path / "bad.json"
    bad.write_bytes(b"{")
    assert file_bytes(scrub.Scrubber(users=()), Planned("bad.json", bad, DATA)) is None
    lines = tmp_path / "a.jsonl"
    lines.write_bytes(b'{"p": "/home/x/y.png"}\n')
    assert file_bytes(scrub.Scrubber(users=()), Planned("a.jsonl", lines, DATA)) == b'{"p": "y.png"}\n'


def test_images_and_weights_go_in_when_asked_with_their_licences(kit, tmp_path):
    report = write_archive(
        kit.projects, kit.pid, tmp_path / "all.zip", ExportOptions(images=True, weights=True)
    )
    files = archived(tmp_path / "all.zip")
    manifest = json.loads(files[MANIFEST_NAME])
    assert manifest["content"] == {"images": True, "weights": True}
    records = kit.images.load(kit.pid)
    for image_id, record in records.items():
        stored = kit.images.original_path(image_id, record.extension)
        assert files[f"images/{image_id}{record.extension}"] == stored.read_bytes()
    head = kit.project_dir / "models" / "m1" / "head.npz"
    assert files["project/models/m1/head.npz"] == head.read_bytes()
    (entry,) = manifest["weights"]
    assert entry["version"] == 1 and entry["files"] == ["head.npz"] and entry["family"] == "cls-memory-dinov2"
    assert entry["licences"] and isinstance(entry["research_only"], bool)
    assert "weights" not in manifest["skipped"] and report.skipped.get(IMAGE_MISSING) is None
    listed = {item["path"]: item for item in manifest["files"]}
    assert all(
        ArchiveEntry.of(name, data).to_json() == listed[name]
        for name, data in files.items()
        if name in listed
    )
    assert not any("embeddings" in name or name.endswith(".npy") for name in files)


def test_an_image_the_store_lost_is_counted_and_the_export_goes_on(kit, tmp_path):
    image_id, record = next(iter(kit.images.load(kit.pid).items()))
    kit.images.original_path(image_id, record.extension).unlink()
    report = write_archive(kit.projects, kit.pid, tmp_path / "a.zip", ExportOptions(images=True))
    assert report.skipped[IMAGE_MISSING] == 1
    assert f"images/{image_id}{record.extension}" not in archived(tmp_path / "a.zip")
