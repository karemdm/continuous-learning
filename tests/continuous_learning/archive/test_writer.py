import errno
import json
import zipfile
from functools import partial
from pathlib import Path

import pytest
from tests.continuous_learning.archive.conftest import VIDEO_BYTES, VIDEO_ID

from continuous_learning.archive import scrub, writer
from continuous_learning.archive.contents import DATA, Planned
from continuous_learning.archive.manifest import ARCHIVE_FORMAT_VERSION, MANIFEST_NAME, ArchiveEntry
from continuous_learning.archive.media import IMAGE_MISSING
from continuous_learning.archive.scrub import user_names
from continuous_learning.archive.writer import (
    PART_SUFFIX,
    ArchiveOptions,
    ExportReport,
    file_bytes,
    never_cancelled,
    no_progress,
    write_archive,
)
from continuous_learning.core import threads
from continuous_learning.core.errors_archive import ArchiveExists
from continuous_learning.core.errors_projects import DiskFull

FAKE_USER = "ana-test-user"  # the conftest imports from a folder named after this user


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
    assert manifest["content"] == {"images": False, "weights": False, "videos": False}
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


def test_a_file_created_while_the_archive_is_written_is_never_overwritten(kit, tmp_path):
    target = tmp_path / "flowers.zip"

    def someone_else_writes(done, total, phase):
        if not target.exists():
            target.write_bytes(b"theirs")

    with pytest.raises(ArchiveExists):
        write_archive(kit.projects, kit.pid, target, None, someone_else_writes)
    assert target.read_bytes() == b"theirs"
    assert list(tmp_path.glob("*" + PART_SUFFIX)) == []


def test_export_report_json_is_a_copy():
    report = ExportReport({"images": 1}, 2, 3, {"cache": 1})
    report.to_json()["skipped"]["cache"] = 5
    assert report.skipped == {"cache": 1}


def test_a_cancel_leaves_nothing(kit, tmp_path):
    seen = []
    progress = lambda done, total, phase: seen.append(done)  # noqa: E731
    found = write_archive(kit.projects, kit.pid, tmp_path / "a.zip", None, progress, lambda: len(seen) >= 3)
    assert found is None
    assert seen == [1, 2, 3]
    assert not (tmp_path / "a.zip").exists()
    assert not (tmp_path / ("a.zip" + PART_SUFFIX)).exists()


def broken(*_):
    raise OSError("disk")


def test_a_failure_removes_the_partial_archive(kit, tmp_path, monkeypatch):
    monkeypatch.setattr("continuous_learning.archive.writer.file_bytes", broken)
    with pytest.raises(OSError):
        write_archive(kit.projects, kit.pid, tmp_path / "a.zip")
    assert list(tmp_path.glob("a.zip*")) == []


def disk_full(*_):
    raise OSError(errno.ENOSPC, "No space left on device")


def test_a_full_disk_is_said_and_removes_the_partial_archive(kit, tmp_path, monkeypatch):
    monkeypatch.setattr("continuous_learning.archive.writer.ArchiveWriter.put", disk_full)
    with pytest.raises(DiskFull):
        write_archive(kit.projects, kit.pid, tmp_path / "a.zip")
    assert list(tmp_path.glob("a.zip*")) == []


def test_the_default_progress_and_cancel_do_nothing():
    assert no_progress(1, 2, "images") is None
    assert never_cancelled() is False


def test_a_file_that_cannot_be_cleaned_is_left_out_and_json_lines_are_cleaned(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_bytes(b"{")
    assert file_bytes(scrub.Scrubber(users=()), Planned("bad.json", bad, DATA)) is None
    lines = tmp_path / "a.jsonl"
    lines.write_bytes(b'{"p": "/home/x/y.png"}\n')
    assert file_bytes(scrub.Scrubber(users=()), Planned("a.jsonl", lines, DATA)) == b'{"p": "y.png"}\n'


def test_images_and_weights_go_in_when_asked_with_their_licences(kit, tmp_path):
    report = write_archive(
        kit.projects, kit.pid, tmp_path / "all.zip", ArchiveOptions(images=True, weights=True)
    )
    files = archived(tmp_path / "all.zip")
    manifest = json.loads(files[MANIFEST_NAME])
    assert manifest["content"] == {"images": True, "weights": True, "videos": False}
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
    report = write_archive(kit.projects, kit.pid, tmp_path / "a.zip", ArchiveOptions(images=True))
    assert report.skipped[IMAGE_MISSING] == 1
    assert f"images/{image_id}{record.extension}" not in archived(tmp_path / "a.zip")


def save_at_first_file(path, data, done, total, phase):
    if done == 1:
        path.write_text(json.dumps(data), encoding="utf-8")


def test_labels_are_read_an_image_at_a_time_and_a_label_saved_meanwhile_goes_in(kit, tmp_path, monkeypatch):
    monkeypatch.setattr(writer, "HOLD_SECONDS", 0)
    monkeypatch.setattr(writer, "worker_count", lambda: 1)
    monkeypatch.setattr(writer, "AHEAD_PER_WORKER", 1)  # a window of one image
    holds = []
    real_lock = kit.projects.lock
    counted = lambda project_id: holds.append(project_id) or real_lock(project_id)  # noqa: E731
    monkeypatch.setattr(kit.projects, "lock", counted)
    labels = sorted((kit.project_dir / "labels").glob("*.json"))
    last = labels[-1]
    saved = {"label": "saved after the plan"}
    progress = partial(save_at_first_file, last, saved)  # the images are written after the whole project
    write_archive(kit.projects, kit.pid, tmp_path / "flowers.zip", progress=progress)
    assert len(holds) == 1 + len(labels)
    assert project_json(archived(tmp_path / "flowers.zip"), f"labels/{last.name}") == saved


def test_an_export_names_each_step_it_reports(kit, tmp_path):
    phases = []
    write_archive(
        kit.projects,
        kit.pid,
        tmp_path / "a.zip",
        ArchiveOptions(images=True),
        lambda done, total, phase: phases.append(phase),
    )
    assert list(dict.fromkeys(phases)) == ["project_files", "labels", "images"]


def unstamped(archive, name):
    """Give a member of an archive, the manifest without the time it was written.

    Args:
        archive: the open archive.
        name: the name of the member.

    Returns:
        The bytes of the member, or the manifest as a dict without its ``created`` stamp.
    """
    data = archive.read(name)
    if name != MANIFEST_NAME:
        return data
    return {key: value for key, value in json.loads(data).items() if key != "created"}


def test_many_threads_write_the_same_archive_as_one_and_a_cancel_stops_between_images(
    kit, tmp_path, monkeypatch
):
    write_archive(kit.projects, kit.pid, tmp_path / "one.zip")
    monkeypatch.setattr(threads, "worker_count", lambda: 4)
    write_archive(kit.projects, kit.pid, tmp_path / "many.zip")
    with zipfile.ZipFile(tmp_path / "one.zip") as one, zipfile.ZipFile(tmp_path / "many.zip") as many:
        assert one.namelist() == many.namelist()
        assert [n for n in one.namelist() if unstamped(one, n) != unstamped(many, n)] == []
    seen = []
    progress = lambda done, total, phase: seen.append(phase)  # noqa: E731
    found = write_archive(
        kit.projects, kit.pid, tmp_path / "c.zip", None, progress, lambda: seen.count("labels") >= 2
    )
    assert found is None
    assert seen.count("labels") == 2


def test_what_was_read_of_a_video_always_goes_and_the_video_only_when_asked(video_kit, tmp_path):
    report = write_archive(video_kit.projects, video_kit.pid, tmp_path / "a.zip")
    files = archived(tmp_path / "a.zip")
    about = project_json(files, f"videos/{VIDEO_ID}.json")
    assert about["source"] == "clip.mp4" and about["file"] == f"{VIDEO_ID}.mp4"
    assert f"project/videos/{VIDEO_ID}.mp4" not in files
    assert report.skipped.get("videos") == 1 and "unknown" not in report.skipped
    assert json.loads(files[MANIFEST_NAME])["content"]["videos"] is False
    frames = [entry for entry in project_json(files, "images.json")["images"].values() if "video" in entry]
    assert [entry["group"] for entry in frames] == [f"video:{VIDEO_ID}"] * 2
    report = write_archive(video_kit.projects, video_kit.pid, tmp_path / "b.zip", ArchiveOptions(videos=True))
    files = archived(tmp_path / "b.zip")
    assert files[f"project/videos/{VIDEO_ID}.mp4"] == VIDEO_BYTES and "videos" not in report.skipped
    manifest = json.loads(files[MANIFEST_NAME])
    assert manifest["content"]["videos"] is True
    assert f"project/videos/{VIDEO_ID}.mp4" in {item["path"] for item in manifest["files"]}
