"""Tests of media.image_ingest."""

import errno
import io
import json
import os
import shutil

import numpy as np
import pytest
from PIL import Image
from tests.continuous_learning.data.media.conftest import codes, import_files, index_file, names, write_mask

from continuous_learning.core import threads
from continuous_learning.core.errors_data import ImageRefused
from continuous_learning.core.errors_projects import DiskFull, ProjectBusy, ProjectNotFound
from continuous_learning.data.media import image_ingest, thumbnails
from continuous_learning.data.media.image_collect import collect
from continuous_learning.data.media.images import Images


def test_index_file_has_format_version_and_import_order(store, projects, pid, src, make_image):
    make_image(src / "b.png", seed=2)
    make_image(src / "a.png", seed=1)
    import_files(store, pid, src)
    data = index_file(projects, pid)
    assert data["format_version"] == 1
    assert [entry["name"] for entry in data["images"].values()] == [
        "a.png",
        "b.png",
    ]  # folder order is stable
    assert set(next(iter(data["images"].values()))) == {
        "name",
        "aliases",
        "ext",
        "source",
        "bytes",
        "w",
        "h",
        "added",
        "group",
    }


def test_uppercase_extension_is_accepted(store, pid, src, make_image):
    make_image(src / "PHOTO.JPG", seed=1)
    make_image(src / "Scan.TIFF", seed=2)
    report = import_files(store, pid, src)
    assert sorted(names(report.added)) == ["PHOTO.JPG", "Scan.TIFF"]


def test_importing_the_same_folder_again_adds_nothing(store, projects, pid, src, make_image):
    for n in range(3):
        make_image(src / f"{n}.png", seed=n)
    import_files(store, pid, src)
    before = index_file(projects, pid)
    again = import_files(store, pid, src)
    assert again.added == [] and len(again.duplicates) == 3
    assert [d.alias for d in again.duplicates] == [False, False, False]  # same names: no new alias
    assert index_file(projects, pid) == before


def test_a_listed_image_whose_file_the_store_lost_is_restored_not_a_duplicate(
    store, projects, pid, src, make_image
):
    for n in range(2):
        make_image(src / f"{n}.png", seed=n)
    import_files(store, pid, src)
    records = store.load(pid)
    lost = next(iter(records.values()))
    store.original_path(lost.id, lost.extension).unlink()
    store.thumb_path(lost.id).unlink()
    again = import_files(store, pid, src)
    assert [item.id for item in again.restored] == [lost.id] and len(again.duplicates) == 1
    assert again.added == [] and store.original_path(lost.id, lost.extension).is_file()
    assert store.thumbnail_of(lost.id).is_file() and store.load(pid)[lost.id] == lost  # labels and task kept
    assert import_files(store, pid, src).restored == []  # back in the store: a duplicate from now on


def test_a_restored_image_without_a_folder_takes_the_one_of_the_file(store, projects, pid, src, make_image):
    make_image(src / "a.png", seed=1)
    import_files(store, pid, src)
    data = index_file(projects, pid)
    ((image_id, entry),) = data["images"].items()
    entry["source"] = "a.png"  # an archive keeps the name only
    (projects.path_of(pid) / "images.json").write_text(json.dumps(data), encoding="utf-8")
    store.original_path(image_id, entry["ext"]).unlink()
    import_files(store, pid, src / "a.png")
    assert store.load(pid)[image_id].source == str(src / "a.png")


def test_a_kept_mask_whose_file_the_store_lost_comes_back(store, projects, pid, src, make_image):
    make_image(src / "a.jpg", seed=1)
    write_mask(src / "a.png")
    import_files(store, pid, src)
    (mask,) = next(iter(store.load(pid).values())).masks
    store.mask_path(mask.id, mask.ext).unlink()
    again = import_files(store, pid, src)
    assert again.masks == 1 and store.mask_path(mask.id, mask.ext).is_file()


def test_same_bytes_with_another_name_in_a_later_import_is_an_alias(store, pid, src, tmp_path, make_image):
    make_image(src / "a.jpg", seed=3)
    import_files(store, pid, src)
    other = tmp_path / "other"
    other.mkdir()
    (other / "renamed.jpg").write_bytes((src / "a.jpg").read_bytes())
    (other / "renamed2.jpg").write_bytes((src / "a.jpg").read_bytes())
    report = import_files(store, pid, other)
    assert [(d.name, d.alias) for d in report.duplicates] == [("renamed.jpg", True), ("renamed2.jpg", True)]
    assert [d.path for d in report.duplicates] == [
        "renamed.jpg",
        "renamed2.jpg",
    ]  # by their path in the import
    assert next(iter(store.load(pid).values())).aliases == ("renamed.jpg", "renamed2.jpg")
    assert import_files(store, pid, other).duplicates[0].alias is False  # the name is known now


def test_refused_image_leaves_nothing_in_the_store(store, workspace, pid, src):
    (src / "text.png").write_text("nope", encoding="utf-8")
    import_files(store, pid, src)
    assert [p for p in (workspace.root / "store").rglob("*") if p.is_file()] == []


def test_file_given_directly_with_another_type_is_refused_but_a_folder_skips_it(store, pid, src, make_image):
    make_image(src / "a.jpg")
    (src / "notes.txt").write_text("hi", encoding="utf-8")
    (src / "._a.jpg").write_bytes(b"resource fork")
    direct = import_files(store, pid, src / "notes.txt")
    assert codes(direct) == {"notes.txt": "unsupported_type"}
    folder = import_files(store, pid, src)
    assert folder.ignored == 1 and folder.refused == [] and names(folder.added) == ["a.jpg"]


def test_missing_file_is_unreadable(store, pid, src):
    report = import_files(store, pid, src / "gone.jpg")
    assert codes(report) == {"gone.jpg": "unreadable_file"}


def test_huge_image_is_refused_with_a_reason_when_over_the_limit(store, pid, src, make_image, monkeypatch):
    make_image(src / "ok.png", seed=1, size=(20, 20))
    make_image(src / "big.png", seed=2, size=(60, 60))
    monkeypatch.setattr(thumbnails, "MAX_PIXELS", 1000)
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1000)
    report = import_files(store, pid, src)
    assert names(report.added) == ["ok.png"]
    assert codes(report) == {"big.png": "image_too_large"}


def test_progress_reports_before_and_after_each_file(store, pid, src, make_image):
    for n in range(3):
        make_image(src / f"{n}.png", seed=n)
    (src / "bad.png").write_text("x", encoding="utf-8")
    calls = []
    import_files(store, pid, src, progress=lambda done, total: calls.append((done, total)))
    assert calls == [(0, 4), (1, 4), (2, 4), (3, 4), (4, 4)]


def test_finished_hook_is_not_called_when_the_import_fails(
    store, projects, pid, src, make_image, monkeypatch
):
    make_image(src / "a.png", seed=1)
    calls = []

    def broken(path, thumb=None, screen=None):
        raise DiskFull(path)

    monkeypatch.setattr(image_ingest, "read_image", broken)
    with pytest.raises(DiskFull):
        import_files(store, pid, src, finished=calls.append)
    assert calls == [] and projects.busy_reason(pid) is None


def test_empty_import_reports_zero_total(store, pid):
    calls = []
    report = store.ingest(pid, [], progress=lambda done, total: calls.append((done, total)))
    assert calls == [(0, 0)] and report.added == []


def test_a_failure_in_the_middle_keeps_what_was_done_and_clears_busy(
    store, projects, pid, src, make_image, monkeypatch
):
    monkeypatch.setattr(threads, "MAX_WORKERS", 1)  # one thread: the third call is the third file
    for n in range(4):
        make_image(src / f"{n}.png", seed=n)
    real = image_ingest.read_image
    calls = []

    def read(path, thumb=None, screen=None):
        calls.append(path)
        if len(calls) == 3:
            raise DiskFull(path)
        return real(path, thumb)

    monkeypatch.setattr(image_ingest, "read_image", read)
    with pytest.raises(DiskFull):
        import_files(store, pid, src)
    assert len(index_file(projects, pid)["images"]) == 2
    assert projects.busy_reason(pid) is None
    assert [p for p in (projects.workspace.root / "store").rglob("*.tmp")] == []


def test_project_is_busy_during_an_import_and_free_after(store, projects, pid, src, make_image):
    make_image(src / "a.png")
    reasons = []

    def watch(done, total):
        reasons.append(projects.busy_reason(pid))
        with pytest.raises(ProjectBusy):
            projects.delete(pid)
        with pytest.raises(ProjectBusy):
            store.ingest(pid, [])  # no second import into the same project
        with pytest.raises(ProjectBusy):
            store.remove(pid, ["0" * 16])

    import_files(store, pid, src, progress=watch)
    assert set(reasons) == {"import"}
    assert projects.busy_reason(pid) is None
    projects.delete(pid)


def test_ingest_into_a_missing_project(store, src):
    with pytest.raises(ProjectNotFound):
        store.ingest("p9999", [])


def test_changed_file_during_copy_is_refused(store, pid, src, make_image, monkeypatch):
    make_image(src / "a.png", seed=1)
    monkeypatch.setattr(image_ingest, "hash_file", lambda path: "f" * 16)
    report = import_files(store, pid, src)
    assert codes(report) == {"a.png": "unreadable_file"}


def test_unreadable_source_while_copying_is_refused(store, pid, src, make_image, monkeypatch):
    make_image(src / "a.png", seed=1)
    monkeypatch.setattr(os, "fsync", lambda fd: (_ for _ in ()).throw(OSError(errno.EIO, "io")))
    assert codes(import_files(store, pid, src)) == {"a.png": "unreadable_file"}


def test_a_source_gone_before_the_copy_is_refused_and_leaves_no_temporary_file(store, workspace, src):
    with pytest.raises(ImageRefused) as refused:
        store._copy(src / "gone.png", "aa11bb22cc33dd44")
    assert refused.value.code == "unreadable_file"
    assert list((workspace.root / "store").rglob("*.tmp")) == []


def test_full_disk_while_copying_raises_disk_full(store, projects, pid, src, make_image, monkeypatch):
    make_image(src / "a.png", seed=1)
    monkeypatch.setattr(os, "fsync", lambda fd: (_ for _ in ()).throw(OSError(errno.ENOSPC, "full")))
    with pytest.raises(DiskFull):
        import_files(store, pid, src)
    assert projects.busy_reason(pid) is None
    assert [p for p in (projects.workspace.root / "store").rglob("*.tmp")] == []


def upload_files(store, project_id, uploads):
    """Spool the streams as the upload route does, import them and remove the spool folder."""
    spooled = store.spool_uploads(project_id, uploads)
    try:
        return store.ingest(project_id, spooled.candidates)
    finally:
        shutil.rmtree(spooled.folder, ignore_errors=True)


def test_uploads_are_spooled_imported_and_cleaned(store, workspace, pid, make_image, tmp_path):
    first = make_image(tmp_path / "x.jpg", seed=1).read_bytes()
    second = make_image(tmp_path / "y.png", seed=2).read_bytes()
    report = upload_files(
        store,
        pid,
        [
            ("C:\\Users\\me\\Pictures\\Holiday.JPG", io.BytesIO(first)),
            ("../../etc/shot.png", io.BytesIO(second)),
            ("copy.jpg", io.BytesIO(first)),
            ("notes", io.BytesIO(b"text")),
            ("", io.BytesIO(b"")),
        ],
    )
    assert names(report.added) == ["Holiday.JPG", "shot.png"]
    assert [(d.name, d.alias) for d in report.duplicates] == [("copy.jpg", True)]
    assert codes(report) == {"notes": "unsupported_type", "image": "unsupported_type"}
    records = list(store.load(pid).values())
    assert records[0].source == "Holiday.JPG" and records[0].group.startswith("upload-")
    assert list((workspace.root / "tmp").iterdir()) == []


def test_upload_that_cannot_be_written_raises_disk_full(store, pid, make_image, tmp_path, monkeypatch):
    data = make_image(tmp_path / "x.jpg").read_bytes()

    def full(source, target, size):
        raise OSError(errno.ENOSPC, "full")

    monkeypatch.setattr(shutil, "copyfileobj", full)
    with pytest.raises(DiskFull):
        upload_files(store, pid, [("a.jpg", io.BytesIO(data))])


def test_upload_with_another_write_failure_passes_it_on(store, pid, make_image, tmp_path, monkeypatch):
    data = make_image(tmp_path / "x.jpg").read_bytes()

    def broken(source, target, size):
        raise OSError(errno.EIO, "io")

    monkeypatch.setattr(shutil, "copyfileobj", broken)
    with pytest.raises(OSError, match="io"):
        upload_files(store, pid, [("a.jpg", io.BytesIO(data))])


def test_upload_into_a_missing_project(store):
    with pytest.raises(ProjectNotFound):
        upload_files(store, "p9999", [])


def test_spooled_uploads_stay_on_disk_until_the_caller_removes_them(
    store, workspace, pid, make_image, tmp_path
):
    data = make_image(tmp_path / "x.jpg", seed=1).read_bytes()
    spooled = store.spool_uploads(pid, [("dir/Holiday.JPG", io.BytesIO(data))])
    assert (
        names(spooled.candidates) == ["Holiday.JPG"] and spooled.candidates[0].path.parent == spooled.folder
    )
    assert spooled.folder.parent == workspace.root / "tmp" and spooled.candidates[0].path.is_file()
    report = store.ingest(pid, spooled.candidates)  # the request is over; the job imports later
    assert names(report.added) == ["Holiday.JPG"]
    assert spooled.folder.is_dir()


def test_spooling_into_a_missing_project_or_a_full_disk_leaves_nothing(store, workspace, pid, monkeypatch):
    with pytest.raises(ProjectNotFound):
        store.spool_uploads("p9999", [])

    def full(source, target, size):
        raise OSError(errno.ENOSPC, "full")

    monkeypatch.setattr(shutil, "copyfileobj", full)
    with pytest.raises(DiskFull):
        store.spool_uploads(pid, [("a.jpg", io.BytesIO(b"x"))])
    assert list((workspace.root / "tmp").iterdir()) == []


def test_clear_uploads_removes_what_a_stopped_run_left(store, workspace, pid):
    store.spool_uploads(pid, [("a.jpg", io.BytesIO(b"x"))])
    assert any((workspace.root / "tmp").iterdir())
    store.clear_uploads()
    assert not (workspace.root / "tmp").exists()
    store.clear_uploads()  # nothing to remove is fine


def test_an_image_without_masks_has_no_masks_key_in_the_index(store, projects, pid, src, make_image):
    import_files(store, pid, make_image(src / "a.jpg"))
    assert all("masks" not in entry for entry in index_file(projects, pid)["images"].values())


def test_a_mask_of_another_size_is_imported_as_an_image_and_counted(store, pid, src, make_image):
    make_image(src / "a.jpg", seed=1)
    write_mask(src / "a.png", size=(32, 24))
    report = import_files(store, pid, src)
    assert (names(report.added), report.masks, report.masks_unsure) == (["a.jpg", "a.png"], 0, 1)


def test_a_real_second_image_with_the_same_name_stays_an_image(store, pid, src, make_image):
    make_image(src / "a.jpg", seed=1)
    noise = np.random.default_rng(3).integers(0, 256, (48, 64, 3), dtype=np.uint8)
    Image.fromarray(noise).save(src / "a.png")  # same size and name, but a photograph: many values
    report = import_files(store, pid, src)
    assert (names(report.added), report.masks, report.masks_unsure) == (["a.jpg", "a.png"], 0, 1)


def test_suffix_names_and_masks_folders_are_recognised(store, pid, src, make_image):
    make_image(src / "flat" / "a.jpg", seed=1)
    write_mask(src / "flat" / "a_mask.png")
    make_image(src / "flat" / "b.jpg", seed=2)
    write_mask(src / "flat" / "b-gt.png")
    make_image(src / "set" / "images" / "c.jpg", seed=3)
    write_mask(src / "set" / "masks" / "c.png")
    report = import_files(store, pid, src)
    assert (names(report.added), report.masks, report.masks_unsure) == (["a.jpg", "b.jpg", "c.jpg"], 3, 0)


def test_black_masks_are_not_duplicates_of_images(store, pid, src, make_image):
    for number in range(3):
        make_image(src / f"p{number}.jpg", seed=number)
        write_mask(src / f"p{number}.png", values=(0,))
    report = import_files(store, pid, src)
    assert (len(report.added), len(report.duplicates), report.masks) == (3, 0, 3)


def test_importing_the_same_folder_again_keeps_the_masks_without_changing_the_index(
    store, projects, pid, src, make_image
):
    make_image(src / "a.jpg", seed=1)
    write_mask(src / "a.png")
    import_files(store, pid, src)
    before = (projects.path_of(pid) / "images.json").read_bytes()
    again = import_files(store, pid, src)
    assert (len(again.added), len(again.duplicates), again.masks) == (0, 1, 1)
    assert (projects.path_of(pid) / "images.json").read_bytes() == before


def test_detection_can_be_turned_off(store, pid, src, make_image):
    make_image(src / "a.jpg", seed=1)
    write_mask(src / "a.png")
    report = import_files(store, pid, src, detect_masks=False)
    assert (names(report.added), report.masks, report.masks_unsure) == (["a.jpg", "a.png"], 0, 0)


def test_a_mask_that_matches_two_images_is_imported_as_an_image_and_counted(store, pid, src, make_image):
    make_image(src / "a.jpg", seed=1)
    make_image(src / "a.webp", seed=2)
    write_mask(src / "a.png")
    report = import_files(store, pid, src)
    assert (len(report.added), report.masks, report.masks_unsure) == (3, 0, 1)


def test_a_mask_whose_image_is_refused_is_imported_as_an_image(store, pid, src):
    (src / "a.jpg").write_bytes(b"not an image")
    write_mask(src / "a.png")
    report = import_files(store, pid, src)
    assert (names(report.added), codes(report), report.masks, report.masks_unsure) == (
        ["a.png"],
        {"a.jpg": "not_an_image"},
        0,
        1,
    )


def test_an_unreadable_mask_is_imported_as_an_image_and_refused_there(store, pid, src, make_image):
    make_image(src / "a.jpg", seed=1)
    (src / "a.png").write_bytes(b"")
    report = import_files(store, pid, src)
    assert (names(report.added), codes(report), report.masks_unsure) == (
        ["a.jpg"],
        {"a.png": "empty_file"},
        1,
    )


def test_a_mask_that_cannot_be_copied_is_imported_as_an_image(store, pid, src, make_image, monkeypatch):
    make_image(src / "a.jpg", seed=1)
    write_mask(src / "a.png")
    original = Images._copy

    def copy(self, source, image_id, folder=None):
        if folder is not None:
            raise ImageRefused("unreadable_file")
        return original(self, source, image_id, folder)

    monkeypatch.setattr(Images, "_copy", copy)
    report = import_files(store, pid, src)
    assert (report.masks, report.masks_unsure) == (0, 1)


def test_progress_counts_the_images_not_the_masks(store, pid, src, make_image):
    for number in range(3):
        make_image(src / f"p{number}.jpg", seed=number)
        write_mask(src / f"p{number}.png")
    calls = []
    report = import_files(store, pid, src, progress=lambda done, total: calls.append((done, total)))
    assert (report.masks, len(report.added)) == (3, 3)
    assert calls[0] == (0, 3) and calls[-1] == (3, 3)
    assert all(total == 3 for _, total in calls)


def test_uploads_pair_a_mask_sent_in_the_same_call(store, pid, make_image, tmp_path):
    photo = make_image(tmp_path / "a.jpg", seed=1)
    mask = write_mask(tmp_path / "a.png")
    streams = [("a.jpg", io.BytesIO(photo.read_bytes())), ("a.png", io.BytesIO(mask.read_bytes()))]
    report = upload_files(store, pid, streams)
    assert (names(report.added), report.masks) == (["a.jpg"], 1)
    (record,) = store.load(pid).values()
    assert record.masks[0].source == "a.png"


def test_the_report_tells_the_image_of_each_file_by_position(store, pid, src, make_image):
    make_image(src / "a.jpg", seed=1)
    make_image(src / "b.jpg", seed=2)
    (src / "c.jpg").write_bytes((src / "a.jpg").read_bytes())
    (src / "bad.jpg").write_bytes(b"nope")
    found = collect([src])
    report = store.ingest(pid, found.candidates)
    names = [item.name for item in found.candidates]
    by_name = {names[position]: image for position, image in report.resolved.items()}
    ids = {record.name: key for key, record in store.load(pid).items()}
    assert by_name == {"a.jpg": ids["a.jpg"], "b.jpg": ids["b.jpg"], "c.jpg": ids["a.jpg"]}


def test_a_mask_imported_as_an_image_is_resolved_and_a_kept_mask_is_not(store, pid, src, make_image):
    make_image(src / "a.jpg", seed=1)
    write_mask(src / "a.png")
    make_image(src / "b.jpg", seed=2, size=(10, 10))
    write_mask(src / "b.png")  # not the size of b.jpg: becomes an image
    found = collect([src])
    report = store.ingest(pid, found.candidates)
    names = {found.candidates[position].name for position in report.resolved}
    assert names == {"a.jpg", "b.jpg", "b.png"} and report.masks == 1 and report.masks_unsure == 1


def test_spooled_uploads_pair_masks_by_their_relative_paths(store, pid, make_image, tmp_path):
    data = make_image(tmp_path / "x.jpg", seed=1).read_bytes()
    spooled = store.spool_uploads(
        pid,
        [("a.jpg", io.BytesIO(data)), ("a.png", io.BytesIO(b"x")), ("b.jpg", io.BytesIO(data))],
        ["set/images/a.jpg", "set/masks/a.png"],
    )
    assert [item.folder for item in spooled.candidates] == ["set/images", "set/masks", ""]
    assert names(spooled.candidates) == ["a.jpg", "a.png", "b.jpg"]


def test_the_threads_keep_the_order_of_the_files_and_store_repeated_bytes_once(store, pid, src, make_image):
    for n in range(12):
        make_image(src / f"{n:02d}.png", seed=n)
    for n in range(3):
        shutil.copy(src / "00.png", src / f"copy{n}.png")
    report = import_files(store, pid, src)
    assert names(report.added) == [f"{n:02d}.png" for n in range(12)]
    assert sorted(item.name for item in report.duplicates) == ["copy0.png", "copy1.png", "copy2.png"]
    assert {item.id for item in report.duplicates} == {report.added[0].id}
    assert list(store.store.rglob("*.tmp")) == []
