import errno
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from continuous_learning.core.errors import (
    DamagedFile,
    DiskFull,
    FolderNotFound,
    FolderNotReadable,
    ImageNotFound,
    ImageRefused,
    ProjectBusy,
    ProjectNotFound,
)
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media import images, thumbnails
from continuous_learning.data.media.images import Candidate, Images, check_folder, collect, hash_file
from continuous_learning.projects.projects import Projects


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
def src(tmp_path):
    folder = tmp_path / "src"
    folder.mkdir()
    return folder


def names(items):
    return [item.name for item in items]


def codes(report):
    return {item.name: item.code for item in report.refused}


def import_files(store, pid, *paths, **kwargs):
    found = collect(list(paths))
    return store.ingest(pid, found.candidates, ignored=found.ignored, **kwargs)


def index_file(projects, pid):
    return json.loads((projects.path_of(pid) / "images.json").read_text(encoding="utf-8"))


def test_each_format_is_added_with_hash_id_size_and_files(store, projects, pid, src, make_image):
    paths = [
        make_image(src / name, seed=n, size=(80, 60))
        for n, name in enumerate(["a.jpg", "b.png", "c.webp", "d.tif", "e.bmp", "f.jpeg", "g.tiff"])
    ]
    report = import_files(store, pid, src)
    assert len(report.added) == 7
    assert (report.duplicates, report.refused, report.ignored, report.cancelled) == ([], [], 0, False)
    records = store.load(pid)
    for path in paths:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        record = records[digest]
        assert (record.name, record.bytes, record.width, record.height) == (
            path.name,
            path.stat().st_size,
            80,
            60,
        )
        assert record.source == str(path) and record.group == str(src) and record.aliases == ()
        assert store.original_path(digest, record.extension).is_file()
        assert store.thumb_path(digest).is_file()
    assert records[next(iter(records))].extension == ".jpg"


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


def test_original_is_stored_once_per_workspace_by_content(store, projects, workspace, pid, src, make_image):
    other = projects.create("Other").id
    make_image(src / "a.jpg", seed=5)
    import_files(store, pid, src)
    import_files(store, other, src)
    stored = [path for path in (workspace.root / "store").rglob("*") if path.is_file()]
    assert len(stored) == 1 and stored[0].parent.name == stored[0].stem[:2]
    assert list(store.load(pid)) == list(store.load(other))


def test_real_extension_is_kept_for_a_disguised_file(store, pid, src, make_image):
    png = make_image(src / "x.png")
    png.rename(src / "photo.jpg")
    import_files(store, pid, src)
    assert next(iter(store.load(pid).values())).extension == ".png"


def test_uppercase_extension_is_accepted(store, pid, src, make_image):
    make_image(src / "PHOTO.JPG", seed=1)
    make_image(src / "Scan.TIFF", seed=2)
    report = import_files(store, pid, src)
    assert sorted(names(report.added)) == ["PHOTO.JPG", "Scan.TIFF"]


def test_exif_rotation_is_applied_to_the_dimensions(store, pid, src, make_image):
    make_image(src / "r.jpg", size=(100, 40), orientation=6)
    import_files(store, pid, src)
    record = next(iter(store.load(pid).values()))
    assert (record.width, record.height) == (40, 100)


def test_same_bytes_twice_in_one_import_is_an_alias(store, pid, src, make_image):
    make_image(src / "a.jpg", seed=3)
    (src / "copy of a.jpg").write_bytes((src / "a.jpg").read_bytes())
    report = import_files(store, pid, src)
    assert names(report.added) == ["a.jpg"]
    assert [(d.name, d.alias) for d in report.duplicates] == [("copy of a.jpg", True)]
    record = next(iter(store.load(pid).values()))
    assert record.name == "a.jpg" and record.aliases == ("copy of a.jpg",)
    assert len(store.load(pid)) == 1


def test_importing_the_same_folder_again_adds_nothing(store, projects, pid, src, make_image):
    for n in range(3):
        make_image(src / f"{n}.png", seed=n)
    import_files(store, pid, src)
    before = index_file(projects, pid)
    again = import_files(store, pid, src)
    assert again.added == [] and len(again.duplicates) == 3
    assert [d.alias for d in again.duplicates] == [False, False, False]  # same names: no new alias
    assert index_file(projects, pid) == before


def test_same_bytes_with_another_name_in_a_later_import_is_an_alias(store, pid, src, tmp_path, make_image):
    make_image(src / "a.jpg", seed=3)
    import_files(store, pid, src)
    other = tmp_path / "other"
    other.mkdir()
    (other / "renamed.jpg").write_bytes((src / "a.jpg").read_bytes())
    (other / "renamed2.jpg").write_bytes((src / "a.jpg").read_bytes())
    report = import_files(store, pid, other)
    assert [(d.name, d.alias) for d in report.duplicates] == [("renamed.jpg", True), ("renamed2.jpg", True)]
    assert next(iter(store.load(pid).values())).aliases == ("renamed.jpg", "renamed2.jpg")
    assert import_files(store, pid, other).duplicates[0].alias is False  # the name is known now


def test_refused_files_are_reported_with_a_reason_and_the_rest_is_imported(store, pid, src, make_image):
    make_image(src / "good.jpg", seed=1)
    (src / "empty.jpg").write_bytes(b"")
    (src / "text.jpg").write_text("not a picture at all", encoding="utf-8")
    big = make_image(src / "cut.jpg", seed=2, size=(400, 300))
    big.write_bytes(big.read_bytes()[:-400])
    png = make_image(src / "cut.png", seed=3, size=(300, 300))
    png.write_bytes(png.read_bytes()[:-120])
    report = import_files(store, pid, src)
    assert names(report.added) == ["good.jpg"]
    assert codes(report) == {
        "empty.jpg": "empty_file",
        "text.jpg": "not_an_image",
        "cut.jpg": "truncated_image",
        "cut.png": "truncated_image",
    }
    assert len(store.load(pid)) == 1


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


def test_nested_folders_unicode_and_spaces(store, pid, src, make_image):
    make_image(src / "férias 2024" / "praia ☀" / "foto número 1.jpg", seed=1)
    make_image(src / "a b" / "c.png", seed=2)
    make_image(src / ".hidden" / "skip.png", seed=3)
    report = import_files(store, pid, src)
    assert sorted(names(report.added)) == ["c.png", "foto número 1.jpg"]
    groups = {record.name: record.group for record in store.load(pid).values()}
    assert groups["foto número 1.jpg"] == str(src / "férias 2024" / "praia ☀")
    assert groups["c.png"] == str(src / "a b")


def test_collect_is_sorted_and_counts_other_files(src, make_image):
    make_image(src / "b.png", seed=1)
    make_image(src / "a.png", seed=2)
    make_image(src / "sub" / "c.png", seed=3)
    (src / "x.txt").write_text("x", encoding="utf-8")
    found = collect([src])
    assert [c.name for c in found.candidates] == ["a.png", "b.png", "c.png"]
    assert found.ignored == 1


def test_collect_of_a_single_file_uses_its_folder_as_group(src, make_image):
    path = make_image(src / "a.png")
    assert collect([path]).candidates == [Candidate(path, "a.png", str(src))]


def test_huge_image_is_refused_with_a_reason_when_over_the_limit(store, pid, src, make_image, monkeypatch):
    make_image(src / "ok.png", seed=1, size=(20, 20))
    make_image(src / "big.png", seed=2, size=(60, 60))
    monkeypatch.setattr(thumbnails, "MAX_PIXELS", 1000)
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1000)
    report = import_files(store, pid, src)
    assert names(report.added) == ["ok.png"]
    assert codes(report) == {"big.png": "image_too_large"}


def test_big_picture_under_the_limit_is_accepted_and_thumbnail_is_small(store, pid, src):
    Image.new("RGB", (4000, 3000), (30, 60, 90)).save(src / "big.jpg")
    report = import_files(store, pid, src)
    assert report.refused == [] and len(report.added) == 1
    record = next(iter(store.load(pid).values()))
    assert (record.width, record.height) == (4000, 3000)
    with Image.open(store.thumb_path(record.id)) as thumb:
        assert max(thumb.size) == 256


def test_progress_reports_before_and_after_each_file(store, pid, src, make_image):
    for n in range(3):
        make_image(src / f"{n}.png", seed=n)
    (src / "bad.png").write_text("x", encoding="utf-8")
    calls = []
    import_files(store, pid, src, progress=lambda done, total: calls.append((done, total)))
    assert calls == [(0, 4), (1, 4), (2, 4), (3, 4), (4, 4)]


def test_finished_hook_gets_the_report_while_the_project_is_still_busy(store, projects, pid, src, make_image):
    for n in range(2):
        make_image(src / f"{n}.png", seed=n)
    seen = []

    def finished(report):
        seen.append((len(report.added), projects.busy_reason(pid), len(store.load(pid))))

    import_files(store, pid, src, finished=finished)
    assert seen == [(2, "import", 2)]  # the images are in the index; the project is not free yet
    assert projects.busy_reason(pid) is None


def test_finished_hook_is_not_called_when_the_import_fails(
    store, projects, pid, src, make_image, monkeypatch
):
    make_image(src / "a.png", seed=1)
    calls = []

    def broken(path, thumb=None):
        raise DiskFull(path)

    monkeypatch.setattr(images, "read_image", broken)
    with pytest.raises(DiskFull):
        import_files(store, pid, src, finished=calls.append)
    assert calls == [] and projects.busy_reason(pid) is None


def test_empty_import_reports_zero_total(store, pid):
    calls = []
    report = store.ingest(pid, [], progress=lambda done, total: calls.append((done, total)))
    assert calls == [(0, 0)] and report.added == []


def test_cancel_stops_between_files_and_the_index_is_consistent(store, projects, pid, src, make_image):
    for n in range(6):
        make_image(src / f"{n}.png", seed=n)
    seen = []

    def stop_after_three():
        return len(seen) >= 4  # the first call is the one before any file

    report = import_files(
        store, pid, src, progress=lambda done, total: seen.append(done), cancelled=stop_after_three
    )
    assert report.cancelled is True and len(report.added) == 3
    data = index_file(projects, pid)
    assert len(data["images"]) == 3
    for image_id, entry in data["images"].items():
        assert store.original_path(image_id, entry["ext"]).is_file() and store.thumb_path(image_id).is_file()
    assert projects.busy_reason(pid) is None
    rest = import_files(store, pid, src)  # a later run finishes the job
    assert len(rest.added) == 3 and len(rest.duplicates) == 3


def test_index_is_written_in_batches_and_always_at_the_end(
    store, projects, pid, src, make_image, monkeypatch
):
    monkeypatch.setattr(images, "BATCH", 2)
    for n in range(5):
        make_image(src / f"{n}.png", seed=n)
    writes = []
    real = store._write
    monkeypatch.setattr(
        store, "_write", lambda project, records: (writes.append(len(records)), real(project, records))
    )
    import_files(store, pid, src)
    assert writes == [2, 4, 5]


def test_a_failure_in_the_middle_keeps_what_was_done_and_clears_busy(
    store, projects, pid, src, make_image, monkeypatch
):
    for n in range(4):
        make_image(src / f"{n}.png", seed=n)
    real = images.read_image
    calls = []

    def read(path, thumb=None):
        calls.append(path)
        if len(calls) == 3:
            raise DiskFull(path)
        return real(path, thumb)

    monkeypatch.setattr(images, "read_image", read)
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


def test_two_projects_can_import_at_the_same_time(store, projects, pid, src, make_image):
    other = projects.create("Other").id
    make_image(src / "a.png")

    def nested(done, total):
        if done == 0 and not nested.ran:
            nested.ran = True
            assert len(import_files(store, other, src).added) == 1

    nested.ran = False
    import_files(store, pid, src, progress=nested)
    assert nested.ran and len(store.load(other)) == 1


def test_changed_file_during_copy_is_refused(store, pid, src, make_image, monkeypatch):
    make_image(src / "a.png", seed=1)
    monkeypatch.setattr(images, "hash_file", lambda path: "f" * 16)
    report = import_files(store, pid, src)
    assert codes(report) == {"a.png": "unreadable_file"}


def test_unreadable_source_while_copying_is_refused(store, pid, src, make_image, monkeypatch):
    make_image(src / "a.png", seed=1)
    monkeypatch.setattr(images.os, "fsync", lambda fd: (_ for _ in ()).throw(OSError(errno.EIO, "io")))
    assert codes(import_files(store, pid, src)) == {"a.png": "unreadable_file"}


def test_full_disk_while_copying_raises_disk_full(store, projects, pid, src, make_image, monkeypatch):
    make_image(src / "a.png", seed=1)
    monkeypatch.setattr(images.os, "fsync", lambda fd: (_ for _ in ()).throw(OSError(errno.ENOSPC, "full")))
    with pytest.raises(DiskFull):
        import_files(store, pid, src)
    assert projects.busy_reason(pid) is None
    assert [p for p in (projects.workspace.root / "store").rglob("*.tmp")] == []


def test_hash_reads_in_chunks_and_matches_sha256(tmp_path, monkeypatch):
    monkeypatch.setattr(images, "CHUNK", 7)
    path = tmp_path / "big.bin"
    path.write_bytes(bytes(range(256)) * 20)
    assert hash_file(path) == hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def test_existing_original_with_missing_thumbnail_makes_the_thumbnail_again(
    store, projects, pid, src, make_image
):
    other = projects.create("Other").id
    make_image(src / "a.png", seed=4)
    import_files(store, pid, src)
    image_id = next(iter(store.load(pid)))
    store.thumb_path(image_id).unlink()
    import_files(store, other, src)
    assert store.thumb_path(image_id).is_file()


def test_remove_edits_only_the_index_and_keeps_the_file_other_projects_use(
    store, projects, pid, src, make_image
):
    other = projects.create("Other").id
    for n in range(3):
        make_image(src / f"{n}.png", seed=n)
    import_files(store, pid, src)
    import_files(store, other, src)
    ids = list(store.load(pid))
    removed = store.remove(pid, [ids[0], ids[2], "0" * 16, "not an id"])
    assert removed == [ids[0], ids[2]]
    assert list(store.load(pid)) == [ids[1]]
    assert list(store.load(other)) == ids
    assert store.original_of(ids[0])[1].is_file()  # still served: project "other" has it
    assert store.remove(pid, [ids[0]]) == []


def test_removed_image_is_no_longer_served_but_stays_in_the_store(store, pid, src, make_image):
    make_image(src / "a.png")
    import_files(store, pid, src)
    image_id = next(iter(store.load(pid)))
    path = store.original_of(image_id)[1]
    store.remove(pid, [image_id])
    assert store.find(image_id) is None
    with pytest.raises(ImageNotFound):
        store.original_of(image_id)
    assert path.is_file()


def test_remove_is_refused_while_the_project_is_busy(store, projects, pid):
    projects.mark_busy(pid, "job j1")
    with pytest.raises(ProjectBusy):
        store.remove(pid, ["0" * 16])


def test_page_slices_in_import_order(store, pid, src, make_image):
    for n in range(5):
        make_image(src / f"{n}.png", seed=n)
    import_files(store, pid, src)
    total, first = store.page(pid, 0, 2)
    _, last = store.page(pid, 4, 10)
    assert (total, names(first), names(last)) == (5, ["0.png", "1.png"], ["4.png"])
    assert store.page(pid, 9, 2) == (5, [])
    with pytest.raises(ProjectNotFound):
        store.page("p9999", 0, 1)


def test_find_checks_the_id_and_looks_in_every_project(store, projects, pid, src, make_image):
    other = projects.create("Other").id
    make_image(src / "a.png", seed=1)
    import_files(store, other, src)
    image_id = next(iter(store.load(other)))
    assert store.find(image_id).name == "a.png"
    assert store.find("../../etc/passwd") is None
    assert store.find(image_id.upper()) is None
    assert store.find("0" * 16) is None
    assert pid != other


def test_find_skips_a_project_with_a_damaged_index(store, projects, pid, src, make_image):
    make_image(src / "a.png", seed=1)
    import_files(store, pid, src)
    broken = projects.create("Broken").id
    (projects.path_of(broken) / "images.json").write_text("{oops", encoding="utf-8")
    assert store.find(next(iter(store.load(pid)))) is not None
    with pytest.raises(DamagedFile):
        store.load(broken)


def test_find_without_any_project_folder(store):
    assert store.find("0" * 16) is None


def test_index_with_the_wrong_shape_is_damaged(store, projects, pid):
    (projects.path_of(pid) / "images.json").write_text(
        '{"format_version": 1, "images": {"a": 5}}', encoding="utf-8"
    )
    with pytest.raises(DamagedFile):
        store.load(pid)


def test_load_notices_a_changed_file_and_a_deleted_one(store, projects, pid, src, make_image):
    make_image(src / "a.png", seed=1)
    import_files(store, pid, src)
    assert len(store.load(pid)) == 1
    path = projects.path_of(pid) / "images.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["images"] = {}
    path.write_text(json.dumps(data), encoding="utf-8")
    assert len(store.load(pid)) == 0
    path.unlink()
    assert store.load(pid) == {}


def test_thumbnail_of_regenerates_a_lost_thumbnail(store, pid, src, make_image):
    make_image(src / "a.png", seed=1, size=(500, 100))
    import_files(store, pid, src)
    image_id = next(iter(store.load(pid)))
    store.thumb_path(image_id).unlink()
    thumb = store.thumbnail_of(image_id)
    with Image.open(thumb) as picture:
        assert picture.size == (256, 51)
    assert store.thumbnail_of(image_id) == thumb


def test_missing_original_is_a_damaged_file(store, pid, src, make_image):
    make_image(src / "a.png", seed=1)
    import_files(store, pid, src)
    record = next(iter(store.load(pid).values()))
    store.original_path(record.id, record.extension).unlink()
    with pytest.raises(DamagedFile):
        store.thumbnail_of(record.id)
    with pytest.raises(ImageNotFound):
        store.thumbnail_of("0" * 16)


def test_uploads_are_spooled_imported_and_cleaned(store, workspace, pid, make_image, tmp_path):
    first = make_image(tmp_path / "x.jpg", seed=1).read_bytes()
    second = make_image(tmp_path / "y.png", seed=2).read_bytes()
    report = store.ingest_uploads(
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

    monkeypatch.setattr(images.shutil, "copyfileobj", full)
    with pytest.raises(DiskFull):
        store.ingest_uploads(pid, [("a.jpg", io.BytesIO(data))])


def test_upload_with_another_write_failure_passes_it_on(store, pid, make_image, tmp_path, monkeypatch):
    data = make_image(tmp_path / "x.jpg").read_bytes()

    def broken(source, target, size):
        raise OSError(errno.EIO, "io")

    monkeypatch.setattr(images.shutil, "copyfileobj", broken)
    with pytest.raises(OSError, match="io"):
        store.ingest_uploads(pid, [("a.jpg", io.BytesIO(data))])


def test_upload_into_a_missing_project(store):
    with pytest.raises(ProjectNotFound):
        store.ingest_uploads("p9999", [])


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

    monkeypatch.setattr(images.shutil, "copyfileobj", full)
    with pytest.raises(DiskFull):
        store.spool_uploads(pid, [("a.jpg", io.BytesIO(b"x"))])
    assert list((workspace.root / "tmp").iterdir()) == []


def test_clear_uploads_removes_what_a_stopped_run_left(store, workspace, pid):
    store.spool_uploads(pid, [("a.jpg", io.BytesIO(b"x"))])
    assert any((workspace.root / "tmp").iterdir())
    store.clear_uploads()
    assert not (workspace.root / "tmp").exists()
    store.clear_uploads()  # nothing to remove is fine


def test_check_folder(tmp_path, src, monkeypatch):
    assert check_folder(str(src)) == src.resolve()
    with pytest.raises(FolderNotFound):
        check_folder(str(tmp_path / "nowhere"))
    with pytest.raises(FolderNotFound):
        check_folder(str(src / "file.txt"))
    (src / "file.txt").write_text("x", encoding="utf-8")
    with pytest.raises(FolderNotFound):
        check_folder(str(src / "file.txt"))

    def deny(path):
        raise PermissionError(errno.EACCES, "denied")

    monkeypatch.setattr(images.os, "scandir", deny)
    with pytest.raises(FolderNotReadable):
        check_folder(str(src))


def test_clean_upload_name_and_batch_size():
    assert images.clean_upload_name("a/b\\c d.png") == "c d.png"
    assert images.clean_upload_name("   ") == "image"
    assert len(images.clean_upload_name("x" * 400 + ".png")) == 255
    assert images.batch_size(10) == images.BATCH
    assert images.batch_size(10_000) == 500


def test_record_round_trip():
    record = images.ImageRecord("a" * 16, "n.jpg", ("m.jpg",), ".jpg", "/x/n.jpg", 10, 4, 3, "t", "/x")
    assert images.ImageRecord.from_json(record.id, record.to_json()) == record
    assert isinstance(Path(record.source), Path)


def write_mask(path, mode="L", size=(64, 48), values=(0, 255)):
    """Write a segmentation mask (a few distinct values) and return the path."""
    data = np.resize(np.array(values, dtype=np.uint8), size[0] * size[1]).reshape(size[1], size[0])
    if mode == "RGB":
        data = np.stack([data] * 3, axis=-1)
    image = Image.fromarray(data)
    if mode == "P":
        image = image.convert("P")
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return path


def masks_of(projects, pid):
    return {key: entry.get("masks", []) for key, entry in index_file(projects, pid)["images"].items()}


@pytest.mark.parametrize("mode", ["L", "P", "RGB"])
def test_a_mask_next_to_its_image_is_kept_with_it_and_not_imported_as_an_image(
    store, projects, workspace, pid, src, make_image, mode
):
    make_image(src / "a.jpg", seed=1)
    mask = write_mask(src / "a.png", mode)
    report = import_files(store, pid, src)
    assert (names(report.added), report.masks, report.masks_unsure, report.refused) == (["a.jpg"], 1, 0, [])
    (record,) = store.load(pid).values()
    (reference,) = record.masks
    assert reference.id == hash_file(mask) and reference.ext == ".png" and reference.source == str(mask)
    assert store.mask_path(reference.id, reference.ext).read_bytes() == mask.read_bytes()
    assert masks_of(projects, pid) == {record.id: [{"id": reference.id, "ext": ".png", "source": str(mask)}]}
    assert not store.original_path(reference.id, ".png").exists()
    assert store.page(pid, 0, 10)[0] == 1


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


def test_a_label_bmp_mask_is_kept_with_its_image_as_a_png(store, projects, pid, src, make_image):
    """The KolektorSDD pair PartN.jpg and PartN_label.bmp is an image and its mask, not two images (#827)."""
    make_image(src / "Part0.jpg", seed=1)
    mask = write_mask(src / "Part0_label.bmp")
    report = import_files(store, pid, src)
    assert (names(report.added), report.masks, report.masks_unsure) == (["Part0.jpg"], 1, 0)
    (record,) = store.load(pid).values()
    (reference,) = record.masks
    assert reference.ext == ".png" and reference.id == hash_file(mask)
    with Image.open(store.mask_path(reference.id, reference.ext)) as stored, Image.open(mask) as original:
        assert stored.format == "PNG" and stored.size == original.size
        assert stored.convert("L").tobytes() == original.convert("L").tobytes()


def test_two_masks_of_one_image_and_equal_masks_are_kept_by_content(store, pid, src, make_image):
    make_image(src / "a.jpg", seed=1)
    make_image(src / "b.jpg", seed=2)
    write_mask(src / "a.png")
    write_mask(src / "a_mask.png", values=(0, 128))
    write_mask(src / "b.png")  # the same bytes as the mask of a
    report = import_files(store, pid, src)
    records = list(store.load(pid).values())
    assert [len(record.masks) for record in records] == [2, 1] and report.masks == 3
    assert records[0].masks[0].id == records[1].masks[0].id
    assert len(list((store.store / "masks").rglob("*.png"))) == 2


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


def test_a_mask_of_a_duplicate_image_joins_the_existing_image(store, pid, src, make_image):
    make_image(src / "a.jpg", seed=1)
    import_files(store, pid, src)
    (src / "b.jpg").write_bytes((src / "a.jpg").read_bytes())
    write_mask(src / "b.png")
    report = import_files(store, pid, src)
    assert (len(report.duplicates), report.masks) == (2, 1)
    (record,) = store.load(pid).values()
    assert len(record.masks) == 1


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
    report = store.ingest_uploads(pid, streams)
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


@pytest.mark.parametrize(
    ("path", "folder"),
    [
        ("a.jpg", ""),
        ("set/masks/a.png", "set/masks"),
        ("set\\masks\\a.png", "set/masks"),
        ("../../x//./a.png", "x"),
        ("/abs/a.png", "abs"),
        ("", ""),
    ],
)
def test_upload_folder_keeps_only_safe_folder_parts(path, folder):
    assert images.upload_folder(path) == folder


def test_spooled_uploads_pair_masks_by_their_relative_paths(store, pid, make_image, tmp_path):
    data = make_image(tmp_path / "x.jpg", seed=1).read_bytes()
    spooled = store.spool_uploads(
        pid,
        [("a.jpg", io.BytesIO(data)), ("a.png", io.BytesIO(b"x")), ("b.jpg", io.BytesIO(data))],
        ["set/images/a.jpg", "set/masks/a.png"],
    )
    assert [item.folder for item in spooled.candidates] == ["set/images", "set/masks", ""]
    assert names(spooled.candidates) == ["a.jpg", "a.png", "b.jpg"]


@pytest.mark.parametrize("limit", [0, images.IN_MEMORY_MAX])
def test_the_copy_is_decoded_from_memory_when_small_and_from_disk_when_big(
    store, projects, pid, src, make_image, monkeypatch, limit
):
    make_image(src / "a.png", seed=1)
    monkeypatch.setattr(images, "IN_MEMORY_MAX", limit)
    real = images.read_image
    seen = []

    def read(source, thumb=None):
        seen.append(isinstance(source, io.BytesIO))
        return real(source, thumb)

    monkeypatch.setattr(images, "read_image", read)
    report = import_files(store, pid, src)
    assert len(report.added) == 1 and seen == [limit > 0]
    image_id = report.added[0].id
    assert store.thumb_path(image_id).is_file() and store.original_path(image_id, ".png").is_file()
    assert [p for p in (projects.workspace.root / "store").rglob("*.tmp")] == []


def test_remove_with_free_deletes_what_no_project_uses_and_tells_the_listeners(
    store, projects, workspace, pid, src, make_image
):
    other = projects.create("Other").id
    for n in range(3):
        make_image(src / f"{n}.jpg", seed=n)
    write_mask(src / "0.png")
    import_files(store, pid, src)
    import_files(store, other, src / "1.jpg")
    records = dict(store.load(pid))
    keep_shared = next(key for key, item in records.items() if item.name == "1.jpg")
    freed_log = []
    store.add_free_listener(freed_log.append)
    gone = [key for key in records if key != keep_shared]
    paths = [(store.original_path(key, records[key].extension), store.thumb_path(key)) for key in gone]
    mask_paths = [store.mask_path(m.id, m.ext) for key in gone for m in records[key].masks]
    shared = store.original_path(keep_shared, records[keep_shared].extension)
    assert store.remove(pid, [*gone, keep_shared], free=True) == list(records)
    assert freed_log == [gone]
    assert all(not original.exists() and not thumb.exists() for original, thumb in paths)
    assert mask_paths and all(not path.exists() for path in mask_paths)
    assert shared.is_file() and store.thumb_path(keep_shared).is_file()  # the other project still lists it


def test_remove_without_free_keeps_the_files(store, pid, src, make_image):
    make_image(src / "a.png")
    import_files(store, pid, src)
    image_id = next(iter(store.load(pid)))
    path = store.original_path(image_id, ".png")
    store.remove(pid, [image_id])
    assert path.is_file() and store.thumb_path(image_id).is_file()


def test_free_keeps_the_files_a_project_in_the_trash_lists(store, projects, pid, src, make_image):
    other = projects.create("Other").id
    make_image(src / "a.png")
    import_files(store, pid, src)
    import_files(store, other, src)
    image_id = next(iter(store.load(pid)))
    projects.delete(other)
    store.remove(pid, [image_id], free=True)
    assert store.original_path(image_id, ".png").is_file()


def test_free_deletes_nothing_when_an_index_cannot_be_read(store, projects, pid, src, make_image):
    other = projects.create("Other").id
    make_image(src / "a.png")
    import_files(store, pid, src)
    (projects.path_of(other) / "images.json").write_text("{not json", encoding="utf-8")
    image_id = next(iter(store.load(pid)))
    log = []
    store.add_free_listener(log.append)
    store.remove(pid, [image_id], free=True)
    assert store.original_path(image_id, ".png").is_file() and log == []


def test_free_goes_on_when_a_file_cannot_be_deleted(store, pid, src, make_image, monkeypatch):
    make_image(src / "a.png")
    import_files(store, pid, src)
    image_id = next(iter(store.load(pid)))

    def locked(path, missing_ok=False):
        raise PermissionError(path)

    monkeypatch.setattr(Path, "unlink", locked)
    log = []
    store.add_free_listener(log.append)
    store.remove(pid, [image_id], free=True)
    monkeypatch.undo()
    assert store.original_path(image_id, ".png").is_file() and log == [[image_id]]
