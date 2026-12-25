"""Tests of media.image_store."""

import hashlib
import io
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from continuous_learning.core.errors_data import ImageNotFound
from continuous_learning.core.errors_projects import DamagedFile, ProjectBusy, ProjectNotFound
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media import image_collect, image_ingest
from continuous_learning.data.media.image_collect import collect, hash_file
from continuous_learning.data.media.images import Images
from continuous_learning.projects.image_records import (
    IMAGES_FILE,
    IN_MEMORY_MAX,
    STAGING_PREFIX,
    UPLOAD_FOLDER,
)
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


def test_nested_folders_unicode_and_spaces(store, pid, src, make_image):
    make_image(src / "férias 2024" / "praia ☀" / "foto número 1.jpg", seed=1)
    make_image(src / "a b" / "c.png", seed=2)
    make_image(src / ".hidden" / "skip.png", seed=3)
    report = import_files(store, pid, src)
    assert sorted(names(report.added)) == ["c.png", "foto número 1.jpg"]
    groups = {record.name: record.group for record in store.load(pid).values()}
    assert groups["foto número 1.jpg"] == str(src / "férias 2024" / "praia ☀")
    assert groups["c.png"] == str(src / "a b")


def test_big_picture_under_the_limit_is_accepted_and_thumbnail_is_small(store, pid, src):
    Image.new("RGB", (4000, 3000), (30, 60, 90)).save(src / "big.jpg")
    report = import_files(store, pid, src)
    assert report.refused == [] and len(report.added) == 1
    record = next(iter(store.load(pid).values()))
    assert (record.width, record.height) == (4000, 3000)
    with Image.open(store.thumb_path(record.id)) as thumb:
        assert max(thumb.size) == 256


def test_finished_hook_gets_the_report_while_the_project_is_still_busy(store, projects, pid, src, make_image):
    for n in range(2):
        make_image(src / f"{n}.png", seed=n)
    seen = []

    def finished(report):
        seen.append((len(report.added), projects.busy_reason(pid), len(store.load(pid))))

    import_files(store, pid, src, finished=finished)
    assert seen == [(2, "import", 2)]  # the images are in the index; the project is not free yet
    assert projects.busy_reason(pid) is None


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
    monkeypatch.setattr(image_collect, "BATCH", 2)
    for n in range(5):
        make_image(src / f"{n}.png", seed=n)
    writes = []
    real = store._write
    monkeypatch.setattr(
        store, "_write", lambda project, records: (writes.append(len(records)), real(project, records))
    )
    import_files(store, pid, src)
    assert writes == [2, 4, 5]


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


def test_screen_of_makes_the_view_once_and_removing_the_image_deletes_it(store, pid, src, make_image):
    make_image(src / "a.png", seed=1, size=(3000, 1500))
    import_files(store, pid, src)
    image_id = next(iter(store.load(pid)))
    assert not store.screen_path(image_id).exists()
    screen = store.screen_of(image_id)
    with Image.open(screen) as picture:
        assert picture.size == (2560, 1280)
    assert screen == store.screen_path(image_id) and screen.parent == store.thumb_path(image_id).parent
    modified = screen.stat().st_mtime_ns
    assert store.screen_of(image_id) == screen and screen.stat().st_mtime_ns == modified
    store.remove(pid, [image_id], free=True)
    assert not screen.exists() and not store.thumb_path(image_id).exists()


def test_free_orphans_deletes_the_screen_view_of_an_image_no_project_lists(store, pid, src, make_image):
    make_image(src / "a.png", seed=1, size=(3000, 1500))
    import_files(store, pid, src)
    image_id = next(iter(store.load(pid)))
    screen = store.screen_of(image_id)
    store.remove(pid, [image_id])
    store.free_orphans()
    assert not screen.exists()


def test_missing_original_is_a_damaged_file(store, pid, src, make_image):
    make_image(src / "a.png", seed=1)
    import_files(store, pid, src)
    record = next(iter(store.load(pid).values()))
    store.original_path(record.id, record.extension).unlink()
    with pytest.raises(DamagedFile):
        store.thumbnail_of(record.id)
    with pytest.raises(ImageNotFound):
        store.thumbnail_of("0" * 16)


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


def test_a_label_bmp_mask_is_kept_with_its_image_as_a_png(store, projects, pid, src, make_image):
    """The KolektorSDD pair PartN.jpg and PartN_label.bmp is an image and its mask, not two images."""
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


def test_a_mask_of_a_duplicate_image_joins_the_existing_image(store, pid, src, make_image):
    make_image(src / "a.jpg", seed=1)
    import_files(store, pid, src)
    (src / "b.jpg").write_bytes((src / "a.jpg").read_bytes())
    write_mask(src / "b.png")
    report = import_files(store, pid, src)
    assert (len(report.duplicates), report.masks) == (2, 1)
    (record,) = store.load(pid).values()
    assert len(record.masks) == 1


@pytest.mark.parametrize("limit", [0, IN_MEMORY_MAX])
def test_the_copy_is_decoded_from_memory_when_small_and_from_disk_when_big(
    store, projects, pid, src, make_image, monkeypatch, limit
):
    make_image(src / "a.png", seed=1)
    monkeypatch.setattr(image_ingest, "IN_MEMORY_MAX", limit)
    real = image_ingest.read_image
    seen = []

    def read(source, thumb=None):
        seen.append(isinstance(source, io.BytesIO))
        return real(source, thumb)

    monkeypatch.setattr(image_ingest, "read_image", read)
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


def test_the_images_another_project_lists_are_counted_as_kept(store, projects, pid, src, make_image):
    make_image(src / "a.png")
    import_files(store, pid, src)
    make_image(src / "b.png", seed=1)
    other = projects.create("Other").id
    import_files(store, other, src)
    ids = list(store.load(other))
    assert store.kept_by_others(other, ids) == 1
    assert store.kept_by_others(pid, list(store.load(pid))) == 1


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


def test_free_keeps_an_original_that_an_import_in_another_project_reuses_before_its_commit(
    store, projects, pid, src, make_image
):
    other = projects.create("Other").id
    make_image(src / "a.png")
    import_files(store, pid, src)
    image_id = next(iter(store.load(pid)))
    removed = []

    def remove_from_the_first(done, total):
        if done == total and not removed:  # the file is stored, the index of the import not yet written
            removed.extend(store.remove(pid, [image_id], free=True))

    import_files(store, other, src, progress=remove_from_the_first)
    assert removed == [image_id]
    assert list(store.load(other)) == [image_id]
    assert store.original_path(image_id, ".png").is_file()
    assert store.thumb_path(image_id).is_file()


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


def test_free_unlisted_deletes_the_files_of_a_deleted_project_when_no_other_lists_them(
    store, projects, pid, src, make_image
):
    other = projects.create("Other").id
    make_image(src / "a.png", seed=1)
    make_image(src / "b.png", seed=2)
    import_files(store, pid, src)
    import_files(store, other, src / "b.png")
    records = list(store.load(pid).values())
    shared = next(item for item in records if item.name == "b.png")
    own = next(item for item in records if item.name == "a.png")
    shutil.rmtree(projects.delete(pid))
    store.free_unlisted(records)
    assert not store.original_path(own.id, own.extension).exists() and not store.thumb_path(own.id).exists()
    assert store.original_path(shared.id, shared.extension).is_file()


def test_free_orphans_deletes_only_the_files_no_project_lists(store, projects, pid, src, make_image):
    other = projects.create("Other").id
    make_image(src / "a.png", seed=1)
    make_image(src / "b.png", seed=2)
    import_files(store, pid, src)
    import_files(store, other, src / "b.png")
    records = {item.name: item for item in store.load(pid).values()}
    stray = store.store / "zz" / "notes.txt"
    stray.parent.mkdir(parents=True)
    stray.write_text("kept")
    log = []
    store.add_free_listener(log.append)
    trashed = projects.delete(pid)
    assert store.free_orphans() == []  # a project in the trash still lists its images
    shutil.rmtree(trashed)
    own, shared = records["a.png"], records["b.png"]
    assert store.free_orphans() == [own.id] and log == [[own.id]]
    assert not store.original_path(own.id, own.extension).exists() and not store.thumb_path(own.id).exists()
    assert store.original_path(shared.id, shared.extension).is_file() and stray.read_text() == "kept"


def test_remove_forgets_the_tags_marks_notes_and_ignores_of_the_image(store, pid, src, make_image):
    for n in range(2):
        make_image(src / f"{n}.png", seed=n)
    import_files(store, pid, src)
    gone, kept = list(store.load(pid))
    for image_id in (gone, kept):
        store.tags.add(pid, [image_id], "sunny")
        store.marks.flag(pid, [image_id], "blurred")
        store.notes.add(pid, image_id, "detection", "check the edge")
        store.geometry_ignores.ignore(pid, "detection", image_id, "o1")
    store.remove(pid, [gone])
    assert store.tags.of_images(pid) == {kept: ["sunny"]}
    assert list(store.marks.flags(pid)) == [kept]
    assert list(store.notes.open_images(pid, "detection")) == [kept]
    assert list(store.geometry_ignores.ignored(pid, "detection")) == [kept]


def test_original_files_name_the_same_files_as_original_path(store):
    extensions = {"ab12": ".png", "cd34": ".jpg"}
    files = store.original_files(extensions)
    assert files == {
        image_id: str(store.original_path(image_id, ext)) for image_id, ext in extensions.items()
    }


def test_the_active_images_stay_one_mapping_until_something_changes(store, pid, src, make_image):
    make_image(src / "a.png", seed=1)
    make_image(src / "b.png", seed=2)
    import_files(store, pid, src)
    first, second = store.load(pid)
    assert store.active(pid) is store.load(pid)  # nothing excluded: the index itself
    store.exclusions.exclude(pid, [first])
    shown = store.active(pid)
    assert list(shown) == [second] and store.active(pid) is shown
    store.exclusions.restore(pid, [first])
    store.exclusions.exclude(pid, [second])
    assert list(store.active(pid)) == [first]


def test_the_images_of_a_project_archive_being_imported_are_not_freed(store, projects, pid, src, make_image):
    make_image(src / "a.png", seed=1)
    import_files(store, pid, src)
    original = store.original_path(*next((item.id, item.extension) for item in store.load(pid).values()))
    staged = projects.workspace.root / UPLOAD_FOLDER / f"{STAGING_PREFIX}x" / IMAGES_FILE
    staged.parent.mkdir(parents=True)
    shutil.copy(projects.path_of(pid) / IMAGES_FILE, staged)
    store.remove(pid, list(store.load(pid)))
    assert store.free_orphans() == [] and original.is_file()
