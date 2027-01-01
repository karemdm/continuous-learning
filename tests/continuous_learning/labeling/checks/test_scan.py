import numpy as np

from continuous_learning.core.storage import write_json
from continuous_learning.labeling.boxes.boxes import BoxInput
from continuous_learning.labeling.checks import scan
from continuous_learning.labeling.checks.issues import DUPLICATE, ISLANDS, TINY, Limits
from continuous_learning.labeling.checks.scan import image_issues, project_issues, read_parts, shape_issues
from continuous_learning.labeling.classes import store as store_module
from continuous_learning.labeling.classes.records import LabelRecord
from continuous_learning.labeling.shapes.mask_files import relative_path, write_mask
from continuous_learning.labeling.shapes.mask_parts import part_sizes
from continuous_learning.labeling.shapes.mask_pixels import encode_png, mask_name
from continuous_learning.projects.image_records import ImageRecord

LIMITS = Limits()


def test_every_kind_of_object_is_checked_and_a_mask_that_cannot_be_read_is_skipped():
    tiny_mask = np.zeros((20, 20), dtype=bool)
    objects = [
        {"id": "o1", "kind": "box", "class": "c001", "bbox": [0.3, 0.3, 0.001, 0.001]},
        {
            "id": "o2",
            "kind": "polygon",
            "class": "c001",
            "points": [[0.1, 0.1], [0.9, 0.9], [0.9, 0.1], [0.1, 0.9]],
        },
        {"id": "o3", "kind": "mask", "class": "c001", "png": "a"},
        {"id": "o4", "kind": "mask", "class": "c001", "png": "missing"},
    ]
    parts = tuple(part_sizes(tiny_mask))
    found = image_issues(objects, 20, 20, LIMITS, lambda item: parts if item["id"] == "o3" else None)
    assert [(item.object_id, item.kind) for item in found] == [
        ("o1", TINY),
        ("o2", "self_intersection"),
        ("o3", TINY),
    ]


def test_the_findings_about_the_shapes_of_a_label_are_kept_by_the_label_object_size_and_thresholds():
    tiny = ({"id": "o1", "kind": "box", "class": "c001", "bbox": [0.3, 0.3, 0.001, 0.001]},)
    label = LabelRecord("i", objects=tiny)
    first = shape_issues(label, 20, 20, LIMITS)
    assert [(item.object_id, item.kind) for item in first] == [("o1", TINY)]
    assert shape_issues(label, 20, 20, LIMITS) is first
    assert shape_issues(label, 20, 20, Limits(min_area=0.0)) == ()
    changed = LabelRecord("i", objects=({**tiny[0], "bbox": [0.1, 0.1, 0.5, 0.5]},))
    assert shape_issues(changed, 20, 20, LIMITS) == ()


def test_the_parts_of_a_mask_are_read_from_its_file_and_anything_else_is_none(tmp_path):
    pixels = np.zeros((6, 8), dtype=bool)
    pixels[1:3, 2:5] = True
    pixels[5, 7] = True
    name = mask_name("o1", pixels)
    write_mask(tmp_path, "img", name, encode_png(pixels))
    stored = relative_path("img", name)
    assert read_parts(tmp_path, "img", 8, 6, {"png": stored}) == (6, 1)
    assert read_parts(tmp_path, "img", 9, 6, {"png": stored}) is None  # not the size of the image
    assert read_parts(tmp_path, "img", 8, 6, {"png": relative_path("img", "gone.png")}) is None
    assert read_parts(tmp_path, "img", 8, 6, {"png": "../x.png"}) is None
    assert read_parts(tmp_path, "img", 8, 6, {}) is None
    (tmp_path / "masks" / "img" / "bad.png").write_bytes(b"not a png")
    assert read_parts(tmp_path, "img", 8, 6, {"png": relative_path("img", "bad.png")}) is None


def test_a_mask_file_is_split_once_until_it_changes(tmp_path, monkeypatch):
    pixels = np.zeros((6, 8), dtype=bool)
    pixels[1:3, 2:5] = True
    write_mask(tmp_path, "img", "o1.png", encode_png(pixels))
    item = {"png": relative_path("img", "o1.png")}
    split = []
    monkeypatch.setattr(scan, "part_sizes", lambda mask: split.append(1) or part_sizes(mask))
    scan._file_parts.cache_clear()
    first = [read_parts(tmp_path, "img", 8, 6, item) for _ in range(3)]
    pixels[5, 0:8] = True  # another file in the same place (a damaged file written again) is split again
    (tmp_path / "masks" / "img" / "o1.png").write_bytes(encode_png(pixels))
    assert first == [(6,)] * 3 and read_parts(tmp_path, "img", 8, 6, item) == (8, 6)
    assert len(split) == 2


def test_a_mask_in_many_bits_is_found_through_the_scan():
    pixels = np.zeros((60, 80), dtype=bool)
    pixels[5:30, 5:40] = True
    for number in range(6):
        pixels[40, 2 + 3 * number] = True
    parts = tuple(part_sizes(pixels))
    found = image_issues([{"id": "o1", "kind": "mask"}], 80, 60, LIMITS, lambda item: parts)
    assert [item.kind for item in found] == [ISLANDS]


def test_the_scan_of_a_project_reads_no_label_file_it_already_read_or_wrote(
    labels, projects, classes, monkeypatch
):
    pid = projects.create("Boxes", types=["detection"]).id
    class_id = classes.add(pid, "Scratch", annotation_type="detection").id
    ids = [f"{n:016x}" for n in range(1, 4)]
    records = {
        key: ImageRecord(key, f"{key}.jpg", (), ".jpg", "x", 10, 400, 300, "2026-01-01", "g") for key in ids
    }
    write_json(
        projects.path_of(pid) / "images.json",
        {"format_version": 1, "images": {k: v.to_json() for k, v in records.items()}},
    )
    twice = [BoxInput(None, class_id, [0.1, 0.1, 0.5, 0.5], "human")] * 2
    read = []
    real = store_module.read_json
    monkeypatch.setattr(
        store_module, "read_json", lambda path, *args, **kw: read.append(path) or real(path, *args, **kw)
    )
    for key in ids:
        labels.set_boxes(pid, key, twice, 0, complete=True, annotation_type="detection")
    assert list(project_issues(labels, pid, "detection", LIMITS)) == ids
    labels.set_boxes(pid, ids[1], twice[:1], 1, complete=True, annotation_type="detection")
    read.clear()
    found = project_issues(labels, pid, "detection", LIMITS)
    assert read == []  # every label was kept with the stamp of its write
    assert {key: [item.kind for item in items] for key, items in found.items()} == {
        ids[0]: [DUPLICATE],
        ids[2]: [DUPLICATE],
    }
