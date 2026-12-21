import numpy as np

from continuous_learning.core.storage import write_json
from continuous_learning.labeling.boxes.boxes import BoxInput
from continuous_learning.labeling.checks.issues import DUPLICATE, ISLANDS, TINY, Limits
from continuous_learning.labeling.checks.scan import image_issues, project_issues, read_mask
from continuous_learning.labeling.classes import store as store_module
from continuous_learning.labeling.shapes.mask_files import relative_path, write_mask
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
    found = image_issues(objects, 20, 20, LIMITS, lambda item: tiny_mask if item["id"] == "o3" else None)
    assert [(item.object_id, item.kind) for item in found] == [
        ("o1", TINY),
        ("o2", "self_intersection"),
        ("o3", TINY),
    ]


def test_a_mask_is_read_from_its_file_and_anything_else_is_none(tmp_path):
    pixels = np.zeros((6, 8), dtype=bool)
    pixels[1:3, 2:5] = True
    name = mask_name("o1", pixels)
    write_mask(tmp_path, "img", name, encode_png(pixels))
    stored = relative_path("img", name)
    assert np.array_equal(read_mask(tmp_path, "img", 8, 6, {"png": stored}), pixels)
    assert read_mask(tmp_path, "img", 9, 6, {"png": stored}) is None  # not the size of the image
    assert read_mask(tmp_path, "img", 8, 6, {"png": relative_path("img", "gone.png")}) is None
    assert read_mask(tmp_path, "img", 8, 6, {"png": "../x.png"}) is None
    assert read_mask(tmp_path, "img", 8, 6, {}) is None
    (tmp_path / "masks" / "img" / "bad.png").write_bytes(b"not a png")
    assert read_mask(tmp_path, "img", 8, 6, {"png": relative_path("img", "bad.png")}) is None


def test_a_mask_in_many_bits_is_found_through_the_scan():
    pixels = np.zeros((60, 80), dtype=bool)
    pixels[5:30, 5:40] = True
    for number in range(6):
        pixels[40, 2 + 3 * number] = True
    found = image_issues([{"id": "o1", "kind": "mask"}], 80, 60, LIMITS, lambda item: pixels)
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
