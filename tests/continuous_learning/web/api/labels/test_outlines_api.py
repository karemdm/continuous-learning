"""Tests of outlines_api."""

import numpy as np

from continuous_learning.labeling.shapes.mask_pixels import encode_png, rle_encode
from continuous_learning.web.api.labels.outlines_api import (
    OBJECTS_MAX,
    POINTS_MAX,
    image_outlines,
    mask_rings,
    outline_of,
    outlines_of,
    thin_ring,
)

WAIT = 10


class HeldRecord:
    """A label with one box and one suggestion, on an image kept to measure or not."""

    def __init__(self, hidden):
        self.hidden = hidden
        self.objects = [{"kind": "box", "class": "c001", "bbox": [0.1, 0.1, 0.2, 0.2]}]
        self.suggestions = [{"kind": "box", "class": "c001", "bbox": [0.5, 0.5, 0.2, 0.2], "level": "likely"}]

    def reference_hidden(self):
        return self.hidden


class OneLabel:
    """A label store that gives the same record for every image."""

    def __init__(self, record):
        self.record = record

    def get(self, project_id, image_id, annotation_type):
        return self.record


def segmentation_images(client, tmp_path, make_image):
    pid = client.post("/api/projects", json={"name": "Cells", "types": ["segmentation"]}).json()["id"]
    added = client.post(f"/api/projects/{pid}/types/segmentation/classes", json={"name": "Cell"})
    assert added.status_code == 201
    folder = tmp_path / "photos"
    for number in range(2):
        make_image(folder / f"{number}.jpg", seed=number, size=(80, 60))
    queued = client.post(f"/api/projects/{pid}/images/import-folder", json={"path": str(folder)}).json()
    client.app.state.scheduler.wait(queued["id"], WAIT)
    ids = [item["id"] for item in client.get(f"/api/projects/{pid}/images").json()["items"]]
    return pid, added.json()["id"], ids


def test_outlines_give_polygons_and_mask_boxes_by_image(client, tmp_path, make_image):
    pid, cell, ids = segmentation_images(client, tmp_path, make_image)
    pixels = np.zeros((60, 80), dtype=bool)
    pixels[30:60, 40:80] = True
    shapes = [
        {"class_id": cell, "kind": "polygon", "points": [[0.1, 0.1], [0.5, 0.1], [0.3, 0.6]]},
        {"class_id": cell, "kind": "mask", "rle": rle_encode(pixels)},
    ]
    url = f"/api/projects/{pid}/types/segmentation"
    assert client.put(f"{url}/labels/{ids[0]}/shapes", json={"rev": 0, "shapes": shapes}).status_code == 200
    answer = client.get(f"{url}/outlines", params={"ids": f"{ids[0]},{ids[1]},gone"})
    assert answer.status_code == 200
    items = answer.json()["items"]
    assert set(items) == {ids[0], ids[1]}  # an id the project does not list is left out
    assert items[ids[1]] == []
    assert answer.json()["guesses"] == {ids[0]: 0, ids[1]: 0}
    polygon, mask = items[ids[0]]
    assert (polygon["kind"], polygon["class_id"], polygon["points"][0]) == ("polygon", cell, [0.1, 0.1])
    assert mask["kind"] == "mask" and mask["bbox"] == [0.5, 0.5, 0.5, 0.5]
    assert mask["rings"] == [[[1.0, 0.5], [1.0, 1.0], [0.5, 1.0], [0.5, 0.5]]]  # its pixels, to fill


def test_outlines_need_ids_and_a_known_project(client, tmp_path, make_image):
    pid, _, _ = segmentation_images(client, tmp_path, make_image)
    assert client.get(f"/api/projects/{pid}/types/segmentation/outlines").status_code == 422
    missing = client.get("/api/projects/p9999/types/segmentation/outlines", params={"ids": "a"})
    assert missing.status_code == 404


def test_thin_ring_keeps_at_most_the_limit():
    ring = [[index / 1000, 0.5] for index in range(500)]
    kept = thin_ring(ring)
    assert len(kept) <= POINTS_MAX and kept[0] == [0.0, 0.5]


def test_outline_of_skips_an_object_with_nothing_to_draw():
    assert outline_of({"kind": "polygon", "class": "c1", "points": [[0, 0]]}) is None
    box = outline_of({"kind": "box", "class": "c1", "bbox": [0.123456, 0.2, 0.3, 0.4]})
    assert box is not None and box.bbox == [0.1235, 0.2, 0.3, 0.4]


def test_outlines_of_add_the_pending_suggestions_after_the_objects_up_to_the_limit():
    box = {"kind": "box", "class": "c1", "bbox": [0.1, 0.1, 0.2, 0.2]}
    guess = {"kind": "box", "class": "c2", "bbox": [0.5, 0.5, 0.2, 0.2], "level": "uncertain", "score": 0.4}
    drawn = outlines_of([{**box, "score": 1.0}], [guess])
    assert [(item.class_id, item.suggested, item.level, item.score) for item in drawn] == [
        ("c1", False, None, None),
        ("c2", True, "uncertain", 0.4),
    ]
    assert outlines_of([], [guess], no_score=True)[0].score is None  # hard masks
    assert len(outlines_of([box] * OBJECTS_MAX, [guess])) == OBJECTS_MAX


def test_mask_rings_trace_a_large_mask_on_a_small_grid_and_skip_what_cannot_be_read(tmp_path):
    pixels = np.zeros((600, 1200), dtype=bool)
    pixels[150:450, 300:900] = True
    pixels[250:350, 500:700] = False  # a hole
    folder = tmp_path / "masks" / "i1"
    folder.mkdir(parents=True)
    (folder / "s1-a.png").write_bytes(encode_png(pixels))
    (folder / "s2-b.png").write_bytes(b"not a png")
    guess = {"kind": "region", "class": "c1", "png": "masks/i1/s1-a.png", "bbox": [0.25, 0.25, 0.5, 0.5]}
    outer, hole = mask_rings(tmp_path, "i1", guess)
    assert len(outer) == 4 and min(x for x, _ in outer) == 0.25 and max(y for _, y in outer) == 0.75
    assert sorted({x for x, _ in hole}) == [0.4167, 0.5833]  # the hole stays open
    assert mask_rings(tmp_path, "i1", {**guess, "png": "masks/i1/s2-b.png"}) is None
    assert mask_rings(tmp_path, "i1", {**guess, "png": "../outside.png"}) is None
    assert mask_rings(tmp_path, "i1", {**guess, "kind": "box"}) is None
    outline = outlines_of([], [guess], tmp_path, "i1")[0]
    assert outline.suggested and outline.rings == [outer, hole] and outline.bbox == guess["bbox"]


def test_an_image_kept_to_measure_that_nobody_saw_gives_no_guess_its_level_or_count(tmp_path):
    for hidden, shown in ((True, [(False, None)]), (False, [(False, None), (True, "likely")])):
        store = OneLabel(HeldRecord(hidden))
        _, drawn, guesses = image_outlines(store, "p0001", "detection", tmp_path, "i1")
        assert [(item.suggested, item.level) for item in drawn] == shown
        assert guesses == len(shown) - 1
