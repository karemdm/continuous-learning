"""Tests of shapes.shapes."""

import numpy as np
import pytest
from tests.continuous_learning.labeling.shapes.conftest import HEIGHT, WIDTH, disc, grid

from continuous_learning.core.errors_labels import MaskInvalid, ShapeDegenerate, ShapeInvalid
from continuous_learning.labeling.shapes.geometry import Polygon
from continuous_learning.labeling.shapes.mask_pixels import mask_extent, mask_name
from continuous_learning.labeling.shapes.shapes import (
    MASK,
    POLYGON,
    ShapeInput,
    as_imported,
    as_reference,
    class_map,
    mask_paths,
    merge_shapes,
    polygon_of,
    shape_counts,
    shape_dataset_item,
    shape_held_counts,
    shape_signature,
)

STAMP = "2026-12-04T10:00:00+00:00"

FIXTURES = {
    "disc": disc(60, 40, 30),
    "small disc": disc(15, 15, 9),
    "ring": disc(60, 40, 35) & ~disc(60, 40, 14),
    "two parts": disc(25, 25, 15) | disc(90, 55, 20),
    "band": np.abs(grid()[1] - 1.4 * grid()[0]) < 9,
    "square": (grid()[0] >= 10) & (grid()[0] < 50) & (grid()[1] >= 30) & (grid()[1] < 70),
}


def test_counts_paths_and_class_map():
    objects = (
        {"id": "o1", "kind": "box", "class": "c001"},
        {"id": "o2", "kind": POLYGON, "class": "c002"},
        {"id": "o3", "kind": MASK, "class": "c002", "png": "masks/a/o3-1.png"},
        {"id": "o4", "kind": MASK, "class": "c003", "png": "masks/a/o4-1.png"},
    )
    assert shape_counts(objects) == (("c002", 2), ("c003", 1))
    assert mask_paths(objects) == {"masks/a/o3-1.png", "masks/a/o4-1.png"}
    first = np.array([[1, 1, 0]], dtype=bool)
    second = np.array([[0, 1, 1]], dtype=bool)
    assert class_map([(1, first), (2, second)], 3, 1).tolist() == [[1, 2, 2]]  # the later one wins


def test_polygon_of():
    item = {"id": "o1", "kind": POLYGON, "class": "c001", "points": [[0, 0], [1, 0], [1, 1]], "holes": []}
    assert polygon_of(item) == Polygon(((0.0, 0.0), (1.0, 0.0), (1.0, 1.0)), ())


TRIANGLE = [[0.1, 0.1], [0.6, 0.1], [0.3, 0.7]]


def test_merge_shapes_creates_polygons_and_masks_with_files():
    mask = FIXTURES["disc"]
    merged = merge_shapes(
        ({"id": "o1", "kind": "box", "class": "c001"},),
        [
            ShapeInput(
                None, "c002", POLYGON, points=TRIANGLE, holes=[[[0.25, 0.2], [0.35, 0.2], [0.3, 0.4]]]
            ),
            ShapeInput(None, "c003", MASK, mask=mask, via="import"),
        ],
        "img",
        WIDTH,
        HEIGHT,
        STAMP,
    )
    box, polygon, stored = merged.objects
    assert box["kind"] == "box"
    assert (polygon["id"], polygon["source"], len(polygon["holes"])) == ("o2", "human", 1)
    assert stored["id"] == "o3" and stored["via"] == "import"
    assert stored["png"] == f"masks/img/{mask_name('o3', mask)}"
    assert list(merged.files) == [mask_name("o3", mask)]
    assert stored["area"] == mask_extent(mask)[1]


def test_merge_shapes_keeps_provenance_and_marks_corrections():
    mask = FIXTURES["disc"]
    first = merge_shapes(
        (), [ShapeInput(None, "c002", MASK, mask=mask, source="confirmed")], "i", WIDTH, HEIGHT, "t1"
    )
    (stored,) = first.objects
    stored = {**stored, "from": {"model": 2}}
    same = merge_shapes((stored,), [ShapeInput("o1", "c002", MASK)], "i", WIDTH, HEIGHT, "t2")
    assert same.objects == (stored,) and same.files == {}
    again = merge_shapes((stored,), [ShapeInput("o1", "c002", MASK, mask=mask)], "i", WIDTH, HEIGHT, "t2")
    assert again.objects == (stored,) and again.files == {}  # the same pixels: no new file
    moved = merge_shapes((stored,), [ShapeInput("o1", "c003", MASK)], "i", WIDTH, HEIGHT, "t3")
    assert (moved.objects[0]["source"], moved.objects[0]["at"], moved.objects[0]["from"]) == (
        "corrected",
        "t3",
        {"model": 2},
    )
    human = merge_shapes((), [ShapeInput("p1", "c002", POLYGON, points=TRIANGLE)], "i", WIDTH, HEIGHT, "t1")
    redrawn = merge_shapes(
        human.objects, [ShapeInput("p1", "c002", POLYGON, points=TRIANGLE[::-1])], "i", WIDTH, HEIGHT, "t2"
    )
    assert redrawn.objects[0]["source"] == "human" and redrawn.objects[0]["at"] == "t2"
    unchanged = merge_shapes(
        human.objects, [ShapeInput("p1", "c002", POLYGON, points=TRIANGLE)], "i", WIDTH, HEIGHT, "t2"
    )
    assert unchanged.objects == human.objects


@pytest.mark.parametrize(
    ("incoming", "error"),
    [
        (
            [
                ShapeInput("o1", "c1", POLYGON, points=TRIANGLE),
                ShapeInput("o1", "c1", POLYGON, points=TRIANGLE),
            ],
            ShapeInvalid,
        ),
        ([ShapeInput("", "c1", POLYGON, points=TRIANGLE)], ShapeInvalid),
        ([ShapeInput(None, "c1", "box", points=TRIANGLE)], ShapeInvalid),
        ([ShapeInput(None, "c1", POLYGON, points=TRIANGLE, holes="x")], ShapeInvalid),
        ([ShapeInput(None, "c1", MASK)], ShapeInvalid),
        ([ShapeInput(None, "c1", MASK, mask=np.zeros((2, 2), dtype=bool))], MaskInvalid),
        ([ShapeInput(None, "c1", MASK, mask=np.zeros((HEIGHT, WIDTH), dtype=bool))], ShapeDegenerate),
    ],
)
def test_merge_shapes_refuses_bad_objects(incoming, error):
    with pytest.raises(error):
        merge_shapes((), incoming, "i", WIDTH, HEIGHT, STAMP)


def test_merge_shapes_keeps_a_mask_id_only_for_a_stored_mask():
    polygon = {"id": "o1", "kind": POLYGON, "class": "c1", "points": TRIANGLE}
    with pytest.raises(ShapeInvalid):
        merge_shapes((polygon,), [ShapeInput("o1", "c1", MASK)], "i", WIDTH, HEIGHT, STAMP)


def test_signature_reference_and_import_of_stored_shapes():
    polygon = {
        "id": "o1",
        "kind": "polygon",
        "class": "c1",
        "points": [[0, 0], [1, 0], [0, 1]],
        "source": "human",
    }
    mask = {
        "id": "o2",
        "kind": "mask",
        "class": "c2",
        "png": "masks/i/o2-abcd1234.png",
        "at": "t",
        "via": "import",
    }
    box = {"id": "o3", "kind": "box", "class": "c1", "bbox": [0, 0, 1, 1]}
    renamed = {**mask, "id": "o9", "png": "masks/i/o9-abcd1234.png"}
    assert shape_signature([polygon, mask, box]) == shape_signature([renamed, polygon])
    kept = as_reference([polygon, mask, box])
    assert [sorted(item) for item in kept] == [
        ["class", "id", "kind", "points"],
        ["class", "id", "kind", "png"],
    ]
    imported = as_imported(kept, "now")
    assert {(item["source"], item["via"], item["at"]) for item in imported} == {("human", "import", "now")}


def test_a_dataset_item_lists_polygons_and_mask_paths_and_drops_a_missing_file(tmp_path):
    folder = tmp_path / "masks" / "img1"
    folder.mkdir(parents=True)
    (folder / "o1-abcd.png").write_bytes(b"png")
    polygon = {"kind": "polygon", "id": "o2", "class": "c1", "points": [[0, 0], [1, 0], [0, 1]], "holes": []}
    mask = {"kind": "mask", "id": "o1", "class": "c2", "png": "masks/img1/o1-abcd.png"}
    gone = {"kind": "mask", "id": "o3", "class": "c2", "png": "masks/img1/o3-ffff.png"}
    item = shape_dataset_item(tmp_path, "img1", [polygon, mask], True, ["c3"])
    assert item == {
        "image_id": "img1",
        "objects": [
            {"kind": "polygon", "class": "c1", "points": [[0, 0], [1, 0], [0, 1]], "holes": []},
            {"kind": "mask", "class": "c2", "png": str(folder / "o1-abcd.png")},
        ],
        "absent": ["c3"],
        "complete": True,
    }
    lost = shape_dataset_item(tmp_path, "img1", [mask, gone], True, [])
    assert lost is not None and len(lost["objects"]) == 1 and lost["complete"] is False
    assert shape_dataset_item(tmp_path, "img1", [gone], False, []) is None
    assert shape_dataset_item(tmp_path, "img1", [], True, [])["complete"] is True


def test_a_polygon_keeps_its_flags_and_a_mask_has_none():
    ring = [[0.1, 0.1], [0.5, 0.1], [0.3, 0.6]]
    flagged = ShapeInput(None, "c001", POLYGON, points=ring, flags=frozenset({"occluded"}))
    mask = ShapeInput(None, "c001", MASK, mask=disc(40, 40, 10), flags=frozenset({"occluded"}))
    merged = merge_shapes((), [flagged, mask], "a1", WIDTH, HEIGHT, STAMP)
    polygon, painted = merged.objects
    assert polygon["occluded"] is True
    assert "occluded" not in painted


def test_a_polygon_flag_change_keeps_the_provenance_and_none_keeps_the_stored_flags():
    ring = [[0.1, 0.1], [0.5, 0.1], [0.3, 0.6]]
    first = merge_shapes(
        (), [ShapeInput(None, "c001", POLYGON, points=ring, source="confirmed")], "a1", WIDTH, HEIGHT, STAMP
    )
    stored = first.objects
    flagged = ShapeInput("o1", "c001", POLYGON, points=ring, flags=frozenset({"difficult"}))
    later = "2026-12-05T10:00:00+00:00"
    changed = merge_shapes(stored, [flagged], "a1", WIDTH, HEIGHT, later).objects[0]
    assert (changed["difficult"], changed["source"], changed["at"]) == (True, "confirmed", STAMP)
    kept = merge_shapes(
        (changed,), [ShapeInput("o1", "c001", POLYGON, points=ring)], "a1", WIDTH, HEIGHT, later
    )
    assert kept.objects == (changed,)


def test_a_dataset_item_marks_a_difficult_polygon_only_when_asked(tmp_path):
    polygon = {
        "kind": "polygon",
        "id": "o2",
        "class": "c1",
        "points": [[0, 0], [1, 0], [0, 1]],
        "difficult": True,
    }
    plain = shape_dataset_item(tmp_path, "img1", [polygon], True, [])
    marked = shape_dataset_item(tmp_path, "img1", [polygon], True, [], flagged=True)
    assert plain is not None and "difficult" not in plain["objects"][0]
    assert marked is not None and marked["objects"][0]["difficult"] is True


def test_a_shape_keeps_its_track_and_loses_its_held_mark_when_edited_or_confirmed():
    ring = [[0.1, 0.1], [0.5, 0.1], [0.3, 0.6]]
    moved = [[0.2, 0.1], [0.5, 0.1], [0.3, 0.6]]
    new = merge_shapes(
        (), [ShapeInput(None, "c001", POLYGON, points=ring, track=3)], "a1", WIDTH, HEIGHT, STAMP
    )
    assert new.objects[0]["track"] == 3 and "interpolated" not in new.objects[0]
    held = ({**new.objects[0], "interpolated": True},)
    kept = merge_shapes(held, [ShapeInput("o1", "c001", POLYGON, points=ring)], "a1", WIDTH, HEIGHT, STAMP)
    assert kept.objects == held
    confirmed = merge_shapes(
        held, [ShapeInput("o1", "c001", POLYGON, points=ring, interpolated=False)], "a1", WIDTH, HEIGHT, STAMP
    ).objects[0]
    assert confirmed["track"] == 3 and "interpolated" not in confirmed
    edited = merge_shapes(held, [ShapeInput("o1", "c001", POLYGON, points=moved)], "a1", WIDTH, HEIGHT, STAMP)
    assert edited.objects[0]["track"] == 3 and "interpolated" not in edited.objects[0]
    untracked = merge_shapes(
        held, [ShapeInput("o1", "c001", POLYGON, points=ring, track=0)], "a1", WIDTH, HEIGHT, STAMP
    )
    assert "track" not in untracked.objects[0] and untracked.objects[0]["interpolated"] is True


def test_a_held_shape_is_counted_apart_and_left_out_of_the_dataset_view(tmp_path):
    ring = [[0, 0], [1, 0], [0, 1]]
    person = {"kind": POLYGON, "id": "o1", "class": "c1", "points": ring, "track": 1}
    held = {"kind": POLYGON, "id": "o2", "class": "c2", "points": ring, "track": 2, "interpolated": True}
    assert shape_held_counts([person, held]) == (("c2", 1),)
    line = shape_dataset_item(tmp_path, "img1", [person, held], True, [])
    assert line is not None and [item["class"] for item in line["objects"]] == ["c1"]
    assert line["complete"] is False
    assert shape_dataset_item(tmp_path, "img1", [held], False, []) is None
