import io

import numpy as np
import pytest
from PIL import Image

from continuous_learning.core.errors import MaskInvalid, MaskTooLarge, ShapeDegenerate, ShapeInvalid
from continuous_learning.labeling import shapes as shapes_module
from continuous_learning.labeling.shapes import (
    MASK,
    POLYGON,
    Polygon,
    ShapeInput,
    as_imported,
    as_reference,
    class_map,
    clean_ring,
    decode_png,
    encode_png,
    inside,
    iou,
    kept_shape,
    mask_extent,
    mask_name,
    mask_paths,
    mask_to_polygons,
    merge_shapes,
    polygon_of,
    polygon_to_mask,
    rasterize,
    ring_area,
    rle_decode,
    rle_encode,
    shape_counts,
    shape_dataset_item,
    shape_signature,
    simplify,
    trace,
)

WIDTH, HEIGHT = 120, 80
STAMP = "2026-12-04T10:00:00+00:00"


def grid():
    return np.mgrid[:HEIGHT, :WIDTH]


def disc(cx, cy, radius):
    rows, cols = grid()
    return (cols - cx) ** 2 + (rows - cy) ** 2 < radius**2


FIXTURES = {
    "disc": disc(60, 40, 30),
    "small disc": disc(15, 15, 9),
    "ring": disc(60, 40, 35) & ~disc(60, 40, 14),
    "two parts": disc(25, 25, 15) | disc(90, 55, 20),
    "band": np.abs(grid()[1] - 1.4 * grid()[0]) < 9,
    "square": (grid()[0] >= 10) & (grid()[0] < 50) & (grid()[1] >= 30) & (grid()[1] < 70),
}


def fill(polygons):
    painted = np.zeros((HEIGHT, WIDTH), dtype=bool)
    for polygon in polygons:
        painted |= polygon_to_mask(polygon, WIDTH, HEIGHT)
    return painted


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_mask_to_polygon_to_mask_keeps_the_pixels(name):
    mask = FIXTURES[name]
    assert np.array_equal(fill(mask_to_polygons(mask, 0)), mask)
    assert iou(fill(mask_to_polygons(mask)), mask) > 0.98  # the default tolerance


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_polygon_to_mask_to_polygon_round_trip_keeps_iou_above_0_98(name):
    first = mask_to_polygons(FIXTURES[name])
    painted = fill(first)
    again = fill(mask_to_polygons(painted))
    assert iou(painted, again) > 0.98


def test_a_ring_has_one_hole_and_parts_are_largest_first():
    (ring,) = mask_to_polygons(FIXTURES["ring"])
    assert len(ring.holes) == 1
    big, small = mask_to_polygons(FIXTURES["two parts"])
    assert ring_area(big.points) > ring_area(small.points)


def test_pixels_touching_by_a_corner_are_separate_parts():
    mask = np.zeros((4, 4), dtype=bool)
    mask[1, 1] = mask[2, 2] = True
    rings = trace(mask)
    assert len(rings) == 2
    assert all(len(ring) == 4 and ring_area(ring) == 1.0 for ring in rings)
    assert trace(np.zeros((3, 3), dtype=bool)) == []


def test_mask_to_polygons_in_pixels_and_empty_mask():
    mask = np.zeros((4, 6), dtype=bool)
    mask[1:3, 2:5] = True
    (polygon,) = mask_to_polygons(mask, 0, relative=False)
    assert sorted(polygon.points) == [(2.0, 1.0), (2.0, 3.0), (5.0, 1.0), (5.0, 3.0)]
    assert mask_to_polygons(np.zeros((4, 6), dtype=bool)) == []


def test_rasterize_fills_by_pixel_centre_with_even_odd_holes():
    outer = [(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)]
    hole = [(1.0, 1.0), (3.0, 1.0), (3.0, 3.0), (1.0, 3.0)]
    filled = rasterize([outer, hole], 5, 5)
    assert int(filled.sum()) == 12
    assert not filled[2, 2] and filled[0, 0] and not filled[4, 4]
    assert rasterize([], 3, 2).shape == (2, 3)
    assert not rasterize([[(-5.0, -5.0), (20.0, -5.0), (20.0, -1.0)]], 3, 2).any()


def test_simplify_keeps_short_rings_and_drops_close_vertices():
    square = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
    assert simplify(square, 5.0) == square
    wavy = ((0.0, 0.0), (5.0, 0.1), (10.0, 0.0), (10.0, 10.0), (5.0, 9.9), (0.0, 10.0))
    assert len(simplify(wavy, 0.5)) == 4
    assert simplify(wavy, 0) == wavy
    flat = ((0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (3.0, 0.0), (4.0, 0.0))
    assert simplify(flat, 1.0) == flat  # nothing with an area would be left
    repeated = ((0.0, 0.0), (0.0, 0.0), (3.0, 0.0), (3.0, 3.0), (0.0, 0.0), (0.0, 3.0))
    assert len(simplify(repeated, 0.1)) >= 3


def test_inside_uses_even_odd():
    square = ((0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0))
    assert inside((2.0, 2.0), square)
    assert not inside((5.0, 2.0), square)


def test_clean_ring_clamps_rounds_and_checks():
    ring = clean_ring([[-0.1, 0.0], [0.5, 0.0], [0.5, 0.0], [0.5, 1.2], [-0.1, 0.0]], 0, WIDTH, HEIGHT)
    assert ring == ((0.0, 0.0), (0.5, 0.0), (0.5, 1.0))
    for bad in ("abc", [[0.1, 0.2, 0.3]], [[0.1, "x"]], [[0.1, float("nan")]], [1, 2, 3]):
        with pytest.raises(ShapeInvalid):
            clean_ring(bad, 3, WIDTH, HEIGHT)
    with pytest.raises(ShapeDegenerate):
        clean_ring([[0.1, 0.1], [0.2, 0.2]], 0, WIDTH, HEIGHT)
    with pytest.raises(ShapeDegenerate):
        clean_ring([[0.1, 0.1], [0.2, 0.2], [0.3, 0.3]], 0, WIDTH, HEIGHT)


def test_clean_ring_refuses_too_many_points(monkeypatch):
    monkeypatch.setattr(shapes_module, "POINTS_MAX", 3)
    with pytest.raises(ShapeInvalid):
        clean_ring([[0, 0], [1, 0], [1, 1], [0, 1]], 0, WIDTH, HEIGHT)


def test_rle_round_trip_and_coco_order():
    mask = np.array([[0, 1], [1, 1]], dtype=bool)
    rle = rle_encode(mask)
    assert rle == {"size": [2, 2], "counts": [1, 3]}  # column-major: 0, 1, 1, 1
    assert np.array_equal(rle_decode(rle, 2, 2), mask)
    assert rle_encode(np.ones((1, 2), dtype=bool))["counts"] == [0, 2]
    assert rle_encode(np.zeros((0, 2), dtype=bool))["counts"] == []
    for name, mask in FIXTURES.items():
        assert np.array_equal(rle_decode(rle_encode(mask), WIDTH, HEIGHT), mask), name


@pytest.mark.parametrize(
    "rle",
    [
        None,
        {"size": [3, 2], "counts": [4]},
        {"size": [2, 2], "counts": "abc"},
        {"size": [2, 2], "counts": [1, -1, 4]},
        {"size": [2, 2], "counts": [1.5, 2.5]},
        {"size": [2, 2], "counts": [1, 2]},
        {"size": [2, 2], "counts": 4},
    ],
)
def test_rle_decode_refuses_bad_run_lengths(rle):
    with pytest.raises(MaskInvalid):
        rle_decode(rle, 2, 2, 7)


def test_png_round_trip_is_1_bit():
    mask = FIXTURES["ring"]
    data = encode_png(mask)
    with Image.open(io.BytesIO(data)) as image:
        assert image.mode == "1"
    assert np.array_equal(decode_png(data, WIDTH, HEIGHT), mask)


def png_of(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_decode_png_reads_grey_colour_palette_and_transparency():
    grey = np.zeros((2, 3), dtype=np.uint8)
    grey[0, 1] = 255
    assert decode_png(png_of(Image.fromarray(grey)), 3, 2).sum() == 1
    rgba = np.zeros((2, 3, 4), dtype=np.uint8)
    rgba[1, 2] = (200, 0, 0, 255)
    rgba[0, 0] = (200, 0, 0, 0)  # transparent: not set
    assert decode_png(png_of(Image.fromarray(rgba)), 3, 2).tolist() == [[False] * 3, [False, False, True]]
    rgb = np.zeros((2, 3, 3), dtype=np.uint8)
    rgb[0, 0] = (0, 0, 9)
    assert decode_png(png_of(Image.fromarray(rgb)), 3, 2).sum() == 1
    palette = Image.fromarray(grey).convert("P")
    assert decode_png(png_of(palette), 3, 2).sum() == 1


def test_decode_png_refuses_other_sizes_formats_and_large_files(monkeypatch):
    data = encode_png(np.ones((2, 3), dtype=bool))
    with pytest.raises(MaskInvalid):
        decode_png(data, 4, 2)
    with pytest.raises(MaskInvalid):
        decode_png(b"not a png", 3, 2)
    buffer = io.BytesIO()
    Image.new("L", (3, 2)).save(buffer, format="BMP")
    with pytest.raises(MaskInvalid):
        decode_png(buffer.getvalue(), 3, 2)
    monkeypatch.setattr(shapes_module, "MASK_BYTES_MAX", 10)
    with pytest.raises(MaskTooLarge):
        decode_png(data, 3, 2)


def test_mask_name_and_extent():
    mask = np.zeros((4, 8), dtype=bool)
    mask[1:3, 2:4] = True
    assert mask_name("o3", mask) == mask_name("o3", mask.copy())
    assert mask_name("o3", mask) != mask_name("o3", ~mask)
    assert mask_name("o3", mask).startswith("o3-") and mask_name("o3", mask).endswith(".png")
    assert mask_extent(mask) == ([0.25, 0.25, 0.25, 0.5], 0.125)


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


def test_polygon_of_and_kept_shape():
    item = {"id": "o1", "kind": POLYGON, "class": "c001", "points": [[0, 0], [1, 0], [1, 1]], "holes": []}
    assert polygon_of(item) == Polygon(((0.0, 0.0), (1.0, 0.0), (1.0, 1.0)), ())
    assert kept_shape(item) == ShapeInput("o1", "c001", POLYGON, points=item["points"], holes=[])
    assert kept_shape({"id": "o2", "kind": MASK, "class": "c001"}) == ShapeInput("o2", "c001", MASK)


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
