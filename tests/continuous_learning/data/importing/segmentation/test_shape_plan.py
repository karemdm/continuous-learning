"""Tests of segmentation.shape_plan."""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from continuous_learning.core.errors_data import BoxFormatUnknown, ShapesNotFound
from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.core.errors_projects import TypeNotAvailable
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.formats.shape_scan import (
    COCO_RLE,
    RINGS,
    SHAPE_CROWD,
    SHAPE_EMPTY,
    SHAPE_INVALID,
    SHAPE_KIND,
    ImageShapes,
    RawShape,
    ShapeScan,
)
from continuous_learning.data.importing.segmentation import shape_import
from continuous_learning.data.importing.segmentation.shape_import import (
    run_import_shapes,
    submit_import_shapes,
)
from continuous_learning.data.importing.segmentation.shape_plan import (
    build_objects,
    build_shape_plan,
    build_shape_preview,
    detect_shape_format,
    reaches_outside,
    scan_shapes,
    without_specks,
)
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.labeling.shapes.mask_pixels import rle_encode
from continuous_learning.labeling.shapes.shapes import MASK, POLYGON
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.image_records import Candidate
from continuous_learning.projects.projects import Projects

WIDTH, HEIGHT = 60, 40

SEGMENTATION = "segmentation"

CELL_RECT = (4, 4, 24, 24)

DUST_RECT = (16, 10, 40, 30)


def rect_mask(x0, y0, x1, y1):
    mask = np.zeros((HEIGHT, WIDTH), dtype=bool)
    mask[y0:y1, x0:x1] = True
    return mask


def ring_mask():
    """A Cell with a hole, only expressible as a run-length or a mask."""
    mask = rect_mask(44, 4, 58, 36)
    mask[10:30, 48:54] = False
    return mask


def corners(x0, y0, x1, y1):
    return [x0, y0, x1, y0, x1, y1, x0, y1]


@pytest.fixture
def stack(tmp_path):
    with Workspace.open(tmp_path / "ws") as workspace:
        projects = Projects(workspace)
        images = Images(projects)
        labels = Labels(projects, images)
        images.add_removal_listener(labels.discard)
        classes = Classes(projects, labels.count_class)
        scheduler = Scheduler(workspace)
        scheduler.start()
        yield projects, images, labels, classes, scheduler
        scheduler.shutdown()


@pytest.fixture
def pid(stack):
    return stack[0].create("Cells", types=[SEGMENTATION, "detection"]).id


@pytest.fixture
def pictures(tmp_path, make_image):
    root = tmp_path / "set"
    make_image(root / "images" / "a.jpg", seed=1, size=(WIDTH, HEIGHT))
    make_image(root / "images" / "b.jpg", seed=2, size=(WIDTH, HEIGHT))
    return root


def write_coco(root):
    ring = rle_encode(ring_mask())
    data = {
        "images": [{"id": 1, "file_name": "a.jpg"}, {"id": 2, "file_name": "b.jpg"}],
        "annotations": [
            {"id": 3, "image_id": 1, "category_id": 1, "segmentation": ring},
            {"id": 1, "image_id": 1, "category_id": 1, "segmentation": [corners(*CELL_RECT)]},
            {"id": 2, "image_id": 1, "category_id": 2, "segmentation": [corners(*DUST_RECT)]},
        ],
        "categories": [{"id": 1, "name": "Cell"}, {"id": 2, "name": "Dust"}],
    }
    path = root / "ann.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def write_masks(root):
    pixels = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    pixels[rect_mask(*CELL_RECT)] = 1
    pixels[rect_mask(*DUST_RECT)] = 2
    pixels[ring_mask()] = 1
    Image.fromarray(pixels).save(root / "images" / "a.png")
    Image.fromarray(np.zeros((HEIGHT, WIDTH), dtype=np.uint8)).save(root / "images" / "b.png")
    (root / "classes.txt").write_text("background\nCell\nDust\n", encoding="utf-8")
    return root


def test_the_preview_counts_polygons_masks_and_unknown_names(stack, pid, pictures):
    classes = stack[0].get(pid).classes_of(SEGMENTATION)
    source = write_coco(pictures)
    preview = build_shape_preview(scan_shapes(source, "coco"), classes)
    assert (preview.images, preview.with_shapes, preview.without_shapes, preview.complete) == (2, 1, 1, 2)
    assert (preview.shapes, preview.polygons, preview.masks) == (3, 2, 1)
    assert [(group.name, group.shapes, group.images, group.known) for group in preview.groups] == [
        ("Cell", 2, 1, True),
        ("Dust", 1, 1, True),
    ]
    unlisted = build_shape_preview(scan_shapes(source, "coco"), classes, all_listed=False)
    assert unlisted.complete == 0
    masks = build_shape_preview(scan_shapes(write_masks(pictures), "masks"), classes)
    assert masks.names_file is not None and all(group.known for group in masks.groups)


def test_the_preview_of_mask_files_counts_each_part_as_the_import_stores_it(stack, pid, pictures):
    """Cell has two parts in the mask file: two objects are stored, as the preview says."""
    preview = build_shape_preview(scan_shapes(write_masks(pictures), "masks"), [])
    assert [(group.name, group.shapes, group.images) for group in preview.groups] == [
        ("Cell", 2, 1),
        ("Dust", 1, 1),
    ]
    assert (preview.shapes, preview.masks) == (3, 3)


def test_tiny_pieces_of_a_mask_value_are_left_out_and_counted(stack, pid, pictures):
    """One-pixel specks of Cell and Dust are artefacts: the preview counts them and no object is made."""
    write_masks(pictures)
    pixels = np.array(Image.open(pictures / "images" / "a.png"))
    pixels[HEIGHT - 1, WIDTH - 1] = 1
    pixels[HEIGHT - 1, 0] = 2
    Image.fromarray(pixels).save(pictures / "images" / "a.png")
    preview = build_shape_preview(scan_shapes(pictures, "masks"), [])
    assert [(group.name, group.shapes) for group in preview.groups] == [("Cell", 2), ("Dust", 1)]
    assert preview.specks == 2


def test_a_value_made_only_of_a_speck_keeps_its_largest_piece():
    speck = np.zeros((HEIGHT, WIDTH), dtype=bool)
    speck[0, 0] = True
    assert without_specks([speck], WIDTH * HEIGHT) == ([speck], 0)


def test_the_preview_counts_the_images_of_each_set_of_names_for_the_draw_of_what_teaches(tmp_path):
    """The preview gives the images of each set of names, which the draw uses."""
    square = ((0.1, 0.1), (0.4, 0.1), (0.4, 0.4))

    def image(name, *classes):
        shapes = [RawShape(item, RINGS, (square,)) for item in classes]
        return ImageShapes(Candidate(tmp_path / name, name, str(tmp_path)), (WIDTH, HEIGHT), shapes)

    scan = ShapeScan(
        "coco", [image("a.jpg", "Cell", "Dust"), image("b.jpg", "Cell", "Dust"), image("c.jpg", "Cell")]
    )
    preview = build_shape_preview(scan, [])
    cell, dust = preview.groups
    assert (cell.images, dust.images) == (3, 2)
    assert [(item.names, item.images) for item in preview.sets] == [(("Cell", "Dust"), 2), (("Cell",), 1)]


def test_a_value_the_names_file_does_not_have_is_unknown(stack, pid, pictures):
    write_masks(pictures)
    (pictures / "classes.txt").write_text("background\nCell\n", encoding="utf-8")
    preview = build_shape_preview(scan_shapes(pictures, "masks"), [])
    assert [(group.name, group.known) for group in preview.groups] == [("Cell", True), ("2", False)]


def crowd_scan(tmp_path):
    candidate = Candidate(tmp_path / "a.jpg", "a.jpg", str(tmp_path))
    crowd = RawShape("Cell", COCO_RLE, rle_encode(ring_mask()), (1.0,), crowd=True)
    plain = RawShape("Dust", RINGS, (((0.1, 0.1), (0.5, 0.1), (0.5, 0.5)),), (2.0,))
    return ShapeScan("coco", [ImageShapes(candidate, (WIDTH, HEIGHT), [crowd, plain], [SHAPE_KIND])])


def test_a_crowd_region_is_refused(tmp_path):
    scan = crowd_scan(tmp_path)
    by_name = {"cell": "c1", "dust": "c2"}
    (instance,) = build_shape_plan(scan, by_name, (), False, SEGMENTATION).images
    assert instance.refused == [SHAPE_KIND, SHAPE_CROWD] and len(instance.shapes) == 1
    assert not instance.complete  # a refused shape: objects of it are missing
    ignored = build_shape_plan(scan, {"cell": "c1", "dust": None}, (), False, SEGMENTATION)
    assert ignored.skipped == 1
    preview = build_shape_preview(scan, [])
    assert preview.refused == {SHAPE_KIND: 1, SHAPE_CROWD: 1} and preview.shapes == 1


def test_objects_refuse_empty_and_unfit_shapes_and_store_long_polygons_as_masks(tmp_path):
    outside = RawShape("x", RINGS, (((2.0, 2.0), (3.0, 2.0), (3.0, 3.0)),))
    unfit = RawShape("x", COCO_RLE, {"size": [1, 1], "counts": [1]})
    crowd = RawShape("x", COCO_RLE, rle_encode(ring_mask()), crowd=True)
    many = 10_001
    angles = np.linspace(0, 2 * np.pi, many, endpoint=False)
    circle = tuple((0.5 + 0.3 * np.cos(a), 0.5 + 0.3 * np.sin(a)) for a in angles)
    long_ring = RawShape("x", RINGS, (circle,))
    empty_rle = RawShape("x", COCO_RLE, rle_encode(np.zeros((HEIGHT, WIDTH), dtype=bool)))
    made = build_objects(
        [("c", outside), ("c", unfit), ("c", crowd), ("c", long_ring), ("c", empty_rle)],
        WIDTH,
        HEIGHT,
    )
    assert made.refused == [SHAPE_EMPTY, SHAPE_INVALID, SHAPE_CROWD, SHAPE_EMPTY]
    assert [item.kind for item in made.shapes] == [MASK]


def test_a_polygon_that_crosses_itself_is_kept(tmp_path):
    """A bow tie has no signed area, but it fills two triangles: it is not refused as empty."""
    bow_tie = RawShape("x", RINGS, (((0.1, 0.1), (0.6, 0.1), (0.1, 0.9), (0.6, 0.9)),))
    made = build_objects([("c", bow_tie)], WIDTH, HEIGHT)
    assert made.refused == [] and [item.kind for item in made.shapes] == [POLYGON]


def test_bad_requests_are_refused_before_the_job(stack, pid, pictures):
    _, images, labels, classes, scheduler = stack
    scan = scan_shapes(write_coco(pictures), "coco")
    with pytest.raises(InvalidRequest):
        submit_import_shapes(
            scheduler, images, labels, classes, pid, scan, [], False, {}, SEGMENTATION, purpose="x"
        )
    with pytest.raises(InvalidRequest):
        submit_import_shapes(
            scheduler, images, labels, classes, pid, scan, [], False, {}, SEGMENTATION, per_class=0
        )
    with pytest.raises(TypeNotAvailable):
        submit_import_shapes(scheduler, images, labels, classes, pid, scan, [], False, {}, "detection")
    with pytest.raises(BoxFormatUnknown):
        scan_shapes(pictures, "coco")
    with pytest.raises(BoxFormatUnknown):
        scan_shapes(Path(pictures / "ann.json"), "masks")
    with pytest.raises(BoxFormatUnknown):
        scan_shapes(pictures, "voc")


class StopWhileLabelling:
    """A job context that asks to stop once the first image was labelled."""

    def __init__(self):
        self.labelled = 0

    def progress(self, done, total, unit="images", phase=None):
        if unit == "labels":
            self.labelled = done

    def cancelled(self):
        return self.labelled >= 1


def test_the_job_can_be_cancelled_while_labelling(stack, pid, pictures, make_image, monkeypatch):
    monkeypatch.setattr(shape_import, "BULK_CHUNK", 1)  # a batch of one image, so the cancel comes between
    for number in range(3):
        make_image(pictures / "images" / f"c{number}.jpg", seed=10 + number, size=(WIDTH, HEIGHT))
    write_masks(pictures)
    for number in range(3):
        full = np.full((HEIGHT, WIDTH), 1, dtype=np.uint8)
        Image.fromarray(full).save(pictures / "images" / f"c{number}.png")
    _, images, labels, classes, _ = stack
    cell = classes.add(pid, "Cell", annotation_type=SEGMENTATION).id
    plan = build_shape_plan(scan_shapes(pictures, "masks"), {"cell": cell}, (), False, SEGMENTATION)
    result = run_import_shapes(images, labels, pid, plan, StopWhileLabelling())
    assert result["cancelled"] and result["labels"]["set"] == 2  # of the 5 images


def test_the_preview_counts_only_the_regions_the_import_keeps(tmp_path):
    """A polygon outside, a run-length of the wrong size and a crowd region are not counted."""
    square = ((0.1, 0.1), (0.5, 0.1), (0.5, 0.5), (0.1, 0.5))
    bad = [
        RawShape("Cell", RINGS, (((2.0, 2.0), (3.0, 2.0), (3.0, 3.0)),)),
        RawShape("Cell", RINGS, (((0.1, 0.1), (0.2, 0.2), (0.3, 0.3)),)),
        RawShape("Cell", COCO_RLE, {"size": [1, 1], "counts": [1]}),
        RawShape("Cell", RINGS, (square,), crowd=True),
    ]
    good = RawShape("Cell", RINGS, (square,))
    scan = ShapeScan(
        "coco",
        [
            ImageShapes(Candidate(tmp_path / "a.jpg", "a.jpg", str(tmp_path)), (WIDTH, HEIGHT), [*bad, good]),
            ImageShapes(Candidate(tmp_path / "b.jpg", "b.jpg", str(tmp_path)), (WIDTH, HEIGHT), bad[:1]),
        ],
    )
    preview = build_shape_preview(scan, [])
    assert (preview.shapes, preview.polygons, preview.masks) == (1, 1, 0)
    assert (preview.with_shapes, preview.complete) == (1, 0)
    assert preview.refused == {SHAPE_EMPTY: 3, SHAPE_INVALID: 1, SHAPE_CROWD: 1}


def test_the_preview_counts_the_polygons_the_import_clips_to_the_image(tmp_path):
    past = RawShape("Cell", RINGS, (((0.6, 0.6), (1.4, 0.6), (1.4, 0.9), (0.6, 0.9)),))
    inside = RawShape("Cell", RINGS, (((0.1, 0.1), (0.5, 0.1), (0.5, 1.0000005)),))  # on the edge by rounding
    assert reaches_outside(past) and not reaches_outside(inside)
    assert not reaches_outside(RawShape("Cell", COCO_RLE, {"size": [1, 1], "counts": [1]}))
    candidate = Candidate(tmp_path / "a.jpg", "a.jpg", str(tmp_path))
    scan = ShapeScan("coco", [ImageShapes(candidate, (WIDTH, HEIGHT), [past, inside])])
    assert build_shape_preview(scan, []).clipped == 1


def test_a_yolo_seg_folder_with_no_labelled_image_is_refused_not_imported_empty(tmp_path, make_image):
    labels = tmp_path / "labels"
    labels.mkdir()
    (labels / "a.txt").write_text("0 0.1 0.1 0.5 0.1 0.5 0.5\n", encoding="utf-8")
    with pytest.raises(ShapesNotFound):
        scan_shapes(labels, "yolo")
    make_image(tmp_path / "images" / "a.jpg", seed=1, size=(40, 30))
    assert len(scan_shapes(labels, "yolo", tmp_path / "images").images) == 1


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        (["a.txt", "a.jpg"], "yolo"),
        (["a.json"], "labelme"),
        (["a.png", "classes.txt"], "masks"),
        (["instances.json"], "masks"),
        (["a.txt", "a.json"], None),
        (["a.xml"], None),
        ([], None),
    ],
)
def test_the_format_of_a_folder_is_told_when_its_files_show_one(tmp_path, files, expected):
    for name in files:
        (tmp_path / name).write_text("0 0.1 0.1 0.5 0.1 0.5 0.5\n", encoding="utf-8")
    if expected is None:
        with pytest.raises(BoxFormatUnknown):
            detect_shape_format(tmp_path)
    else:
        assert detect_shape_format(tmp_path) == expected


def test_the_format_of_a_file_follows_its_suffix_unless_one_is_asked(tmp_path):
    assert detect_shape_format(tmp_path / "a.JSON") == "coco"
    assert detect_shape_format(tmp_path / "a.xml") == "cvat"
    assert detect_shape_format(tmp_path / "a.json", "labelme") == "labelme"
    with pytest.raises(BoxFormatUnknown):
        detect_shape_format(tmp_path / "a.csv")
