"""The files of an export with polygons and masks, and the round trip through the import.

The COCO file of an export is read back with the COCO API (pycocotools), which does not share code with the
writer; the other formats are read by the importers and by small independent readers.
"""

import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest
from PIL import Image
from pycocotools import mask as coco_mask
from pycocotools.coco import COCO

from continuous_learning.core.errors_data import ExportFormatType
from continuous_learning.core.errors_projects import DamagedFile
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.export.dataset_export import submit_export
from continuous_learning.data.export.plan import ExportOptions, plan_export
from continuous_learning.data.formats import coco as coco_format
from continuous_learning.data.formats.boxes import label_path
from continuous_learning.data.formats.coco import coco_shapes_text
from continuous_learning.data.formats.cvat import cvat_shapes_text
from continuous_learning.data.formats.masks import binary_pngs, class_png, instance_png
from continuous_learning.data.formats.shapes import (
    FORMATS,
    OUTLINE_IOU,
    ShapeImage,
    ShapeItem,
    mask_outlines,
    multipart_count,
    overlap_count,
    shape_mask,
)
from continuous_learning.data.formats.yolo import yolo_lines, yolo_shapes_label
from continuous_learning.data.importing.classification.labeled_names import NEW
from continuous_learning.data.importing.classification.labeled_plan import ClassChoice
from continuous_learning.data.importing.segmentation.shape_import import submit_import_shapes
from continuous_learning.data.importing.segmentation.shape_plan import scan_shapes
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.labeling.shapes.geometry import polygon_to_mask, rasterize
from continuous_learning.labeling.shapes.mask_files import resolve
from continuous_learning.labeling.shapes.mask_pixels import decode_png, encode_png, iou, rle_encode
from continuous_learning.labeling.shapes.shapes import MASK, POLYGON, polygon_of
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.project_models import ProjectClass
from continuous_learning.projects.projects import Projects

WAIT = 30
WIDTH, HEIGHT = 60, 40
SEGMENTATION = "segmentation"
CLASSES = [
    ProjectClass("c001", "Cell", "#ff0000", SEGMENTATION),
    ProjectClass("c002", "Dust", "#00ff00", SEGMENTATION),
]
SQUARE = ((0.1, 0.2), (0.5, 0.2), (0.5, 0.6), (0.1, 0.6))
HOLE = ((0.2, 0.3), (0.4, 0.3), (0.4, 0.5), (0.2, 0.5))


def rect_mask(x0, y0, x1, y1):
    mask = np.zeros((HEIGHT, WIDTH), dtype=bool)
    mask[y0:y1, x0:x1] = True
    return mask


SQUARE_PIXELS = rect_mask(6, 8, 30, 24) & ~rect_mask(12, 12, 24, 20)  # SQUARE without HOLE


def ring_mask():
    mask = rect_mask(44, 4, 58, 36)
    mask[10:30, 48:54] = False
    return mask


def corners(x0, y0, x1, y1):
    return [x0, y0, x1, y0, x1, y1, x0, y1]


def decoded(rle):
    """Decode an uncompressed COCO run-length with the COCO API.

    Args:
        rle: The run-length as written in annotations.json (size and counts).

    Returns:
        The boolean mask, height by width.
    """
    height, width = rle["size"]
    return coco_mask.decode(coco_mask.frPyObjects(rle, height, width)).astype(bool)


@pytest.fixture
def mask_file(tmp_path):
    path = tmp_path / "ring.png"
    path.write_bytes(encode_png(ring_mask()))
    return path


def test_the_formats_of_shapes():
    assert FORMATS == ("coco", "yolo", "cvat", "masks", "mask_classes", "labelme")


def test_a_polygon_gives_its_pixels_and_a_mask_its_file(mask_file):
    polygon = ShapeItem(0, POLYGON, SQUARE, (HOLE,))
    assert (shape_mask(polygon, WIDTH, HEIGHT) == SQUARE_PIXELS).all()
    assert (shape_mask(ShapeItem(1, MASK, png=mask_file), WIDTH, HEIGHT) == ring_mask()).all()


def test_a_mask_that_cannot_be_read_is_a_damaged_file(tmp_path):
    for item in (ShapeItem(0, MASK), ShapeItem(0, MASK, png=tmp_path / "gone.png")):
        with pytest.raises(DamagedFile):
            shape_mask(item, WIDTH, HEIGHT)


def test_coco_writes_polygons_in_pixels_and_runs_for_holes_and_masks(mask_file):
    images = [
        ShapeImage(
            "a.jpg",
            WIDTH,
            HEIGHT,
            [
                ShapeItem(0, POLYGON, SQUARE),
                ShapeItem(1, POLYGON, SQUARE, (HOLE,)),
                ShapeItem(1, MASK, png=mask_file),
            ],
            True,
            True,
        ),
        ShapeImage("b.jpg", WIDTH, HEIGHT, (), True, True),
        ShapeImage("c.jpg", WIDTH, HEIGHT),
    ]
    data = json.loads(coco_shapes_text(images, CLASSES, "Cells"))
    assert [item["file_name"] for item in data["images"]] == ["a.jpg", "b.jpg"]  # c.jpg is still to label
    assert data["categories"] == [{"id": 1, "name": "Cell"}, {"id": 2, "name": "Dust"}]
    plain, holed, masked = data["annotations"]
    assert plain["segmentation"] == [[6.0, 8.0, 30.0, 8.0, 30.0, 24.0, 6.0, 24.0]]
    assert plain["bbox"] == [6.0, 8.0, 24.0, 16.0] and plain["area"] == 384.0 and plain["iscrowd"] == 0
    assert holed["category_id"] == 2 and isinstance(holed["segmentation"], dict)
    assert (decoded(holed["segmentation"]) == SQUARE_PIXELS).all()
    assert holed["area"] == int(decoded(holed["segmentation"]).sum())
    assert holed["bbox"] == [6, 8, 24, 16]
    assert (decoded(masked["segmentation"]) == ring_mask()).all()
    assert masked["bbox"] == [44, 4, 14, 32] and masked["area"] == int(ring_mask().sum())
    assert [item["id"] for item in data["annotations"]] == [1, 2, 3]


def test_coco_bbox_of_an_empty_mask_is_zero(tmp_path):
    empty = tmp_path / "empty.png"
    empty.write_bytes(encode_png(np.zeros((HEIGHT, WIDTH), dtype=bool)))
    data = json.loads(
        coco_shapes_text([ShapeImage("a.jpg", WIDTH, HEIGHT, [ShapeItem(0, MASK, png=empty)])], CLASSES, "x")
    )
    assert data["annotations"][0]["bbox"] == [0, 0, 0, 0] and data["annotations"][0]["area"] == 0


def test_yolo_writes_the_outline_and_a_seam_for_each_hole(mask_file):
    flat = ShapeItem(1, POLYGON, SQUARE)
    (line,) = yolo_lines(flat, WIDTH, HEIGHT)
    assert line == "1 0.1 0.2 0.5 0.2 0.5 0.6 0.1 0.6"
    holed = yolo_lines(ShapeItem(0, POLYGON, SQUARE, (HOLE,)), WIDTH, HEIGHT)
    assert len(holed) == 1
    numbers = [float(value) for value in holed[0].split()[1:]]
    ring = list(zip(numbers[0::2], numbers[1::2], strict=True))
    assert len(ring) == 10  # 4 + 4 + the two ends of the seam
    seamed = rasterize([[(x * WIDTH, y * HEIGHT) for x, y in ring]], WIDTH, HEIGHT)
    assert (seamed == SQUARE_PIXELS).all()  # the seam fills the same pixels as the hole
    masked = yolo_lines(ShapeItem(1, MASK, png=mask_file), WIDTH, HEIGHT)
    assert len(masked) == 1 and masked[0].startswith("1 ")


def test_yolo_writes_a_line_per_part_of_a_mask_and_an_empty_file_only_for_a_complete_image(tmp_path):
    two = rect_mask(2, 2, 10, 10) | rect_mask(30, 20, 40, 30)
    path = tmp_path / "two.png"
    path.write_bytes(encode_png(two))
    parts = yolo_shapes_label(ShapeImage("a.jpg", WIDTH, HEIGHT, [ShapeItem(0, MASK, png=path)], True, True))
    assert parts is not None and len(parts.splitlines()) == 2 and parts.endswith("\n")
    assert yolo_shapes_label(ShapeImage("b.jpg", WIDTH, HEIGHT, (), True, True)) == ""
    assert yolo_shapes_label(ShapeImage("c.jpg", WIDTH, HEIGHT, (), False, False)) is None
    assert label_path(ShapeImage("a.b.jpg", WIDTH, HEIGHT)).as_posix() == "labels/a.b.txt"


def test_the_masks_with_several_parts_and_the_objects_under_a_later_one_are_counted(tmp_path):
    two = tmp_path / "two.png"
    two.write_bytes(encode_png(rect_mask(2, 2, 10, 10) | rect_mask(30, 20, 40, 30)))
    one = tmp_path / "one.png"
    one.write_bytes(encode_png(rect_mask(5, 5, 20, 20)))
    square = ShapeItem(0, POLYGON, SQUARE)
    layers = [ShapeItem(0, MASK, png=two), ShapeItem(1, MASK, png=one), square]
    image = ShapeImage("a.jpg", WIDTH, HEIGHT, layers)
    assert multipart_count(image) == 1
    assert overlap_count(image) == 2  # the first two objects are both under the square, the square is on top
    far = tmp_path / "far.png"
    far.write_bytes(encode_png(rect_mask(45, 2, 55, 8)))
    apart = ShapeImage("b.jpg", WIDTH, HEIGHT, [ShapeItem(0, MASK, png=two), ShapeItem(0, MASK, png=far)])
    assert overlap_count(apart) == 0
    assert overlap_count(ShapeImage("c.jpg", WIDTH, HEIGHT)) == 0


def blob(width=640, height=480):
    y, x = np.mgrid[0:height, 0:width]
    angle = np.arctan2(y - height / 2, x - width / 2)
    return np.hypot(x - width / 2, (y - height / 2) / 1.4) < 150 + 20 * np.sin(5 * angle)


def filled_iou(polygons, mask):
    height, width = mask.shape
    rings = [ring for polygon in polygons for ring in (polygon.points, *polygon.holes)]
    filled = rasterize([[(x * width, y * height) for x, y in ring] for ring in rings], width, height)
    return (filled & mask).sum() / (filled | mask).sum()


@pytest.mark.parametrize("name", ["blob", "small", "thin", "holed"])
def test_mask_outlines_are_simplified_while_they_keep_the_pixels(name):
    y, x = np.mgrid[0:480, 0:640]
    masks = {
        "blob": blob(),
        "small": np.hypot(x - 50, y - 50) < 12,
        "thin": (abs(y - 0.5 * x - 50) < 3) & (x > 100) & (x < 500),
        "holed": blob() & ~(np.hypot(x - 320, y - 240) < 40),
    }
    mask = masks[name]
    simple = mask_outlines(mask)
    exact = mask_outlines(mask, exact=True)
    assert filled_iou(simple, mask) >= OUTLINE_IOU and filled_iou(exact, mask) == 1.0
    assert sum(len(p.points) for p in simple) <= sum(len(p.points) for p in exact)
    assert mask_outlines(np.zeros((4, 4), dtype=bool)) == []


def test_yolo_writes_a_short_outline_of_a_mask_unless_exact(tmp_path):
    path = tmp_path / "blob.png"
    path.write_bytes(encode_png(blob()))
    (short,) = yolo_lines(ShapeItem(0, MASK, png=path), 640, 480)
    (exact,) = yolo_lines(ShapeItem(0, MASK, png=path, exact=True), 640, 480)
    assert len(short.split()) * 5 < len(exact.split())


# ---------- the job, and the round trip through the import ----------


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
def source(tmp_path, make_image):
    """A COCO folder: image a with two polygons and a ring (a mask), image b complete with no object."""
    root = tmp_path / "set"
    for name, seed in (("a.jpg", 1), ("b.jpg", 2)):
        make_image(root / name, seed=seed, size=(WIDTH, HEIGHT))
    box = [4, 4, 24, 24]
    dust = [16, 10, 40, 30]
    data = {
        "images": [{"id": 1, "file_name": "a.jpg"}, {"id": 2, "file_name": "b.jpg"}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "segmentation": [corners(*box)]},
            {"id": 2, "image_id": 1, "category_id": 2, "segmentation": [corners(*dust)]},
            {"id": 3, "image_id": 1, "category_id": 1, "segmentation": rle_encode(ring_mask())},
        ],
        "categories": [{"id": 1, "name": "Cell"}, {"id": 2, "name": "Dust"}],
    }
    (root / "ann.json").write_text(json.dumps(data), encoding="utf-8")
    return root


def import_into(stack, pid, source_path, fmt, annotation_type):
    _, images, labels, classes, scheduler = stack
    scan = scan_shapes(source_path, fmt)
    choices = [ClassChoice("Cell", NEW), ClassChoice("Dust", NEW)]
    job = submit_import_shapes(
        scheduler, images, labels, classes, pid, scan, choices, False, {"source": "shapes"}, annotation_type
    )
    assert scheduler.wait(job.id, WAIT).state == "done"


def export(stack, pid, folder, **options):
    _, images, labels, _, scheduler = stack
    job = submit_export(scheduler, images, labels, pid, folder, ExportOptions(**options))
    return scheduler.wait(job.id, WAIT)


def stored(stack, pid, annotation_type):
    """``{image name: sorted [(class name, mask)]}`` of the labelled images and the names marked complete."""
    projects, images, labels, _, _ = stack
    names = {item.id: item.name for item in projects.get(pid).classes_of(annotation_type)}
    found, complete = {}, set()
    for image_id, record in images.load(pid).items():
        label = labels.get(pid, image_id, annotation_type=annotation_type)
        if label.state == "unlabeled":
            continue
        masks = []
        for item in label.objects:
            if item["kind"] == POLYGON:
                mask = polygon_to_mask(polygon_of(item), WIDTH, HEIGHT)
            else:
                path = resolve(projects.path_of(pid), image_id, item["png"])
                mask = decode_png(path.read_bytes(), WIDTH, HEIGHT)
            masks.append((names[item["class"]], mask))
        found[record.name] = sorted(masks, key=lambda pair: (pair[0], int(pair[1].sum())))
        if label.complete:
            complete.add(record.name)
    return found, complete


@pytest.fixture
def instances(stack, source):
    pid = stack[0].create("Cells", types=[SEGMENTATION]).id
    import_into(stack, pid, source / "ann.json", "coco", SEGMENTATION)
    return pid


@pytest.mark.parametrize("fmt", ["coco", "yolo", "labelme"])
def test_exporting_and_importing_again_gives_the_same_pixels(stack, tmp_path, instances, fmt):
    done = export(stack, instances, tmp_path / "out", annotation_type=SEGMENTATION, format=fmt)
    assert done.state == "done" and done.result["layout"] == fmt
    assert done.result["counts"]["images"] == 2 and done.result["counts"]["shapes"] == 3
    again = stack[0].create("Again", types=[SEGMENTATION]).id
    root = tmp_path / "out"
    import_into(stack, again, root / "annotations.json" if fmt == "coco" else root, fmt, SEGMENTATION)
    before, before_complete = stored(stack, instances, SEGMENTATION)
    after, after_complete = stored(stack, again, SEGMENTATION)
    assert set(before) == {"a.jpg", "b.jpg"} and before["b.jpg"] == []
    assert (set(after), after_complete) == (set(before), before_complete)
    for name in before:
        assert [cls for cls, _ in after[name]] == [cls for cls, _ in before[name]]
        for (_, first), (_, second) in zip(before[name], after[name], strict=True):
            assert iou(first, second) > 0.99
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["format"] == fmt and manifest["type"] == SEGMENTATION
    assert manifest["counts"]["shapes"] == 3 and "boxes" not in manifest["counts"]
    assert sum(item["shapes"] for item in manifest["classes"]) == 3
    expected = {"coco": "annotations.json", "yolo": "labels", "labelme": "annotations"}
    assert manifest["files"]["labels"] == expected[fmt]


def test_the_coco_file_of_an_export_is_read_by_the_coco_api(stack, tmp_path, instances):
    export(stack, instances, tmp_path / "out", annotation_type=SEGMENTATION, format="coco")
    coco = COCO(str(tmp_path / "out" / "annotations.json"))
    assert coco.imgs[1]["file_name"] == "a.jpg"
    assert [cat["name"] for cat in coco.loadCats(coco.getCatIds())] == ["Cell", "Dust"]
    masks = [coco.annToMask(ann).astype(bool) for ann in coco.loadAnns(coco.getAnnIds(imgIds=[1]))]
    assert len(masks) == 3 and not coco.getAnnIds(imgIds=[2])
    assert any((mask == ring_mask()).all() for mask in masks)
    assert any(iou(mask, rect_mask(4, 4, 24, 24)) > 0.9 for mask in masks)


def test_the_images_are_flat_and_an_export_can_be_limited_to_the_labelled_ones(stack, tmp_path, instances):
    done = export(
        stack, instances, tmp_path / "out", annotation_type=SEGMENTATION, format="yolo", scope="labeled"
    )
    assert done.state == "done"
    root = tmp_path / "out"
    assert sorted(path.name for path in (root / "images").iterdir()) == ["a.jpg", "b.jpg"]
    assert (root / "labels" / "b.txt").read_text(encoding="utf-8") == ""  # complete: No object
    assert (root / "classes.txt").read_text(encoding="utf-8") == "Cell\nDust\n"
    assert "names:" in (root / "data.yaml").read_text(encoding="utf-8")


def test_exact_outlines_reach_the_masks_of_the_plan(stack, instances):
    _, images, labels, _, _ = stack
    for exact in (False, True):
        options = ExportOptions(annotation_type=SEGMENTATION, format="yolo", exact_outlines=exact)
        masks = [s for item in plan_export(images, labels, instances, options).items for s in item.shapes]
        assert {item.exact for item in masks if item.kind == MASK} == {exact}


def test_an_unknown_format_for_shapes_is_refused(stack, instances):
    _, images, labels, _, _ = stack
    for wanted in ("", "voc"):
        with pytest.raises(ExportFormatType):
            plan_export(images, labels, instances, ExportOptions(annotation_type=SEGMENTATION, format=wanted))


def explode(*args, **kwargs):
    raise DamagedFile(Path("gone.png"))


def test_a_failed_write_leaves_nothing_of_a_shape_export(stack, tmp_path, instances, monkeypatch):
    monkeypatch.setattr(coco_format, "coco_shapes_text", explode)
    done = export(stack, instances, tmp_path / "out", annotation_type=SEGMENTATION, format="coco")
    assert done.state == "failed" and not (tmp_path / "out").exists()


def read_png(path):
    with Image.open(path) as image:
        return np.asarray(image).astype(int)


def test_a_semantic_export_writes_the_class_of_each_pixel_and_imports_back(stack, tmp_path, source):
    pid = stack[0].create("Regions", types=[SEGMENTATION]).id
    import_into(stack, pid, source / "ann.json", "coco", SEGMENTATION)
    done = export(
        stack, pid, tmp_path / "out", annotation_type=SEGMENTATION, format="masks", output="semantic"
    )
    assert done.state == "done" and done.result["layout"] == "masks"
    root = tmp_path / "out"
    assert (root / "classes.txt").read_text(encoding="utf-8") == "background\nCell\nDust\n"
    assert not (root / "instances.json").exists()
    values = read_png(root / "masks" / "a.png")
    assert set(np.unique(values)) == {0, 1, 2} and (values[10:12, 17:20] == 2).all()  # Dust wins the overlap
    assert (read_png(root / "masks" / "b.png") == 0).all()  # No object
    again = stack[0].create("Again", types=[SEGMENTATION]).id
    import_into(stack, again, root, "masks", SEGMENTATION)
    after, after_complete = stored(stack, again, SEGMENTATION)
    assert after_complete == {"a.jpg", "b.jpg"}
    for number, name in ((1, "Cell"), (2, "Dust")):
        union = np.zeros(values.shape, dtype=bool)
        for cls, mask in after["a.jpg"]:
            union |= mask if cls == name else False
        assert (union == (values == number)).all()  # each class comes back as its pixels, one object per part


def test_an_instance_export_writes_object_ids_and_the_class_of_each(stack, tmp_path, instances):
    done = export(stack, instances, tmp_path / "out", annotation_type=SEGMENTATION, format="masks")
    assert done.state == "done" and done.result["counts"]["shapes"] == 3
    root = tmp_path / "out"
    values = read_png(root / "masks" / "a.png")
    assert set(np.unique(values)) == {0, 1, 2, 3}
    table = json.loads((root / "instances.json").read_text(encoding="utf-8"))
    assert table["masks/a.png"] == [
        {"id": 1, "class": "Cell"},
        {"id": 2, "class": "Dust"},
        {"id": 3, "class": "Cell"},
    ]
    assert (values == 3).sum() == int(ring_mask().sum())
    assert done.result["counts"]["overlapping"] == 1  # the Cell box is under the Dust box
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["counts"]["overlapping"] == 1


@pytest.mark.parametrize("fmt", ["coco", "yolo", "cvat", "mask_classes", "labelme"])
def test_the_counts_of_a_format_that_keeps_everything_say_nothing_was_lost(stack, tmp_path, instances, fmt):
    output = "semantic" if fmt == "mask_classes" else "instance"
    done = export(stack, instances, tmp_path / "out", annotation_type=SEGMENTATION, format=fmt, output=output)
    assert done.state == "done"
    assert "overlapping" not in done.result["counts"] and "multipart" not in done.result["counts"]


def test_one_binary_mask_per_class_and_image(stack, tmp_path, instances):
    done = export(
        stack,
        instances,
        tmp_path / "out",
        annotation_type=SEGMENTATION,
        format="mask_classes",
        output="semantic",
    )
    assert done.state == "done"
    root = tmp_path / "out"
    cell = read_png(root / "masks" / "Cell" / "a.png")
    assert set(np.unique(cell)) == {0, 255} and ((cell == 255) >= ring_mask()).all()
    assert (read_png(root / "masks" / "Dust" / "a.png") == 255).sum() == 24 * 20
    assert not (root / "masks" / "Cell" / "b.png").exists()  # no object: no file
    assert (root / "classes.txt").is_file()


def test_more_than_255_objects_make_a_16_bit_png(tmp_path):
    items = [ShapeItem(0, POLYGON, ((0.0, 0.0), (0.2, 0.0), (0.2, 0.2)))] * 300
    made = instance_png(ShapeImage("a.jpg", WIDTH, HEIGHT, items, True, True))
    path = tmp_path / "wide.png"
    path.write_bytes(made[1])
    with Image.open(path) as image:
        assert image.mode in ("I;16", "I")
    assert len(made[2]) == 300 and instance_png(ShapeImage("c.jpg", WIDTH, HEIGHT)) is None
    assert class_png(ShapeImage("c.jpg", WIDTH, HEIGHT)) is None
    assert binary_pngs(ShapeImage("c.jpg", WIDTH, HEIGHT), ["Cell"]) == []


def test_instance_ids_import_back_as_the_objects_that_were_painted(stack, tmp_path, instances):
    export(stack, instances, tmp_path / "out", annotation_type=SEGMENTATION, format="masks")
    root = tmp_path / "out"
    painted = read_png(root / "masks" / "a.png")
    table = json.loads((root / "instances.json").read_text(encoding="utf-8"))["masks/a.png"]
    expected = sorted((row["class"], int((painted == row["id"]).sum())) for row in table)
    again = stack[0].create("Again", types=[SEGMENTATION]).id
    import_into(stack, again, root, "masks", SEGMENTATION)
    after, after_complete = stored(stack, again, SEGMENTATION)
    assert after_complete == {"a.jpg", "b.jpg"} and after["b.jpg"] == []
    assert sorted((cls, int(mask.sum())) for cls, mask in after["a.jpg"]) == expected


def test_binary_masks_per_class_import_back_with_the_overlap_kept(stack, tmp_path, instances):
    export(
        stack,
        instances,
        tmp_path / "out",
        annotation_type=SEGMENTATION,
        format="mask_classes",
        output="semantic",
    )
    again = stack[0].create("Again", types=[SEGMENTATION]).id
    import_into(stack, again, tmp_path / "out", "masks", SEGMENTATION)
    before, _ = stored(stack, instances, SEGMENTATION)
    after, _ = stored(stack, again, SEGMENTATION)
    assert set(after) == {"a.jpg"}  # b has no object: no file, so no image to import
    assert [cls for cls, _ in after["a.jpg"]] == [cls for cls, _ in before["a.jpg"]]
    for (_, first), (_, second) in zip(before["a.jpg"], after["a.jpg"], strict=True):
        assert (first == second).all()


def test_cvat_writes_polygons_and_runs_for_holes_and_masks(mask_file):
    image = ShapeImage(
        "a.jpg",
        WIDTH,
        HEIGHT,
        [
            ShapeItem(0, POLYGON, SQUARE),
            ShapeItem(1, POLYGON, SQUARE, (HOLE,)),
            ShapeItem(1, MASK, png=mask_file),
        ],
        True,
        True,
    )
    text = cvat_shapes_text(
        [image, ShapeImage("b.jpg", WIDTH, HEIGHT, (), True, True), ShapeImage("c.jpg", WIDTH, HEIGHT)],
        CLASSES,
        "Cells",
        "2026-12-01T10:00:00+00:00",
    )
    root = ElementTree.fromstring(text)
    kinds = [item.text for item in root.findall("./meta/task/labels/label/type")]
    assert kinds == ["polygon", "polygon"]
    first, second = root.findall("image")  # c.jpg is still to label
    assert second.findall("*") == []
    polygon = first.find("polygon")
    assert polygon.attrib["points"] == "6,8;30,8;30,24;6,24" and polygon.attrib["label"] == "Cell"
    masks = first.findall("mask")
    assert [item.attrib["label"] for item in masks] == ["Dust", "Dust"]
    ring = masks[1].attrib
    assert (ring["left"], ring["top"], ring["width"], ring["height"]) == ("44", "4", "14", "32")
    runs = [int(item) for item in ring["rle"].split(",")]
    assert sum(runs) == 14 * 32
    box = np.repeat(np.arange(len(runs)) % 2 == 1, runs).reshape((32, 14))
    assert (box == ring_mask()[4:36, 44:58]).all()


def test_cvat_cuts_an_empty_mask_to_the_whole_image(tmp_path):
    empty = tmp_path / "empty.png"
    empty.write_bytes(encode_png(np.zeros((HEIGHT, WIDTH), dtype=bool)))
    image = ShapeImage("a.jpg", WIDTH, HEIGHT, [ShapeItem(0, MASK, png=empty)])
    mask = ElementTree.fromstring(cvat_shapes_text([image], CLASSES, "x", "now")).find("./image/mask")
    assert mask.attrib["rle"] == str(WIDTH * HEIGHT) and mask.attrib["width"] == str(WIDTH)


def test_exporting_cvat_and_importing_again_gives_the_same_pixels(stack, tmp_path, instances):
    done = export(stack, instances, tmp_path / "out", annotation_type=SEGMENTATION, format="cvat")
    assert done.state == "done" and done.result["counts"]["shapes"] == 3
    root = tmp_path / "out"
    again = stack[0].create("Again", types=[SEGMENTATION]).id
    import_into(stack, again, root / "annotations.xml", "cvat", SEGMENTATION)
    before, before_complete = stored(stack, instances, SEGMENTATION)
    after, after_complete = stored(stack, again, SEGMENTATION)
    assert (set(after), after_complete) == (set(before), before_complete)
    for name in before:
        assert [cls for cls, _ in after[name]] == [cls for cls, _ in before[name]]
        for (_, first), (_, second) in zip(before[name], after[name], strict=True):
            assert (first == second).all()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["files"]["labels"] == "annotations.xml"


def test_a_polygon_with_flags_writes_them_to_coco_and_cvat_and_one_without_writes_none():
    ring = ((0.1, 0.1), (0.5, 0.1), (0.3, 0.6))
    image = ShapeImage(
        "a.jpg",
        WIDTH,
        HEIGHT,
        [
            ShapeItem(0, POLYGON, ring, flags=frozenset({"occluded", "truncated"})),
            ShapeItem(0, POLYGON, ring),
        ],
    )
    first, second = json.loads(coco_shapes_text([image], CLASSES, "x"))["annotations"]
    assert first["attributes"] == {"occluded": True, "truncated": True} and "attributes" not in second
    polygons = ElementTree.fromstring(
        cvat_shapes_text([image], CLASSES, "x", "2026-12-01T10:00:00+00:00")
    ).findall("image/polygon")
    assert [item.get("occluded") for item in polygons] == ["1", "0"]
    assert [(a.get("name"), a.text) for a in polygons[0].findall("attribute")] == [("truncated", "true")]


def test_coco_area_of_a_self_crossing_polygon_is_the_filled_pixels():
    bow_tie = [(0.1, 0.1), (0.9, 0.9), (0.9, 0.1), (0.1, 0.9)]
    image = ShapeImage("a.jpg", WIDTH, HEIGHT, [ShapeItem(0, POLYGON, bow_tie)])
    area = json.loads(coco_shapes_text([image], CLASSES, "x"))["annotations"][0]["area"]
    assert area == pytest.approx(0.5 * 48 * 32, rel=0.15)
