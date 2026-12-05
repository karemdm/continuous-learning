"""The import with polygons and masks: preview, plan, job and the round trip of each format.

The round trip writes known shapes in each format, imports them and compares what the label store holds
with what was written: the IoU of each class (semantic) or object (instances) must be above 0.99. For a
semantic type the IoU is measured outside the overlapped pixels, where the source order decides (the later
shape wins); those pixels are checked apart, against the later class.
"""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from continuous_learning.core.errors import BoxFormatUnknown, InvalidRequest, TypeNotAvailable
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.images import Candidate, Images
from continuous_learning.data.importing.labeled_import import IGNORE, NEW, ClassChoice
from continuous_learning.data.importing.shape_import import (
    AS_FOUND,
    MASKS_STORED,
    build_objects,
    build_shape_plan,
    build_shape_preview,
    paint,
    run_import_shapes,
    scan_shapes,
    submit_import_shapes,
)
from continuous_learning.data.importing.shape_scan import (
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
from continuous_learning.labeling.labels import Labels
from continuous_learning.labeling.mask_files import resolve
from continuous_learning.labeling.shapes import (
    MASK,
    POLYGON,
    decode_png,
    iou,
    polygon_of,
    polygon_to_mask,
    rle_encode,
)
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.projects import Projects

WAIT = 30
WIDTH, HEIGHT = 60, 40
INSTANCE = "instance_segmentation"
SEMANTIC = "semantic_segmentation"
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
    return stack[0].create("Cells", types=[INSTANCE, SEMANTIC, "detection"]).id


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


def write_yolo(root):
    (root / "labels").mkdir()
    lines = []
    for number, (x0, y0, x1, y1) in enumerate((CELL_RECT, DUST_RECT)):
        values = corners(x0 / WIDTH, y0 / HEIGHT, x1 / WIDTH, y1 / HEIGHT)
        lines.append(" ".join([str(number), *(f"{value:.6f}" for value in values)]))
    (root / "labels" / "a.txt").write_text("\n".join(lines), encoding="utf-8")
    (root / "labels" / "b.txt").write_text("", encoding="utf-8")
    (root / "classes.txt").write_text("Cell\nDust\n", encoding="utf-8")
    return root


def cvat_runs(mask, x0, y0, x1, y1):
    """The runs of a CVAT mask inside its box, row by row, background first."""
    flat = mask[y0:y1, x0:x1].ravel()
    return rle_encode(flat.reshape(1, -1))["counts"]


def write_cvat(root):
    runs = ", ".join(str(value) for value in cvat_runs(ring_mask(), 44, 4, 58, 36))
    points = ";".join(f"{x},{y}" for x, y in zip(*[iter(corners(*CELL_RECT))] * 2, strict=True))
    dust = ";".join(f"{x},{y}" for x, y in zip(*[iter(corners(*DUST_RECT))] * 2, strict=True))
    body = (
        '<image id="0" name="a.jpg">'
        f'<polygon label="Dust" points="{dust}" z_order="1"/>'
        f'<polygon label="Cell" points="{points}" z_order="0"/>'
        f'<mask label="Cell" rle="{runs}" left="44" top="4" width="14" height="32" z_order="2"/>'
        '</image><image id="1" name="b.jpg"/>'
    )
    path = root / "ann.xml"
    path.write_text(f'<?xml version="1.0"?><annotations><version>1.1</version>{body}</annotations>', "utf-8")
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


WRITERS = {"coco": write_coco, "yolo": write_yolo, "cvat": write_cvat, "masks": write_masks}


def expected_semantic(fmt):
    """The class of each pixel the source means, and the pixels where two classes overlap."""
    cell = rect_mask(*CELL_RECT) | (ring_mask() if fmt != "yolo" else False)
    dust = rect_mask(*DUST_RECT)
    overlap = rect_mask(*CELL_RECT) & dust
    return {"Cell": cell & ~dust, "Dust": dust}, overlap


def stored_masks(stack, pid, image_id, annotation_type, reference=False):
    projects, _, labels, _, _ = stack
    label = labels.get(pid, image_id, annotation_type=annotation_type)
    objects = label.reference.objects if reference else label.objects
    names = {item.id: item.name for item in projects.get(pid).classes_of(annotation_type)}
    found = []
    for item in objects:
        if item["kind"] == POLYGON:
            mask = polygon_to_mask(polygon_of(item), WIDTH, HEIGHT)
        else:
            path = resolve(projects.path_of(pid), image_id, item["png"])
            mask = decode_png(path.read_bytes(), WIDTH, HEIGHT)
        found.append((names[item["class"]], item["kind"], mask))
    return found, label


def ids_by_name(stack, pid):
    return {record.name: image_id for image_id, record in stack[1].load(pid).items()}


def run(stack, pid, fmt, source, annotation_type, purpose="teach_all", choices=None, **options):
    _, images, labels, classes, scheduler = stack
    scan = scan_shapes(source, fmt)
    picked = choices or [ClassChoice("Cell", NEW), ClassChoice("Dust", NEW)]
    job = submit_import_shapes(
        scheduler,
        images,
        labels,
        classes,
        pid,
        scan,
        picked,
        False,
        {"source": "shapes"},
        annotation_type,
        purpose=purpose,
        **options,
    )
    done = scheduler.wait(job.id, WAIT)
    assert done.state == "done", done.error
    return done


@pytest.mark.parametrize("fmt", ["coco", "yolo", "cvat", "masks"])
def test_round_trip_semantic_is_lossless_outside_the_overlap(stack, pid, pictures, fmt):
    source = WRITERS[fmt](pictures)
    done = run(stack, pid, fmt, source, SEMANTIC)
    counts = done.result["labels"]
    assert counts["shapes"] and counts["set"] == 2 and counts["complete"] == 2
    ids = ids_by_name(stack, pid)
    found, label = stored_masks(stack, pid, ids["a.jpg"], SEMANTIC)
    wanted, overlap = expected_semantic(fmt)
    assert sorted(name for name, _, _ in found) == ["Cell", "Dust"] and label.complete
    for name, kind, mask in found:
        assert kind == MASK
        assert iou(mask & ~overlap, wanted[name] & ~overlap) > 0.99  # measured outside the overlapped pixels
    by_name = {name: mask for name, _, mask in found}
    assert by_name["Dust"][overlap].all()  # the later shape (Dust) keeps the overlapped pixels
    empty, label_b = stored_masks(stack, pid, ids["b.jpg"], SEMANTIC)
    assert empty == [] and label_b.complete  # No object
    if fmt != "masks":  # one mask file holds one class per pixel: it never overlaps
        assert counts["overlap_images"] == 1
        (entry,) = counts["overlaps"]
        assert entry == {
            "image": "a.jpg",
            "pairs": [{"under": "Cell", "over": "Dust", "pixels": int(overlap.sum())}],
        }


@pytest.mark.parametrize("fmt", ["coco", "yolo", "cvat"])
def test_round_trip_instances_keeps_every_object_and_its_kind(stack, pid, pictures, fmt):
    source = WRITERS[fmt](pictures)
    done = run(stack, pid, fmt, source, INSTANCE)
    assert done.result["labels"]["overlap_images"] == 0  # instances keep their overlaps
    found, _ = stored_masks(stack, pid, ids_by_name(stack, pid)["a.jpg"], INSTANCE)
    wanted = [("Cell", POLYGON, rect_mask(*CELL_RECT)), ("Dust", POLYGON, rect_mask(*DUST_RECT))]
    if fmt != "yolo":
        wanted.append(("Cell", MASK, ring_mask()))
    assert sorted((name, kind) for name, kind, _ in found) == sorted((name, kind) for name, kind, _ in wanted)
    for name, kind, mask in wanted:
        assert (
            max(iou(mask, got) for other, other_kind, got in found if (other, other_kind) == (name, kind))
            > 0.99
        )


def test_a_mask_folder_gives_one_instance_per_part_of_a_value(stack, pid, pictures):
    run(stack, pid, "masks", write_masks(pictures), INSTANCE)
    found, _ = stored_masks(stack, pid, ids_by_name(stack, pid)["a.jpg"], INSTANCE)
    assert sorted(name for name, _, _ in found) == ["Cell", "Cell", "Dust"]


def test_the_preview_counts_polygons_masks_overlaps_and_unknown_names(stack, pid, pictures):
    classes = stack[0].get(pid).classes_of(SEMANTIC)
    source = write_coco(pictures)
    preview = build_shape_preview(scan_shapes(source, "coco"), classes, SEMANTIC)
    assert (preview.images, preview.with_shapes, preview.without_shapes, preview.complete) == (2, 1, 1, 2)
    assert (preview.shapes, preview.polygons, preview.masks) == (3, 2, 1)
    assert preview.stored_as == MASKS_STORED and preview.overlaps == 1 and preview.overlap_images == ["a.jpg"]
    assert [(group.name, group.shapes, group.images, group.known) for group in preview.groups] == [
        ("Cell", 2, 1, True),
        ("Dust", 1, 1, True),
    ]
    instances = build_shape_preview(scan_shapes(source, "coco"), classes, INSTANCE, all_listed=False)
    assert instances.stored_as == AS_FOUND and instances.overlaps == 0 and instances.complete == 0
    masks = build_shape_preview(scan_shapes(write_masks(pictures), "masks"), classes, SEMANTIC)
    assert masks.names_file is not None and all(group.known for group in masks.groups)


def test_a_value_the_names_file_does_not_have_is_unknown(stack, pid, pictures):
    write_masks(pictures)
    (pictures / "classes.txt").write_text("background\nCell\n", encoding="utf-8")
    preview = build_shape_preview(scan_shapes(pictures, "masks"), [], SEMANTIC)
    assert [(group.name, group.known) for group in preview.groups] == [("Cell", True), ("2", False)]


def crowd_scan(tmp_path):
    candidate = Candidate(tmp_path / "a.jpg", "a.jpg", str(tmp_path))
    crowd = RawShape("Cell", COCO_RLE, rle_encode(ring_mask()), (1.0,), crowd=True)
    plain = RawShape("Dust", RINGS, (((0.1, 0.1), (0.5, 0.1), (0.5, 0.5)),), (2.0,))
    return ShapeScan("coco", [ImageShapes(candidate, (WIDTH, HEIGHT), [crowd, plain], [SHAPE_KIND])])


def test_a_crowd_region_is_refused_by_instances_and_kept_by_semantic_types(tmp_path):
    scan = crowd_scan(tmp_path)
    by_name = {"cell": "c1", "dust": "c2"}
    (instance,) = build_shape_plan(scan, by_name, (), False, INSTANCE).images
    assert instance.refused == [SHAPE_KIND, SHAPE_CROWD] and len(instance.shapes) == 1
    assert not instance.complete  # a refused shape: objects of it are missing
    (semantic,) = build_shape_plan(scan, by_name, (), False, SEMANTIC).images
    assert len(semantic.shapes) == 2
    ignored = build_shape_plan(scan, {"cell": "c1", "dust": None}, (), False, SEMANTIC)
    assert ignored.skipped == 1
    preview = build_shape_preview(scan, [], INSTANCE)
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
        INSTANCE,
        WIDTH,
        HEIGHT,
    )
    assert made.refused == [SHAPE_EMPTY, SHAPE_INVALID, SHAPE_CROWD, SHAPE_EMPTY]
    assert [item.kind for item in made.shapes] == [MASK]
    semantic = build_objects([("c", outside), ("c", unfit)], SEMANTIC, WIDTH, HEIGHT)
    assert semantic.refused == [SHAPE_EMPTY, SHAPE_INVALID] and semantic.shapes == []


def test_paint_lets_the_later_shape_win_and_counts_only_other_classes():
    first, second = rect_mask(0, 0, 10, 10), rect_mask(5, 5, 15, 15)
    regions, overlaps = paint([("a", first), ("a", second), ("b", rect_mask(8, 8, 12, 12))], WIDTH, HEIGHT)
    assert overlaps == {("a", "b"): 16}
    assert regions["a"].sum() == 100 + 100 - 25 - 16 and regions["b"].sum() == 16
    hidden, _ = paint([("a", first), ("b", first)], WIDTH, HEIGHT)
    assert list(hidden) == ["b"]


def test_teach_some_keeps_the_rest_as_reference_and_a_second_run_changes_nothing(stack, pid, pictures):
    source = write_coco(pictures)
    done = run(stack, pid, "coco", source, SEMANTIC, purpose="measure_all")
    counts = done.result["labels"]
    assert (counts["taught"], counts["reference"], counts["reference_objects"]) == (0, 2, 2)
    found, _ = stored_masks(stack, pid, ids_by_name(stack, pid)["a.jpg"], SEMANTIC, reference=True)
    assert sorted(name for name, _, _ in found) == ["Cell", "Dust"]
    again = run(stack, pid, "coco", source, SEMANTIC, purpose="teach_all")
    assert again.result["labels"]["set"] == 2
    third = run(stack, pid, "coco", source, SEMANTIC, purpose="teach_all")
    assert third.result["labels"]["same"] == 2  # idempotent


def test_an_ignored_name_and_a_label_kept_are_reported(stack, pid, pictures):
    source = write_coco(pictures)
    run(stack, pid, "coco", source, INSTANCE, choices=[ClassChoice("Cell", NEW), ClassChoice("Dust", IGNORE)])
    done = run(stack, pid, "coco", source, INSTANCE)
    counts = done.result["labels"]
    assert counts["kept"] == 1 and counts["conflicts"][0]["kept"] and counts["skipped"] == 0


def test_bad_requests_are_refused_before_the_job(stack, pid, pictures):
    _, images, labels, classes, scheduler = stack
    scan = scan_shapes(write_coco(pictures), "coco")
    with pytest.raises(InvalidRequest):
        submit_import_shapes(
            scheduler, images, labels, classes, pid, scan, [], False, {}, SEMANTIC, purpose="x"
        )
    with pytest.raises(InvalidRequest):
        submit_import_shapes(
            scheduler, images, labels, classes, pid, scan, [], False, {}, SEMANTIC, per_class=0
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

    def progress(self, done, total, unit="images"):
        if unit == "labels":
            self.labelled = done

    def cancelled(self):
        return self.labelled >= 1


def test_the_job_can_be_cancelled_while_labelling(stack, pid, pictures, make_image):
    for number in range(3):
        make_image(pictures / "images" / f"c{number}.jpg", seed=10 + number, size=(WIDTH, HEIGHT))
    write_masks(pictures)
    for number in range(3):
        full = np.full((HEIGHT, WIDTH), 1, dtype=np.uint8)
        Image.fromarray(full).save(pictures / "images" / f"c{number}.png")
    _, images, labels, classes, _ = stack
    cell = classes.add(pid, "Cell", annotation_type=SEMANTIC).id
    plan = build_shape_plan(scan_shapes(pictures, "masks"), {"cell": cell}, (), False, SEMANTIC)
    result = run_import_shapes(images, labels, pid, plan, StopWhileLabelling())
    assert result["cancelled"] and result["labels"]["set"] == 2  # of the 5 images
