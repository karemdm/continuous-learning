"""Tests of segmentation.shape_import."""

import json

import numpy as np
import pytest
from PIL import Image
from tests.continuous_learning.data.conftest import HEIGHT, WIDTH, corners, rect_mask
from tests.continuous_learning.data.importing.segmentation.conftest import (
    CELL_RECT,
    DUST_RECT,
    SEGMENTATION,
    ring_mask,
    write_coco,
    write_masks,
)

from continuous_learning.core.errors import AppError
from continuous_learning.data.importing.classification.labeled_names import IGNORE, NEW
from continuous_learning.data.importing.classification.labeled_plan import ClassChoice
from continuous_learning.data.importing.reference_split import plan_sets
from continuous_learning.data.importing.segmentation.shape_import import (
    submit_import_shapes,
)
from continuous_learning.data.importing.segmentation.shape_plan import (
    build_shape_preview,
    scan_shapes,
)
from continuous_learning.labeling.checks.issues import Limits
from continuous_learning.labeling.checks.settings import CheckSettings
from continuous_learning.labeling.labels import Labels
from continuous_learning.labeling.shapes.geometry import polygon_to_mask
from continuous_learning.labeling.shapes.mask_files import resolve
from continuous_learning.labeling.shapes.mask_pixels import decode_png, iou, rle_encode
from continuous_learning.labeling.shapes.shapes import MASK, POLYGON, polygon_of

WAIT = 30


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


WRITERS = {"coco": write_coco, "yolo": write_yolo, "cvat": write_cvat, "masks": write_masks}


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


@pytest.mark.parametrize("fmt", ["coco", "yolo", "cvat"])
def test_round_trip_instances_keeps_every_object_and_its_kind(stack, pid, pictures, fmt):
    source = WRITERS[fmt](pictures)
    done = run(stack, pid, fmt, source, SEGMENTATION)
    assert "overlaps" not in done.result["labels"]  # overlapping objects are kept as they are
    found, _ = stored_masks(stack, pid, ids_by_name(stack, pid)["a.jpg"], SEGMENTATION)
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
    run(stack, pid, "masks", write_masks(pictures), SEGMENTATION)
    found, _ = stored_masks(stack, pid, ids_by_name(stack, pid)["a.jpg"], SEGMENTATION)
    assert sorted(name for name, _, _ in found) == ["Cell", "Cell", "Dust"]


def test_an_instance_id_split_by_a_later_object_stays_one_object(stack, pid, pictures):
    pixels = np.zeros((HEIGHT, WIDTH), dtype=np.uint16)
    pixels[rect_mask(*CELL_RECT)] = 1
    middle = (CELL_RECT[0] + CELL_RECT[2]) // 2
    pixels[:, middle - 1 : middle + 1] = 2  # a later object over the middle cuts id 1 in two islands
    (pictures / "masks").mkdir()
    Image.fromarray(pixels).save(pictures / "masks" / "a.png")
    table = {"masks/a.png": [{"id": 1, "class": "Cell"}, {"id": 2, "class": "Dust"}]}
    (pictures / "instances.json").write_text(json.dumps(table), encoding="utf-8")
    run(stack, pid, "masks", pictures, SEGMENTATION)
    found, _ = stored_masks(stack, pid, ids_by_name(stack, pid)["a.jpg"], SEGMENTATION)
    assert sorted(name for name, _, _ in found) == ["Cell", "Dust"]
    (cell,) = [mask for name, _, mask in found if name == "Cell"]
    assert iou(cell, pixels == 1) > 0.99  # both islands, in one object


def test_teach_some_keeps_the_rest_as_reference_and_a_second_run_changes_nothing(stack, pid, pictures):
    source = write_coco(pictures)
    done = run(stack, pid, "coco", source, SEGMENTATION, purpose="measure_all")
    counts = done.result["labels"]
    assert (counts["taught"], counts["reference"], counts["reference_objects"]) == (0, 2, 3)
    found, _ = stored_masks(stack, pid, ids_by_name(stack, pid)["a.jpg"], SEGMENTATION, reference=True)
    assert sorted(name for name, _, _ in found) == ["Cell", "Cell", "Dust"]
    again = run(stack, pid, "coco", source, SEGMENTATION, purpose="teach_all")
    assert again.result["labels"]["set"] == 2
    third = run(stack, pid, "coco", source, SEGMENTATION, purpose="teach_all")
    assert third.result["labels"]["same"] == 2  # idempotent


def test_the_manifest_of_an_export_keeps_the_images_kept_to_measure_whatever_the_draw(stack, pid, pictures):
    source = write_coco(pictures)
    manifest = {"format_version": 1, "kept_to_measure_images": ["images/a.jpg"]}
    (pictures / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    done = run(stack, pid, "coco", source, SEGMENTATION, purpose="teach_some")
    counts = done.result["labels"]
    assert (counts["taught"], counts["reference"], counts["reference_objects"]) == (1, 1, 3)
    ids = ids_by_name(stack, pid)
    found, _ = stored_masks(stack, pid, ids["a.jpg"], SEGMENTATION, reference=True)
    assert len(found) == 3  # a.jpg stays kept to measure, b.jpg (No object) teaches


def test_teach_some_gives_every_class_its_examples_and_the_count_of_the_preview(
    tmp_path, make_image, stack, pid
):
    """A is in the most images, always with a rarer class, so it was never the one drawn."""
    root = tmp_path / "many"
    kinds = [("A", "B")] * 4 + [("A", "C")] * 4 + [("B",)] * 3 + [("C",)] * 3
    places = {"A": (2, 2, 18, 18), "B": (22, 2, 38, 18), "C": (42, 2, 58, 18)}
    images, annotations = [], []
    for number, names in enumerate(kinds, start=1):
        make_image(root / "images" / f"i{number:02d}.jpg", seed=number, size=(WIDTH, HEIGHT))
        images.append({"id": number, "file_name": f"i{number:02d}.jpg"})
        for name in names:
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": number,
                    "category_id": "ABC".index(name) + 1,
                    "segmentation": [corners(*places[name])],
                }
            )
    categories = [{"id": index + 1, "name": name} for index, name in enumerate("ABC")]
    source = root / "ann.json"
    source.write_text(json.dumps({"images": images, "annotations": annotations, "categories": categories}))
    preview = build_shape_preview(scan_shapes(source, "coco"), [])
    sets = {frozenset(item.names): item.images for item in preview.sets}
    choices = [ClassChoice(name, NEW) for name in "ABC"]
    done = run(stack, pid, "coco", source, SEGMENTATION, "teach_some", choices, per_class=3)
    assert done.result["labels"]["taught"] == sum(plan_sets(sets, 3, {}).values())
    projects, _, labels, _, _ = stack
    names = {item.id: item.name for item in projects.get(pid).classes_of(SEGMENTATION)}
    taught = {name: 0 for name in "ABC"}
    for image_id in ids_by_name(stack, pid).values():
        label = labels.get(pid, image_id, annotation_type=SEGMENTATION)
        for name in {names[item["class"]] for item in label.objects}:
            taught[name] += 1
    assert all(count >= 3 for count in taught.values()), taught


def test_an_ignored_name_and_a_label_kept_are_reported(stack, pid, pictures):
    source = write_coco(pictures)
    run(
        stack,
        pid,
        "coco",
        source,
        SEGMENTATION,
        choices=[ClassChoice("Cell", NEW), ClassChoice("Dust", IGNORE)],
    )
    done = run(stack, pid, "coco", source, SEGMENTATION)
    counts = done.result["labels"]
    assert counts["kept"] == 1 and counts["conflicts"][0]["kept"] and counts["skipped"] == 0


@pytest.mark.parametrize("fmt", ["coco", "yolo", "cvat"])
def test_the_report_counts_the_geometry_issues_with_the_thresholds_of_the_settings(stack, pid, pictures, fmt):
    source = WRITERS[fmt](pictures)
    CheckSettings(stack[0]).save(pid, Limits(min_area=0.9))  # every shape is under 90% of the image
    done = run(stack, pid, fmt, source, SEGMENTATION)
    found, _ = stored_masks(stack, pid, ids_by_name(stack, pid)["a.jpg"], SEGMENTATION)
    assert done.result["labels"]["geometry"] == {
        "images": 1,
        "issues": len(found),
        "kinds": {"tiny": len(found)},
    }


def write_coco_of(root, annotations, names=("a.jpg", "b.jpg")):
    images = [{"id": number, "file_name": name} for number, name in enumerate(names, start=1)]
    categories = [{"id": 1, "name": "Cell"}]
    data = {"images": images, "annotations": annotations, "categories": categories}
    path = root / "ann.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def cell(image_id, segmentation, **extra):
    return {"id": image_id, "image_id": image_id, "category_id": 1, "segmentation": segmentation, **extra}


def run_cell(stack, pid, source, **options):
    choices = [ClassChoice("Cell", NEW)]
    return run(stack, pid, "coco", source, SEGMENTATION, choices=choices, **options).result["labels"]


def test_a_crowd_region_is_refused_and_counted_under_its_image(stack, pid, pictures):
    source = write_coco_of(
        pictures, [cell(1, [corners(*CELL_RECT)]), cell(2, [corners(*DUST_RECT)], iscrowd=1)]
    )
    report = run_cell(stack, pid, source)
    assert report["refused"] == {"shape_crowd": 1}
    assert report["refused_items"] == [{"image": "b.jpg", "reason": "shape_crowd"}]
    assert report["unlabeled"] == 1  # b.jpg has no shape left and no mark


def test_an_image_without_shapes_or_a_complete_mark_is_unlabeled(stack, pid, pictures):
    source = write_coco_of(pictures, [cell(1, [corners(*CELL_RECT)])])
    report = run_cell(stack, pid, source, all_listed=False)
    assert report["unlabeled"] == 1 and report["complete"] == 0 and report["taught"] == 1


def test_the_same_image_listed_twice_is_labelled_once_and_counted(stack, pid, pictures):
    (pictures / "images" / "c.jpg").write_bytes((pictures / "images" / "a.jpg").read_bytes())
    source = write_coco_of(
        pictures,
        [cell(1, [corners(*CELL_RECT)]), cell(3, [corners(*DUST_RECT)])],
        names=("a.jpg", "b.jpg", "c.jpg"),
    )
    report = run_cell(stack, pid, source)
    assert report["in_import"] == 1 and report["taught"] == 2
    found, _ = stored_masks(stack, pid, ids_by_name(stack, pid)["a.jpg"], SEGMENTATION)
    assert len(found) == 1  # the first listing wins


def test_a_shape_refused_while_building_drops_the_complete_mark_and_may_leave_nothing(stack, pid, pictures):
    flat = [[4, 4, 10, 4, 20, 4]]  # three points on a line: no area
    source = write_coco_of(pictures, [cell(1, [corners(*CELL_RECT)]), cell(1, flat), cell(2, flat)])
    report = run_cell(stack, pid, source)
    assert report["refused"] == {"shape_empty": 2}
    assert report["complete"] == 0 and report["unlabeled"] == 1  # a.jpg lost its mark, b.jpg has no object
    _, label = stored_masks(stack, pid, ids_by_name(stack, pid)["a.jpg"], SEGMENTATION)
    assert len(label.objects) == 1 and not label.complete


def refuse_every_image(self, project_id, entries, *args, **kwargs):
    return {entry.image_id: AppError("shape_invalid") for entry in entries}


def test_an_image_whose_label_cannot_be_saved_is_refused_as_invalid(stack, pid, pictures, monkeypatch):
    source = write_coco_of(pictures, [cell(1, [corners(*CELL_RECT)])])
    monkeypatch.setattr(Labels, "import_shape_batch", refuse_every_image)
    report = run_cell(stack, pid, source)
    assert report["refused"] == {"shape_invalid": 2}  # a.jpg and b.jpg (No object)
    assert {item["image"] for item in report["refused_items"]} == {"a.jpg", "b.jpg"}
    assert report["taught"] == 0
