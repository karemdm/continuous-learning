"""Tests of export.training_boxes (through the training set export, with real files)."""

import hashlib
import json
import random
from pathlib import Path

import pytest
from tests.continuous_learning.data.export.conftest import files_of

from continuous_learning.core.errors_data import TrainingSetFormat
from continuous_learning.data.export.split import SplitOptions
from continuous_learning.data.export.training_boxes import under_part
from continuous_learning.data.export.training_set import plan_training_set, submit_training_export
from continuous_learning.data.importing.classification.labeled_names import NEW
from continuous_learning.data.importing.classification.labeled_plan import ClassChoice
from continuous_learning.data.importing.detection.box_import import submit_import_boxes
from continuous_learning.data.importing.detection.box_plan import scan_boxes
from continuous_learning.labeling.boxes.boxes import BoxInput
from continuous_learning.labeling.classes.constants import ACCEPTED_BATCH

WAIT = 20
DETECTION = "detection"
NAMES = ["Crack", "Free"]
SIZE = (97, 53)
COUNT = 12


def boxes_for(number):
    """One to three boxes; the first is of class ``number % 2``, so both classes have images."""
    rng = random.Random(number)
    found = []
    for index in range(rng.randrange(1, 4)):
        corner = (round(rng.uniform(0, 0.6), 6), round(rng.uniform(0, 0.6), 6))
        size = (round(rng.uniform(0.05, 0.3), 6), round(rng.uniform(0.05, 0.3), 6))
        found.append((number % 2 if index == 0 else rng.randrange(2), corner + size))
    return found


def import_boxes(stack, root, annotation_format, name):
    projects, images, labels, classes, scheduler = stack
    pid = projects.create(name, types=[DETECTION]).id
    source = root / "annotations.json" if annotation_format == "coco" else root
    scan = scan_boxes(source, annotation_format)
    choices = [
        ClassChoice(key, NEW) for key in sorted({box.name for item in scan.images for box in item.boxes})
    ]
    job = submit_import_boxes(
        scheduler, images, labels, classes, pid, scan, choices, False, {}, purpose="teach_all"
    )
    assert scheduler.wait(job.id, WAIT).state == "done"
    return pid


@pytest.fixture
def source(stack, tmp_path, make_image):
    """A detection project imported from a YOLO folder with two classes."""
    root = tmp_path / "yolo"
    (root / "labels").mkdir(parents=True)
    for number in range(COUNT):
        make_image(root / "images" / f"img{number}.jpg", seed=number + 1, size=SIZE)
        lines = [
            f"{c} {x + w / 2:.7f} {y + h / 2:.7f} {w:.6f} {h:.6f}\n" for c, (x, y, w, h) in boxes_for(number)
        ]
        (root / "labels" / f"img{number}.txt").write_text("".join(lines), encoding="utf-8")
    (root / "classes.txt").write_text("".join(f"{name}\n" for name in NAMES), encoding="utf-8")
    return import_boxes(stack, root, "yolo", "Boxes")


def stored_boxes(stack, pid):
    """``{file name: sorted [(class name, bbox)]}`` from the label store."""
    projects, images, labels, _, _ = stack
    names = {item.id: item.name for item in projects.get(pid).classes_of(DETECTION)}
    found = {}
    for image_id, record in images.load(pid).items():
        label = labels.get(pid, image_id, annotation_type=DETECTION)
        found[record.name] = sorted((names[item["class"]], tuple(item["bbox"])) for item in label.objects)
    return found


def export(stack, pid, out, annotation_format, seed=5):
    _, images, labels, _, scheduler = stack
    job = submit_training_export(
        scheduler, images, labels, pid, out, DETECTION, SplitOptions(seed=seed), annotation_format
    )
    done = scheduler.wait(job.id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    return done.result


def close(first, second):
    return all(abs(a - b) < 2e-6 for a, b in zip(first, second, strict=True))


def test_coco_parts_load_with_json_and_import_back_with_the_same_boxes(stack, tmp_path, source):
    out = tmp_path / "coco"
    result = export(stack, source, out, "coco")
    assert result["counts"]["images"] == COUNT
    expected = stored_boxes(stack, source)
    seen = {}
    for part in ("train", "val", "test"):
        data = json.loads((out / part / "annotations.json").read_text(encoding="utf-8"))
        assert [item["name"] for item in data["categories"]] == NAMES
        assert [item["id"] for item in data["categories"]] == [1, 2]
        names = {item["id"]: item["file_name"] for item in data["images"]}
        assert sorted(path.name for path in (out / part / "images").iterdir()) == sorted(names.values())
        for item in data["annotations"]:
            x, y, w, h = item["bbox"]
            box = (x / SIZE[0], y / SIZE[1], w / SIZE[0], h / SIZE[1])
            seen.setdefault(names[item["image_id"]], []).append((NAMES[item["category_id"] - 1], box))
    assert set(seen) == set(expected)
    for name, boxes in seen.items():
        assert all(
            close(a[1], b[1]) and a[0] == b[0] for a, b in zip(sorted(boxes), expected[name], strict=True)
        )
    again = import_boxes(stack, out / "train", "coco", "Again")
    for name, boxes in stored_boxes(stack, again).items():
        assert all(close(a[1], b[1]) for a, b in zip(boxes, expected[name], strict=True))


def test_a_box_accepted_in_a_batch_is_left_out_as_learning_leaves_it_out(stack, tmp_path, source):
    _, images, labels, _, _ = stack
    image_id, record = next(iter(images.load(source).items()))
    label = labels.get(source, image_id, annotation_type=DETECTION)
    own = [BoxInput(item["id"], item["class"], item["bbox"]) for item in label.objects]
    guess = BoxInput(None, own[0].class_id, [0.7, 0.7, 0.2, 0.2], ACCEPTED_BATCH)
    labels.set_boxes(source, image_id, [*own, guess], label.rev, complete=True, annotation_type=DETECTION)
    out = tmp_path / "out"
    export(stack, source, out, "yolo")
    stem = Path(record.name).stem
    written = next(out.glob(f"*/labels/{stem}.txt")).read_text(encoding="utf-8").splitlines()
    assert len(written) == len(own)  # the image stays, with the boxes a person drew


def test_yolo_lines_are_normalized_and_the_yaml_points_at_each_part(stack, tmp_path, source):
    out = tmp_path / "out_yolo"
    export(stack, source, out, "yolo")
    expected = stored_boxes(stack, source)
    yaml = (out / "data.yaml").read_text(encoding="utf-8")
    assert "train: train/images\nval: val/images\ntest: test/images\n" in yaml and '0: "Crack"' in yaml
    assert (out / "classes.txt").read_text(encoding="utf-8") == "Crack\nFree\n"
    for part in ("train", "val", "test"):
        stems = sorted(path.stem for path in (out / part / "images").iterdir())
        assert stems == sorted(path.stem for path in (out / part / "labels").iterdir())
        for label in (out / part / "labels").iterdir():
            found = []
            for line in label.read_text(encoding="utf-8").splitlines():
                fields = line.split()
                assert len(fields) == 5 and fields[0] in ("0", "1")
                cx, cy, w, h = (float(value) for value in fields[1:])
                assert all(0 <= value <= 1 for value in (cx, cy, w, h))
                found.append((NAMES[int(fields[0])], (cx - w / 2, cy - h / 2, w, h)))
            pairs = zip(sorted(found), expected[f"{label.stem}.jpg"], strict=True)
            assert all(a[0] == b[0] and close(a[1], b[1]) for a, b in pairs)


def test_the_hash_covers_the_label_files_and_the_bytes_repeat(stack, tmp_path, source):
    export(stack, source, tmp_path / "one", "yolo")
    export(stack, source, tmp_path / "two", "yolo")
    assert files_of(tmp_path / "one") == files_of(tmp_path / "two")
    out = tmp_path / "one"
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["layout"] == "yolo" and manifest["format"] == "yolo"
    assert sum(sum(entry["boxes"].values()) for entry in manifest["classes"]) == sum(
        len(boxes) for boxes in stored_boxes(stack, source).values()
    )
    for part, entry in manifest["parts"].items():
        paths = sorted(p.relative_to(out).as_posix() for p in (out / part).rglob("*") if p.is_file())
        assert entry["files"] == len(paths) == 2 * entry["images"]
        assert entry["sha256"] == hashlib.sha256("".join(f"{path}\n" for path in paths).encode()).hexdigest()


def test_an_item_moves_under_its_part_and_a_wrong_format_is_refused(stack, source):
    _, images, labels, _, _ = stack
    plan = plan_training_set(images, labels, source, DETECTION, SplitOptions(seed=1))
    assert plan.export.options.format == "coco"
    assert all(item.image.target.parts[1] == "images" for item in plan.export.items)
    moved = under_part(plan.export.items[0], "val")
    assert moved.image.target.parts[:2] == ("val", plan.export.items[0].image.target.parts[0])
    assert Path(moved.image.source) == Path(plan.export.items[0].image.source)
    with pytest.raises(TrainingSetFormat):
        plan_training_set(images, labels, source, DETECTION, SplitOptions(), "cvat")
