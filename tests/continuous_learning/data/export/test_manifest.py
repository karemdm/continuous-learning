from pathlib import PurePosixPath
from types import SimpleNamespace

from continuous_learning.data.export.held_back import LEFT_OUT_KEY
from continuous_learning.data.export.manifest import build_manifest, objects_key
from continuous_learning.data.export.plan import BOX_FILES, CSV_FILE, IMAGES_FOLDER
from continuous_learning.data.formats.export_marks import IN_PROGRESS_LIST, UNLABELED_LIST


def test_an_export_counts_boxes_for_detection_and_shapes_for_segmentation():
    assert objects_key("detection") == "boxes"
    assert objects_key("segmentation") == "shapes"


def detection_plan(fmt, unconfirmed=0):
    classes = [
        SimpleNamespace(id="c1", name="Crack", color="#ff0000"),
        SimpleNamespace(id="c2", name="Blow", color="#00ff00"),
    ]
    project = SimpleNamespace(
        id="p1", name="Parts", description="", classes_of=lambda annotation_type: classes
    )
    options = SimpleNamespace(
        annotation_type="detection", format=fmt, layout="folders", scope="all", output="", include_masks=False
    )
    tasks = (SimpleNamespace(id=1, name="First", job_size=10),)
    plan = SimpleNamespace(project=project, options=options, tasks=tasks, held_back=2)
    plan.unconfirmed = unconfirmed
    return plan


def written_item(class_numbers, labeled, task=1, complete=True, name="a.jpg", measure=False):
    return SimpleNamespace(
        class_id=None,
        class_numbers=class_numbers,
        labeled=labeled,
        task=task,
        complete=complete,
        measure=measure,
        image=SimpleNamespace(target=PurePosixPath(IMAGES_FOLDER, name)),
    )


def test_the_manifest_counts_images_and_boxes_of_each_class():
    written = [
        written_item([0, 0, 1], True),
        written_item([], True, measure=True, name="b.jpg"),
        written_item([], False),
    ]
    manifest = build_manifest(detection_plan("yolo", unconfirmed=4), written, 0, {"overlapping": 1})
    assert manifest["kept_to_measure_images"] == ["images/b.jpg"]

    assert [(item["id"], item["images"], item["boxes"]) for item in manifest["classes"]] == [
        ("c1", 1, 2),
        ("c2", 1, 1),
    ]
    assert manifest["counts"] == {
        "images": 3,
        "labeled": 2,
        "unlabeled": 1,
        "masks": 0,
        "boxes": 3,
        LEFT_OUT_KEY: 2,
        "not_confirmed_left_out": 4,  # the boxes of a track nobody confirmed
        "overlapping": 1,
    }
    assert manifest["tasks"] == [{"id": 1, "name": "First", "job_size": 10, "images": 3}]
    assert manifest["layout"] == manifest["format"] == "yolo"
    assert manifest["files"] == {"images": IMAGES_FOLDER, "masks": None, "labels": BOX_FILES["yolo"]}
    assert "output" not in manifest


def test_an_image_in_progress_is_counted_apart_from_the_labeled_ones():
    written = [written_item([0], True), written_item([1], True, complete=False), written_item([], False)]
    counts = build_manifest(detection_plan("coco"), written, 0)["counts"]
    assert (counts["labeled"], counts["in_progress"], counts["unlabeled"]) == (1, 1, 1)
    assert "in_progress" not in build_manifest(detection_plan("coco"), written[::2], 0)["counts"]


def test_an_export_of_objects_lists_the_images_unlabeled_and_in_progress():
    written = [
        written_item([0], True, name="done.jpg"),
        written_item([1], True, complete=False, name="half.jpg"),
        written_item([], False, name="none.jpg"),
    ]
    manifest = build_manifest(detection_plan("yolo"), written, 0)
    assert manifest[UNLABELED_LIST] == ["images/none.jpg"]
    assert manifest[IN_PROGRESS_LIST] == ["images/half.jpg"]


def test_a_manifest_of_classes_counts_the_images_of_each_class():
    plan = detection_plan("")
    plan.options.annotation_type = "classification"
    written = [
        SimpleNamespace(class_id="c1", class_numbers=[], labeled=False, task=None),
        SimpleNamespace(class_id=None, class_numbers=[], labeled=False, task=None),
    ]
    manifest = build_manifest(plan, written, 0)

    assert [(item["id"], item["images"]) for item in manifest["classes"]] == [("c1", 1), ("c2", 0)]
    assert "boxes" not in manifest["classes"][0] and "format" not in manifest
    assert manifest["layout"] == "folders"
    assert manifest["counts"]["labeled"] == 1 and manifest["files"]["labels"] == CSV_FILE
