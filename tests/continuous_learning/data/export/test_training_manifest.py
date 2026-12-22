"""Tests of export.training_manifest."""

import hashlib
from dataclasses import replace
from pathlib import Path, PurePosixPath

from continuous_learning.data.export.plan import ExportFile, ExportItem, ExportOptions
from continuous_learning.data.export.split import SplitOptions
from continuous_learning.data.export.training_manifest import (
    build_training_manifest,
    classes_shown,
    file_list_hash,
    manifest_classes,
    manifest_part,
    objects_key,
    part_of,
)
from continuous_learning.projects.image_records import ImageRecord
from continuous_learning.projects.project_models import Project, ProjectClass


def item(target, class_id="c1"):
    record = ImageRecord("0123456789abcdef", "a.jpg", (), ".jpg", "x", 1, 1, 1, "2026", "g")
    return ExportItem(record, class_id, None, ExportFile(Path("a.jpg"), PurePosixPath(target)))


def classes():
    return (ProjectClass("c1", "Crack", "#000000"), ProjectClass("c2", "Free", "#ffffff"))


def test_the_file_list_hash_sorts_the_paths_and_ends_each_with_a_newline():
    expected = hashlib.sha256(b"train/A/1.jpg\ntrain/B/2.jpg\n").hexdigest()
    assert file_list_hash(["train/B/2.jpg", "train/A/1.jpg"]) == expected
    assert file_list_hash([]) == hashlib.sha256(b"").hexdigest()


def test_the_part_of_an_item_is_its_first_folder():
    assert part_of(item("val/Crack/1.jpg")) == "val"


def test_a_part_counts_its_images_and_hashes_every_file_in_its_folder():
    copied = [item("train/Crack/1.jpg"), item("train/_unlabeled/2.jpg", None), item("val/Crack/3.jpg")]
    files = ["train/Crack/1.jpg", "train/_unlabeled/2.jpg", "train/annotations.json", "val/Crack/3.jpg"]
    part = manifest_part("train", copied, classes(), files)
    assert part["images"] == 2 and part["unlabeled"] == 1 and part["files"] == 3
    assert part["sha256"] == file_list_hash(files[:3])
    assert manifest_part("test", copied, classes(), files)["images"] == 0


def test_an_image_of_boxes_shows_the_classes_of_its_boxes():
    boxed = replace(item("train/images/1.jpg", None), boxes=((1, (0, 0, 1, 1)), (1, (0, 0, 1, 1))))
    assert classes_shown(boxed, classes()) == {"c2"}
    assert classes_shown(item("train/images/2.jpg", None), classes()) == set()
    found = manifest_classes(classes(), [boxed], "boxes")
    assert found[1]["images"]["train"] == 1 and found[1]["boxes"]["train"] == 2
    assert "folder" not in found[1] and found[0]["boxes"] == {"train": 0, "val": 0, "test": 0}


def test_the_classes_keep_the_order_of_the_type_with_their_folder():
    copied = [item("train/Crack/1.jpg"), item("test/Crack/2.jpg")]
    found = manifest_classes(classes(), copied, "")
    assert [entry["name"] for entry in found] == ["Crack", "Free"]
    assert found[0]["folder"] == "Crack" and found[0]["images"] == {"train": 1, "val": 0, "test": 1}
    assert found[1]["folder"] == "" and sum(found[1]["images"].values()) == 0 and "boxes" not in found[1]


def test_the_manifest_has_the_split_and_no_time():
    project = Project("p1", "Tiles", "", ("classification",), "2026", "2026", classes())
    manifest = build_training_manifest(
        project, ExportOptions(), SplitOptions(seed=7), [item("train/C/1.jpg")], ["train/C/1.jpg"]
    )
    assert manifest["split"] == {
        "seed": 7,
        "shares": {"train": 70, "val": 15, "test": 15},
        "stratify": True,
        "group": True,
        "measure": False,
    }
    assert manifest["format_version"] == 1 and "exported" not in manifest and manifest["app_version"]
    assert manifest["layout"] == "folders" and "format" not in manifest
    assert set(manifest["parts"]) == {"train", "val", "test"} and manifest["parts"]["train"]["files"] == 1


def test_several_classes_per_image_count_each_class_and_none_of_these_apart():
    project = replace(
        Project("p1", "Tiles", "", ("classification",), "2026", "2026", classes()), multi_label=True
    )
    both = replace(item("train/images/1.jpg"), classes=("c1", "c2"))
    none = replace(item("train/images/2.jpg", None), none_of_these=True)
    files = ["train/images/1.jpg", "train/images/2.jpg", "train/labels.csv"]
    manifest = build_training_manifest(project, ExportOptions(), SplitOptions(), [both, none], files)
    assert manifest["layout"] == "csv" and all("folder" not in entry for entry in manifest["classes"])
    assert [entry["images"]["train"] for entry in manifest["classes"]] == [1, 1]
    train = manifest["parts"]["train"]
    assert (train["images"], train["unlabeled"], train["none_of_these"], train["files"]) == (2, 0, 1, 3)


def test_masks_count_shapes_and_name_their_output():
    assert objects_key("segmentation") == "shapes" and objects_key("detection") == "boxes"
    project = Project("p1", "Cells", "", ("segmentation",), "2026", "2026", classes())
    options = ExportOptions(annotation_type="segmentation", format="masks", output="semantic")
    manifest = build_training_manifest(project, options, SplitOptions(), [], [])
    assert manifest["layout"] == "masks" and manifest["output"] == "semantic"
