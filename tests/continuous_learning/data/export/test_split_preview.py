"""Tests of export.split_preview."""

import json

import pytest

from continuous_learning.core.errors_data import SplitShares
from continuous_learning.data.export.split import TEST, SplitOptions, split_images
from continuous_learning.data.export.split_preview import classes_of, collect_images, preview_split
from continuous_learning.data.groups import save_groups
from continuous_learning.data.importing.classification.labeled_folder import ROOT, scan_folder
from continuous_learning.data.importing.classification.labeled_import import submit_import_labeled
from continuous_learning.data.importing.classification.labeled_names import NEW
from continuous_learning.data.importing.classification.labeled_plan import ClassChoice
from continuous_learning.data.importing.reference_split import TEACH_SOME
from continuous_learning.data.media.image_collect import check_folder
from continuous_learning.labeling.classes.constants import ACCEPTED_BATCH
from continuous_learning.labeling.classes.label_index import BOX_REFERENCE, LabelEntry
from continuous_learning.projects.image_records import IMAGES_FILE

WAIT = 20
CLASSIFICATION = "classification"


def import_folders(stack, root, per_class):
    """Import class folders; ``per_class`` images of each class teach and the rest are kept to measure."""
    projects, images, labels, classes, scheduler = stack
    project = projects.create("Tiles")
    found = scan_folder(check_folder(str(root)), ROOT, 1)
    choices = [ClassChoice(name, NEW) for name in sorted({key for key in found.scan.keys if key})]
    job = submit_import_labeled(
        scheduler, images, labels, classes, project.id, found.scan, choices, False, False, {},
        purpose=TEACH_SOME, per_class=per_class, seed=1,
    )  # fmt: skip
    assert scheduler.wait(job.id, WAIT).state == "done"
    return project.id


def test_the_classes_of_a_label_and_of_a_reference():
    assert classes_of(LabelEntry("i", 1, "c1", "human")) == ("c1",)
    assert classes_of(LabelEntry("i", 1, "c3", "human", other_classes=("c1",))) == ("c1", "c3")
    assert classes_of(LabelEntry("i", 1, None, None, complete=True)) == ()  # "None of these"
    assert classes_of(LabelEntry("i", 1, None, None, 2, boxes=(("c2", 1), ("c1", 1)))) == ("c1", "c2")
    held = LabelEntry("i", 1, None, None, reference="c3")
    assert classes_of(held) == ("c3",)
    boxes = LabelEntry("i", 1, None, None, 1, reference=BOX_REFERENCE, reference_classes=("c2", "c1", "c2"))
    assert classes_of(boxes) == ("c1", "c2")


def test_the_preview_counts_parts_and_classes_and_warns_of_few(stack, tmp_path, dataset):
    pid = import_folders(stack, dataset.build(tmp_path / "src", {"Crack": 8, "Free": 4}), per_class=6)
    labels = stack[2]
    items = collect_images(labels, pid, CLASSIFICATION)
    assert len(items) == 12 and sum(item.measure for item in items) == 2
    preview = preview_split(labels, pid, CLASSIFICATION, SplitOptions(seed=5))
    assert sum(part["images"] for part in preview["parts"].values()) == 10
    assert [item["name"] for item in preview["classes"]] == ["Crack", "Free"]
    assert preview["seed"] == 5 and preview["minimum"] == 3 and preview["shares"]["train"] == 70
    assert {(item["part"], item["images"] < 3) for item in preview["few"]} >= {("val", True), ("test", True)}
    included = preview_split(labels, pid, CLASSIFICATION, SplitOptions(seed=5, measure=True))
    assert sum(part["images"] for part in included["parts"].values()) == 12
    held = {item.image_id for item in items if item.measure}
    assert held <= set(split_images(items, SplitOptions(seed=5, measure=True)).parts[TEST])


def test_a_label_accepted_in_a_batch_stays_out_as_it_stays_out_of_learning(stack, tmp_path, dataset):
    pid = import_folders(stack, dataset.build(tmp_path / "src", {"Crack": 3, "Free": 3}), per_class=3)
    labels = stack[2]
    image_id = collect_images(labels, pid, CLASSIFICATION)[0].image_id
    before = labels.get(pid, image_id)
    cleared = labels.clear(pid, image_id, before.rev)
    labels.set_class(pid, image_id, before.class_label.class_id, cleared.rev, source=ACCEPTED_BATCH)
    taken = [item.image_id for item in collect_images(labels, pid, CLASSIFICATION)]
    assert len(taken) == 5 and image_id not in taken
    assert set(taken) == set(labels.support(pid, annotation_type=CLASSIFICATION))


def test_near_copies_from_the_groups_file_are_read(stack, tmp_path, dataset):
    pid = import_folders(stack, dataset.build(tmp_path / "src", {"Crack": 6}), per_class=6)
    projects, _, labels, _, _ = stack
    ids = sorted(item.image_id for item in collect_images(labels, pid, CLASSIFICATION))
    save_groups(projects.path_of(pid), "fp", 0.95, {image_id: ids[0] for image_id in ids})
    assert {item.near for item in collect_images(labels, pid, CLASSIFICATION)} == {ids[0]}
    assert preview_split(labels, pid, CLASSIFICATION, SplitOptions())["units"] == 1


def test_the_frames_of_a_video_stay_in_one_part(stack, tmp_path, dataset):
    pid = import_folders(stack, dataset.build(tmp_path / "src", {"Crack": 12, "Free": 12}), per_class=12)
    projects, _, labels, _, _ = stack
    path = projects.path_of(pid) / IMAGES_FILE
    data = json.loads(path.read_text(encoding="utf-8"))
    for position, image_id in enumerate(sorted(data["images"], key=lambda key: data["images"][key]["group"])):
        data["images"][image_id]["group"] = f"video:{position // 6}"  # 4 videos of 6 frames, 2 per class
    path.write_text(json.dumps(data), encoding="utf-8")
    items = collect_images(labels, pid, CLASSIFICATION)
    parts = split_images(items, SplitOptions(seed=1)).parts
    video = {image_id: data["images"][image_id]["group"] for image_id in data["images"]}
    for frames in ({key for key, group in video.items() if group == name} for name in set(video.values())):
        assert sum(1 for ids in parts.values() if frames & set(ids)) == 1


def test_an_empty_type_gives_zeros_and_no_warning(stack):
    projects, _, labels, _, _ = stack
    pid = projects.create("Empty").id
    preview = preview_split(labels, pid, CLASSIFICATION, SplitOptions())
    assert [part["images"] for part in preview["parts"].values()] == [0, 0, 0]
    assert preview["few"] == [] and preview["classes"] == [] and preview["units"] == 0


def test_wrong_shares_are_refused(stack):
    projects, _, labels, _, _ = stack
    pid = projects.create("Empty").id
    with pytest.raises(SplitShares):
        preview_split(labels, pid, CLASSIFICATION, SplitOptions(shares=(50, 30, 30)))


def test_the_preview_lists_the_classes_a_part_holds_none_of(stack, tmp_path, dataset):
    pid = import_folders(stack, dataset.build(tmp_path / "src", {"Crack": 6}), per_class=6)
    projects, _, labels, _, _ = stack
    assert preview_split(labels, pid, CLASSIFICATION, SplitOptions())["empty"] == []
    ids = sorted(item.image_id for item in collect_images(labels, pid, CLASSIFICATION))
    save_groups(projects.path_of(pid), "fp", 0.95, {image_id: ids[0] for image_id in ids})
    empty = preview_split(labels, pid, CLASSIFICATION, SplitOptions())["empty"]
    assert len(empty) == 2 and {item["class"] for item in empty} == {item["class"] for item in empty[:1]}
    assert {item["part"] for item in empty} <= {"train", "val", "test"}
