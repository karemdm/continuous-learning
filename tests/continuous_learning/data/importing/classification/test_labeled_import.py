"""Tests of classification.labeled_import."""

import pytest

from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.data.groups import save_groups
from continuous_learning.data.importing.classification.labeled_csv import scan_csv
from continuous_learning.data.importing.classification.labeled_folder import ROOT, scan_folder
from continuous_learning.data.importing.classification.labeled_import import submit_import_labeled
from continuous_learning.data.importing.classification.labeled_names import NEW
from continuous_learning.data.importing.classification.labeled_plan import ClassChoice
from continuous_learning.data.media.image_collect import check_folder, hash_file
from continuous_learning.data.media.tags import Tags

WAIT = 20


def purpose_run(stack, pid, scan, purpose, per_class=5, seed=None):
    projects, images, labels, classes, scheduler = stack
    choices = [ClassChoice("Crack", NEW), ClassChoice("Free", NEW)]
    job = submit_import_labeled(
        scheduler,
        images,
        labels,
        classes,
        pid,
        scan,
        choices,
        False,
        False,
        {},
        purpose=purpose,
        per_class=per_class,
        seed=seed,
    )
    return scheduler.wait(job.id, WAIT)


def test_teaching_from_a_few_keeps_the_rest_as_reference_and_a_repeat_keeps_the_choice(
    stack, pid, tmp_path, dataset
):
    root = dataset.build(tmp_path / "src", {"Crack": 12, "Free": 3})
    found = scan_folder(check_folder(str(root)), ROOT, 1)
    ended = purpose_run(stack, pid, found.scan, "teach_some")
    labels = ended.result["labels"]
    assert (labels["purpose"], labels["per_class"], labels["taught"], labels["reference"]) == (
        "teach_some",
        5,
        8,
        7,
    )
    assert ended.params["purpose"] == "teach_some" and ended.params["seed"] == labels["seed"]
    summary = stack[2].summary(pid)
    assert summary.labeled == 8 and summary.per_class == {"c001": 5, "c002": 3}
    assert (summary.reference.total, summary.reference.per_class) == (7, {"c001": 7, "c002": 0})
    taught = set(stack[2].support(pid))
    again = purpose_run(stack, pid, found.scan, "teach_some")
    assert again.result["counts"]["duplicates"] == 15 and again.result["labels"]["same"] == 8
    assert again.result["labels"]["reference"] == 0  # nothing new was kept to measure
    assert set(stack[2].support(pid)) == taught and stack[2].summary(pid).reference.total == 7


def test_keeping_all_to_measure_teaches_nothing_and_teaching_all_teaches_everything(
    stack, pid, tmp_path, dataset
):
    root = dataset.build(tmp_path / "src", {"Crack": 4, "Free": 3})
    found = scan_folder(check_folder(str(root)), ROOT, 1)
    ended = purpose_run(stack, pid, found.scan, "measure_all")
    assert ended.result["labels"]["taught"] == 0 and ended.result["labels"]["reference"] == 7
    summary = stack[2].summary(pid)
    assert (summary.labeled, summary.reference.total, stack[2].support(pid)) == (0, 7, {})
    stored = [stack[2].get(pid, image).reference for image in stack[1].load(pid)]
    assert {item.via for item in stored} == {"measure_all"}
    purpose_run(stack, pid, found.scan, "teach_all")  # the dataset's own labels now teach: they move
    summary = stack[2].summary(pid)
    assert (summary.labeled, summary.reference.total) == (7, 0)


def test_the_seed_of_the_request_changes_the_draw_and_a_bad_purpose_is_refused(stack, pid, tmp_path, dataset):
    root = dataset.build(tmp_path / "src", {"Crack": 12, "Free": 12})
    found = scan_folder(check_folder(str(root)), ROOT, 1)
    purpose_run(stack, pid, found.scan, "teach_some", 3, seed=1)
    first = set(stack[2].support(pid))
    other = stack[0].create("Other").id
    same = purpose_run(stack, other, found.scan, "teach_some", 3, seed=1)
    assert set(stack[2].support(other)) == first and same.result["labels"]["seed"] == 1
    third = stack[0].create("Third").id
    purpose_run(stack, third, found.scan, "teach_some", 3, seed=2)
    assert len(first) == 6 and set(stack[2].support(third)) != first
    projects, images, labels, classes, scheduler = stack
    with pytest.raises(InvalidRequest):
        submit_import_labeled(
            scheduler, images, labels, classes, pid, found.scan, [], False, False, {}, purpose="all"
        )
    with pytest.raises(InvalidRequest):
        submit_import_labeled(
            scheduler, images, labels, classes, pid, found.scan, [], False, False, {}, per_class=0
        )


def test_a_near_duplicate_group_of_a_class_folder_teaches_whole(stack, pid, tmp_path, dataset):
    root = dataset.build(tmp_path / "src", {"Crack": 12})
    files = sorted((root / "Crack").glob("*.jpg"), key=lambda path: int(path.stem))
    ids = [hash_file(path) for path in files]
    near = {image_id: ids[(n // 3) * 3] for n, image_id in enumerate(ids)}  # four groups of three
    save_groups(stack[0].path_of(pid), "fp", 0.95, near)
    found = scan_folder(check_folder(str(root)), ROOT, 1)
    purpose_run(stack, pid, found.scan, "teach_some", 3, seed=11)
    taught = set(stack[2].support(pid))
    groups = {near[image_id] for image_id in taught}
    assert len(taught) == 3 and len(groups) == 1 and taught == {i for i in ids if near[i] in groups}


def test_the_images_an_export_kept_to_measure_stay_kept_to_measure_whatever_the_purpose(
    stack, pid, tmp_path, dataset
):
    root = dataset.build(tmp_path / "export" / "images", {"Crack": 4, "Free": 3}).parent
    dataset.build(root / "reference", {"Crack": 2})
    (root / "manifest.json").write_text('{"files": []}', encoding="utf-8")
    (root / "labels.csv").write_text("file,class_name\n", encoding="utf-8")
    found = scan_folder(check_folder(str(root)))
    assert (found.anchor, found.level, len(found.scan.measure)) == (ROOT, 2, 2)
    labels = purpose_run(stack, pid, found.scan, "teach_all").result["labels"]
    assert (labels["taught"], labels["reference"], labels["kept_by_export"]) == (7, 2, 2)
    summary = stack[2].summary(pid)
    assert (summary.labeled, summary.reference.total) == (7, 2)


def test_the_tags_an_export_wrote_come_back_on_its_images(stack, pid, tmp_path, dataset):
    root = dataset.build(tmp_path / "export" / "images", {"Crack": 2, "Free": 1}).parent
    (root / "manifest.json").write_text('{"files": []}', encoding="utf-8")
    rows = "file,class_name,tags\nimages/Crack/0.jpg,Crack,night;Blurry\nimages/Free/0.jpg,Free,night\n"
    (root / "labels.csv").write_text(rows, encoding="utf-8")
    found = scan_folder(check_folder(str(root)))
    assert sorted(found.scan.tags.values()) == [("night",), ("night", "Blurry")]
    purpose_run(stack, pid, found.scan, "teach_all")
    tagged = Tags(stack[0]).of_images(pid)
    assert sorted(len(names) for names in tagged.values()) == [1, 2]
    assert dict(Tags(stack[0]).counts(pid)) == {"Blurry": 1, "night": 2}


def test_an_image_that_kept_its_own_label_is_not_counted_as_taught_by_the_import(
    stack, pid, tmp_path, dataset
):
    root = dataset.build(tmp_path / "first", {"Crack": 2, "Free": 1})
    purpose_run(stack, pid, scan_folder(check_folder(str(root))).scan, "teach_all")
    other = tmp_path / "again" / "Free"
    other.mkdir(parents=True)
    for number in range(2):  # the same images under another class: they keep Crack (no replace)
        (other / f"{number}.jpg").write_bytes((root / "Crack" / f"{number}.jpg").read_bytes())
    found = scan_folder(check_folder(str(tmp_path / "again")))
    labels = purpose_run(stack, pid, found.scan, "teach_all").result["labels"]
    assert (labels["kept"], labels["set"], labels["to_label"]) == (2, 0, 2)
    assert labels["taught"] == 0  # nothing the import set teaches: they still teach their own class


def test_the_result_names_the_files_that_are_not_images(stack, pid, tmp_path, dataset):
    root = dataset.build(tmp_path / "src", {"Crack": 2, "Free": 2})
    (root / "labels.csv").write_text("x", encoding="utf-8")
    ended = purpose_run(stack, pid, scan_folder(check_folder(str(root)), ROOT, 1).scan, "teach_all")
    assert ended.result["counts"]["ignored"] == 1
    assert ended.result["ignored"] == ["labels.csv"] and ended.result["ignored_omitted"] == 0


def test_a_file_a_csv_lists_twice_with_two_classes_is_a_conflict_and_not_a_duplicate(
    stack, pid, tmp_path, make_image
):
    make_image(tmp_path / "a.jpg", seed=1)
    make_image(tmp_path / "b.jpg", seed=2)
    (tmp_path / "t.csv").write_text("file,class\na.jpg,Crack\na.jpg,Free\nb.jpg,Free\n", encoding="utf-8")
    scan = scan_csv(tmp_path / "t.csv", None, None).scan
    ended = purpose_run(stack, pid, scan, "teach_all")
    assert ended.result["counts"]["duplicates"] == 0 and ended.result["duplicates"] == []
    assert ended.result["labels"]["in_import"] == 1
