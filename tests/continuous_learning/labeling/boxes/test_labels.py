"""Tests of labeling.boxes.labels."""

import json
from dataclasses import replace

import pytest
from tests.conftest import answer_of
from tests.continuous_learning.labeling.conftest import box, image_id

from continuous_learning.core.errors_data import ImageNotFound
from continuous_learning.core.errors_labels import (
    AbsentHasBoxes,
    BoxDegenerate,
    BoxOutside,
    InvalidProvenance,
)
from continuous_learning.core.errors_projects import ClassNotFound, TypeNotAvailable, TypeNotFound
from continuous_learning.labeling.boxes.labels import held_marks
from continuous_learning.labeling.classes import store as store_module
from continuous_learning.labeling.classes.constants import (
    ACCEPTED_BATCH,
    HUMAN,
)
from continuous_learning.labeling.classes.summaries import ObjectImport


def test_complete_and_absent_are_stored_in_the_block_and_counted(labels, boxes_project):
    pid, ids = boxes_project
    labels.set_boxes(pid, ids[0], [box("c002", [0.1, 0.1, 0.5, 0.5])], 0, complete=True)
    labels.set_boxes(pid, ids[1], [], 0, complete=True)
    absent = labels.set_boxes(pid, ids[2], [], 0, absent=["c003", "c003"])
    assert absent.absent == ("c003",) and absent.state == "labeled"
    block = json.loads(labels.path_of(pid, ids[1]).read_text(encoding="utf-8"))["types"]["detection"]
    assert block["complete"] is True and block["objects"] == [] and block["state"] == "labeled"
    summary = labels.summary(pid, annotation_type="detection")
    # Complete and No object are labeled; only a class marked absent is in progress, still to label
    assert (summary.labeled, summary.unlabeled, summary.complete) == (2, 2, 2)
    assert labels.get(pid, ids[2], annotation_type="detection").absent == ("c003",)
    with pytest.raises(AbsentHasBoxes) as caught:
        labels.set_boxes(pid, ids[0], [box("c002", [0.1, 0.1, 0.5, 0.5], "o1")], 1, absent=["c002"])
    assert caught.value.params == {"class": "c002"}


def test_saving_the_same_boxes_writes_nothing_and_clear_removes_them(labels, boxes_project):
    pid, ids = boxes_project
    first = labels.set_boxes(pid, ids[0], [box("c002", [0.1, 0.1, 0.5, 0.5])], 0, complete=True)
    again = labels.set_boxes(pid, ids[0], [box("c002", [0.1, 0.1, 0.5, 0.5], "o1")], 1, complete=True)
    assert again == first
    cleared = labels.clear(pid, ids[0], 1, annotation_type="detection")
    assert (cleared.rev, cleared.objects, cleared.complete, cleared.state) == (2, (), False, "unlabeled")


def test_set_boxes_checks_the_type_the_classes_and_the_image(labels, boxes_project, pid, ids):
    bpid, bids = boxes_project
    with pytest.raises(TypeNotAvailable):
        labels.set_boxes(bpid, bids[0], [], 0, annotation_type="classification")
    with pytest.raises(ClassNotFound):
        labels.set_boxes(bpid, bids[0], [box("c001", [0.1, 0.1, 0.5, 0.5])], 0)  # a classification class
    with pytest.raises(ClassNotFound):
        labels.set_boxes(bpid, bids[0], [], 0, absent=["c099"])
    with pytest.raises(InvalidProvenance):
        labels.set_boxes(bpid, bids[0], [box("c002", [0.1, 0.1, 0.5, 0.5], source="model")], 0)
    with pytest.raises(ImageNotFound):
        labels.set_boxes(bpid, "f" * 16, [], 0)
    with pytest.raises(BoxDegenerate):
        labels.set_boxes(bpid, bids[0], [box("c002", [0.1, 0.1, 0.1, 0.5])], 0)  # under 1 px of 4 px
    with pytest.raises(BoxOutside):
        labels.set_boxes(bpid, bids[0], [box("c002", [1.5, 0.1, 0.5, 0.5])], 0)
    with pytest.raises(TypeNotFound):
        labels.set_boxes(pid, ids[0], [], 0)  # the project of the fixture has no detection
    assert not labels.path_of(bpid, bids[0]).exists()


def test_marks_filter_complete_with_boxes_and_empty_images(labels, boxes_project):
    pid, ids = boxes_project
    labels.set_boxes(pid, ids[0], [box("c002", [0.1, 0.1, 0.5, 0.5])], 0, complete=True)
    labels.set_boxes(pid, ids[1], [box("c002", [0.1, 0.1, 0.5, 0.5])], 0)
    labels.set_boxes(pid, ids[2], [], 0, complete=True)
    labels.set_boxes(pid, ids[3], [], 0, absent=["c003"])
    found = {}
    for marks in ("complete", "boxes", "empty"):
        total, page = labels.list_images(pid, "all", 0, 10, annotation_type="detection", marks=marks)
        found[marks] = (total, [item.id for item, _ in page])
    assert found["complete"] == (2, [ids[0], ids[2]])
    assert found["boxes"] == (2, [ids[0], ids[1]])
    assert found["empty"] == (1, [ids[3]])  # absent is not complete


def test_the_box_dataset_reads_the_support_and_refuses_a_type_of_classes(labels, boxes_project):
    pid, ids = boxes_project
    labels.set_boxes(
        pid, ids[0], [box("c002", [0.1, 0.1, 0.5, 0.5]), box("c003", [0.5, 0.5, 0.4, 0.4])], 0, complete=True
    )
    labels.set_boxes(
        pid, ids[1], [box("c002", [0.1, 0.1, 0.5, 0.5], source=ACCEPTED_BATCH)], 0, complete=True
    )
    labels.set_boxes(pid, ids[2], [box("c002", [0.1, 0.1, 0.5, 0.5])], 0)  # In progress: never listed
    view = labels.box_dataset(pid)
    assert [line["image_id"] for line in view] == [
        ids[0]
    ]  # the bulk-accepted image teaches nothing by default
    assert [item["class"] for item in view[0]["objects"]] == ["c002", "c003"]
    assert view[0]["complete"] is True
    with pytest.raises(TypeNotAvailable):
        labels.box_dataset(pid, annotation_type="classification")


def test_the_box_dataset_reads_no_label_file_it_already_read_or_wrote(labels, boxes_project, monkeypatch):
    pid, ids = boxes_project
    read = []
    real = store_module.read_json
    monkeypatch.setattr(
        store_module, "read_json", lambda path, *args, **kw: read.append(path) or real(path, *args, **kw)
    )
    for image in ids[:3]:
        labels.set_boxes(pid, image, [box("c002", [0.1, 0.1, 0.5, 0.5])], 0, complete=True)
    assert len(labels.box_dataset(pid)) == 3
    labels.set_boxes(pid, ids[1], [box("c003", [0.1, 0.1, 0.5, 0.5])], 1, complete=True)
    read.clear()
    view = labels.box_dataset(pid)
    assert read == []  # every label was kept with the stamp of its write
    assert [line["objects"][0]["class"] for line in view] == ["c002", "c003", "c002"]


def test_imported_boxes_keep_or_replace_what_the_image_has(labels, boxes_project):
    pid, ids = boxes_project
    labels.set_boxes(pid, ids[0], [box("c002", [0.0, 0.0, 0.5, 0.5])], 0, absent=["c003"])
    other = [box("c003", [0.2, 0.2, 0.5, 0.5])]
    kept = answer_of(labels.import_box_batch(pid, [ObjectImport(ids[0], tuple(other), False)], False))
    assert (kept.outcome, kept.previous, kept.boxes) == ("kept", 1, 1)
    assert labels.get(pid, ids[0], annotation_type="detection").objects[0]["class"] == "c002"
    replaced = answer_of(labels.import_box_batch(pid, [ObjectImport(ids[0], tuple(other), False)], True))
    assert replaced.outcome == "replaced"
    now = labels.get(pid, ids[0], annotation_type="detection")
    assert [item["class"] for item in now.objects] == ["c003"] and now.absent == () and now.rev == 2
    empty = answer_of(
        labels.import_box_batch(pid, [ObjectImport(ids[1], (), True)], False)
    )  # explicitly empty: complete, no boxes
    assert empty.outcome == "set" and labels.get(pid, ids[1], annotation_type="detection").complete


def test_boxes_imported_again_with_the_rounding_of_a_format_are_the_same(labels, boxes_project):
    pid, ids = boxes_project
    answer_of(
        labels.import_box_batch(
            pid, [ObjectImport(ids[0], (box("c002", [0.0, 0.0, 0.5, 0.5]),), True)], False
        )
    )
    rounded = answer_of(
        labels.import_box_batch(
            pid, [ObjectImport(ids[0], (box("c002", [0.1, 0.1, 0.45, 0.55]),), True)], False
        )
    )
    assert rounded.outcome == "same"
    moved = answer_of(
        labels.import_box_batch(
            pid, [ObjectImport(ids[0], (box("c002", [0.5, 0.0, 0.5, 0.5]),), True)], False
        )
    )
    assert moved.outcome == "kept"


def test_a_box_reference_is_kept_apart_and_a_person_who_saves_boxes_sees_it(labels, boxes_project):
    pid, ids = boxes_project
    mine = [box("c002", [0.1, 0.1, 0.5, 0.5])]
    first = answer_of(
        labels.import_box_reference_batch(pid, [ObjectImport(ids[0], tuple(mine), False)], "measure_all")
    )
    assert (first.outcome, first.previous, first.boxes) == ("set", 0, 1)
    record = labels.get(pid, ids[0], annotation_type="detection")
    assert record.rev == 0 and record.objects == () and record.state == "unlabeled"
    assert record.reference is not None and record.reference.class_id == ""
    assert record.reference.seen_at is None
    block = json.loads(labels.path_of(pid, ids[0]).read_text(encoding="utf-8"))["types"]["detection"]
    assert "class" not in block["reference"] and block["reference"]["objects"][0]["id"] == "r1"
    assert labels.reference_ids(pid, "detection") == {ids[0]}
    assert labels.box_dataset(pid) == []
    assert (
        answer_of(
            labels.import_box_reference_batch(pid, [ObjectImport(ids[0], tuple(mine), False)], "measure_all")
        ).outcome
        == "same"
    )
    other = [box("c003", [0.1, 0.1, 0.5, 0.5])]
    changed = answer_of(
        labels.import_box_reference_batch(pid, [ObjectImport(ids[0], tuple(other), True)], "measure_all")
    )
    assert (changed.outcome, changed.previous) == ("replaced", 1)
    labels.set_boxes(pid, ids[0], [box("c002", [0.0, 0.0, 0.5, 0.5])], 0)
    seen = labels.get(pid, ids[0], annotation_type="detection").reference
    assert seen is not None and seen.seen_at is not None
    assert labels.reference_ids(pid, "detection") == set()


def test_a_box_reference_is_not_kept_for_an_image_taught_the_same_boxes(labels, boxes_project):
    pid, ids = boxes_project
    sample = [box("c002", [0.1, 0.1, 0.5, 0.5])]
    answer_of(labels.import_box_batch(pid, [ObjectImport(ids[0], tuple(sample), False)], False))
    assert (
        answer_of(
            labels.import_box_reference_batch(
                pid, [ObjectImport(ids[0], tuple(sample), False)], "measure_some"
            )
        ).outcome
        == "same"
    )
    assert labels.get(pid, ids[0], annotation_type="detection").reference is None
    labels.set_boxes(pid, ids[1], [box("c002", [0.5, 0.0, 0.5, 0.5])], 0)  # a person drew this one
    answer_of(
        labels.import_box_reference_batch(pid, [ObjectImport(ids[1], tuple(sample), False)], "measure_some")
    )
    pair = labels.get(pid, ids[1], annotation_type="detection").reference
    assert pair is not None and pair.seen_at is not None
    taught = answer_of(
        labels.import_box_batch(pid, [ObjectImport(ids[1], tuple(sample), False)], True)
    )  # importing as examples drops the reference
    assert taught.outcome == "replaced"
    assert labels.get(pid, ids[1], annotation_type="detection").reference is None


def test_promoting_box_references_makes_them_examples_with_the_import_provenance(labels, boxes_project):
    pid, ids = boxes_project
    mine = [box("c002", [0.1, 0.1, 0.5, 0.5]), box("c003", [0.5, 0.5, 0.4, 0.4])]
    answer_of(
        labels.import_box_reference_batch(pid, [ObjectImport(ids[0], tuple(mine), True)], "measure_all")
    )
    answer_of(
        labels.import_box_reference_batch(pid, [ObjectImport(ids[1], tuple(mine), False)], "measure_all")
    )
    labels.set_boxes(pid, ids[1], [box("c002", [0.0, 0.0, 0.5, 0.5])], 0)  # a person drew this one
    report = labels.promote_reference(pid, [ids[0], ids[0], ids[1], ids[2]], annotation_type="detection")
    assert report.updated == (ids[0],) and report.boxes == 2
    assert [(item.image_id, item.code) for item in report.failed] == [
        (ids[1], "no_reference"),
        (ids[2], "no_reference"),
    ]
    record = labels.get(pid, ids[0], annotation_type="detection")
    assert record.reference is None and record.complete and record.rev == 1
    assert [(item["class"], item["source"], item["via"]) for item in record.objects] == [
        ("c002", "human", "import"),
        ("c003", "human", "import"),
    ]
    assert labels.reference_ids(pid, "detection") == set()
    assert [item["image_id"] for item in labels.box_dataset(pid)] == [ids[0]]  # ids[1] was drawn, In progress
    assert (
        labels.promote_reference(pid, [ids[0]], annotation_type="detection").failed[0].code == "no_reference"
    )


def test_imported_boxes_check_the_type_the_classes_and_the_image(labels, boxes_project, pid, ids):
    bpid, bids = boxes_project
    far = [box("c001", [0.1, 0.1, 0.5, 0.5])]
    with pytest.raises(TypeNotAvailable):
        answer_of(
            labels.import_box_batch(
                bpid, [ObjectImport(bids[0], (), False)], False, annotation_type="classification"
            )
        )
    with pytest.raises(ClassNotFound):
        answer_of(
            labels.import_box_batch(bpid, [ObjectImport(bids[0], tuple(far), False)], False)
        )  # a classification class
    with pytest.raises(ClassNotFound):
        answer_of(
            labels.import_box_reference_batch(
                bpid, [ObjectImport(bids[0], (box("c099", [0.1, 0.1, 0.5, 0.5]),), False)], "measure_all"
            )
        )
    with pytest.raises(ImageNotFound):
        answer_of(labels.import_box_batch(bpid, [ObjectImport("f" * 16, (), False)], False))
    with pytest.raises(ImageNotFound):
        answer_of(labels.import_box_reference_batch(bpid, [ObjectImport("f" * 16, (), False)], "measure_all"))
    with pytest.raises(BoxOutside):
        answer_of(
            labels.import_box_batch(
                bpid, [ObjectImport(bids[0], (box("c002", [1.5, 0.1, 0.5, 0.5]),), False)], False
            )
        )
    with pytest.raises(TypeNotFound):
        answer_of(labels.import_box_batch(pid, [ObjectImport(ids[0], (), False)], False))
    assert not labels.path_of(bpid, bids[0]).exists()


def test_the_reference_of_boxes_counts_the_images_that_keep_a_box_of_each_class(labels, boxes_project):
    pid, ids = boxes_project
    answer_of(
        labels.import_box_reference_batch(
            pid, [ObjectImport(ids[0], tuple([box("c002", [0.1, 0.1, 0.5, 0.5])] * 2), False)], "measure_all"
        )
    )
    answer_of(
        labels.import_box_reference_batch(
            pid, [ObjectImport(ids[1], (box("c003", [0.1, 0.1, 0.5, 0.5]),), False)], "measure_all"
        )
    )
    reference = labels.summary(pid, annotation_type="detection").reference
    assert reference.total == 2 and reference.per_class == {"c002": 1, "c003": 1}
    labels.set_boxes(pid, ids[1], [box("c003", [0.0, 0.0, 0.5, 0.5])], 0)  # a person labelled it: it left
    assert labels.summary(pid, annotation_type="detection").reference.per_class == {"c002": 1, "c003": 0}


def test_an_image_with_boxes_of_two_classes_is_listed_once(labels, boxes_project):
    pid, ids = boxes_project
    labels.set_boxes(
        pid,
        ids[0],
        [
            box("c002", [0, 0, 0.5, 0.5]),
            box("c003", [0.5, 0.5, 0.5, 0.5]),
            box("c002", [0.25, 0.25, 0.5, 0.5]),
        ],
        0,
    )
    labels.set_boxes(pid, ids[1], [box("c003", [0, 0, 0.5, 0.5])], 0)
    total, page = labels.list_images(pid, "all", 0, 10, ["c002", "c003"], annotation_type="detection")
    assert total == 2 and [item.id for item, _ in page] == [ids[0], ids[1]]
    assert labels.list_images(pid, "all", 0, 10, "c002", annotation_type="detection")[0] == 1


def test_reserving_a_box_image_keeps_its_boxes_and_the_complete_mark_as_the_reference(labels, boxes_project):
    pid, ids = boxes_project
    labels.set_boxes(
        pid, ids[0], [box("c002", [0.1, 0.1, 0.5, 0.5]), box("c003", [0.5, 0.5, 0.4, 0.4])], 0, complete=True
    )
    labels.set_boxes(
        pid, ids[1], [], 0, complete=True
    )  # complete with no object: an empty image to measure on
    kept_to_teach = [box("c002", [0.1, 0.1, 0.5, 0.5]), box("c003", [0.5, 0.5, 0.4, 0.4])]
    labels.set_boxes(pid, ids[3], kept_to_teach, 0, complete=True)  # an example of each class stays
    report = labels.reserve(pid, [ids[0], ids[1], ids[2]], annotation_type="detection")
    assert report.updated == (ids[0], ids[1]) and report.boxes == 2
    assert [item.code for item in report.failed] == ["not_reservable"]
    record = labels.get(pid, ids[0], annotation_type="detection")
    assert record.objects == () and not record.complete and record.state == "unlabeled"
    assert [item["class"] for item in record.reference.objects] == ["c002", "c003"]
    assert record.reference.complete and record.reference.seen_at is None
    assert labels.reference_ids(pid, "detection") == {ids[0], ids[1]}
    assert all(
        ids[0] not in json.dumps(line) for line in labels.box_dataset(pid)
    )  # a reserved image never teaches
    assert labels.promote_reference(pid, [ids[0]], annotation_type="detection").boxes == 2
    assert labels.get(pid, ids[0], annotation_type="detection").complete


def test_boxes_accepted_in_a_batch_are_never_kept_to_measure(labels, boxes_project):
    pid, ids = boxes_project
    for number, iid in enumerate(ids):
        made = box("c002", [0.1, 0.1, 0.5, 0.5], source=ACCEPTED_BATCH if number < 2 else HUMAN)
        labels.set_boxes(pid, iid, [box("c003", [0.5, 0.5, 0.4, 0.4]), made], 0, complete=True)
    assert set(labels.reserve_share(pid, 90, annotation_type="detection").updated) <= {ids[2], ids[3]}
    report = labels.reserve(pid, [ids[0]], annotation_type="detection")
    assert (report.updated, [item.code for item in report.failed]) == ((), ["not_reservable"])


def test_reserving_a_share_of_boxes_draws_for_the_rarest_class(labels, boxes_project):
    pid, ids = boxes_project
    for iid in ids:
        labels.set_boxes(pid, iid, [box("c002", [0.1, 0.1, 0.5, 0.5])], 0, complete=True)
    labels.set_boxes(
        pid, ids[0], [box("c002", [0.1, 0.1, 0.5, 0.5]), box("c003", [0.5, 0.5, 0.4, 0.4])], 1, complete=True
    )
    report = labels.reserve_share(pid, 50, annotation_type="detection")
    assert len(report.updated) == 2 and ids[0] not in report.updated  # it counts for c003, a class of one


def test_a_batch_of_imported_boxes_answers_each_image_and_a_failure_does_not_stop_the_others(
    labels, boxes_project
):
    pid, ids = boxes_project
    scratch = (box("c002", [0.0, 0.0, 0.5, 0.5]),)
    wanted = [
        ObjectImport(ids[0], scratch, False),
        ObjectImport(ids[1], (box("c001", [0.0, 0.0, 0.5, 0.5]),), False),  # a class of another type
        ObjectImport(image_id(99), scratch, False),
    ]
    answers = labels.import_box_batch(pid, wanted, False, annotation_type="detection")
    assert answers[ids[0]].outcome == "set"
    assert isinstance(answers[ids[1]], ClassNotFound) and isinstance(answers[image_id(99)], ImageNotFound)
    assert labels.get(pid, ids[0], annotation_type="detection").objects[0]["class"] == "c002"
    kept = labels.import_box_reference_batch(pid, [ObjectImport(ids[2], scratch, True)], "measure_all")
    assert kept[ids[2]].outcome == "set"
    assert labels.get(pid, ids[2], annotation_type="detection").reference.complete


def test_an_imported_box_held_in_its_track_file_stays_held(labels, boxes_project):
    pid, ids = boxes_project
    wanted = (
        replace(box("c002", [0.0, 0.0, 0.5, 0.5]), track=3, interpolated=True),
        replace(box("c002", [0.5, 0.5, 0.5, 0.5]), track=4),
        replace(box("c002", [0.0, 0.5, 0.5, 0.5]), interpolated=True),  # no track: nothing to hold
    )
    answer_of(labels.import_box_batch(pid, [ObjectImport(ids[0], wanted, True)], True))
    found = labels.get(pid, ids[0], annotation_type="detection").objects
    assert [(item.get("track"), bool(item.get("interpolated"))) for item in found] == [
        (3, True),
        (4, False),
        (None, False),
    ]


def test_held_marks_leaves_the_other_kinds_and_an_empty_import_alone():
    outline = {"id": "o1", "kind": "polygon", "class": "c002"}
    assert held_marks((outline,), []) == (outline,)
