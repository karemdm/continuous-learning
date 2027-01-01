"""Tests of labeling.classes.queries."""

import json
import time

import pytest
from tests.continuous_learning.labeling.conftest import box, box_answer, fake_images, guess, image_id

from continuous_learning.core.errors_data import ImageNotFound
from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.core.errors_projects import (
    ClassInUse,
    ProjectNotFound,
    TypeNotAvailable,
    TypeNotFound,
)
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes import store as store_module
from continuous_learning.labeling.classes.constants import (
    CONFIRMED,
)
from continuous_learning.labeling.classes.label_index import LabelEntry, LabelIndex, save_cache
from continuous_learning.labeling.classes.records import LabelFile, LabelRecord
from continuous_learning.labeling.classes.review import ReviewOp
from continuous_learning.labeling.classes.summaries import ClassImport, LabelCounts
from continuous_learning.labeling.labels import Labels
from continuous_learning.projects.annotation_types import TypeFacts
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.projects import Projects


def test_reference_ids_are_the_images_with_a_reference_nobody_labelled(labels, pid, ids):
    labels.import_references(pid, [ClassImport(ids[0], "c001")], "measure_all")
    labels.import_references(pid, [ClassImport(ids[1], "c002")], "measure_all")
    assert labels.reference_ids(pid, "classification") == {ids[0], ids[1]}
    labels.set_class(pid, ids[1], "c001", 0)  # a person labels it: it leaves the evaluation
    assert labels.reference_ids(pid, "classification") == {ids[0]}
    labels.discard(pid, [ids[0]])
    assert labels.reference_ids(pid, "classification") == set()
    with pytest.raises(TypeNotFound):
        labels.reference_ids(pid, "detection")


def test_revisions_give_the_rev_of_each_labelled_image(labels, pid, ids):
    assert labels.revisions(pid, "classification") == {}
    labels.set_class(pid, ids[0], "c001", 0)
    labels.set_class(pid, ids[0], "c002", 1)
    labels.set_class(pid, ids[2], "c001", 0)
    assert labels.revisions(pid, "classification") == {ids[0]: 2, ids[2]: 1}
    with pytest.raises(TypeNotFound):
        labels.revisions(pid, "detection")


def test_the_list_can_be_limited_to_some_images_in_their_order(labels, pid, ids):
    labels.set_class(pid, ids[1], "c001", 0)
    labels.set_class(pid, ids[4], "c001", 0)
    chosen = [ids[4], ids[1], ids[2], "f" * 16]  # an id the project lacks is skipped
    total, page = labels.list_images(pid, "all", 0, 10, only=chosen)
    assert total == 3 and [item.id for item, _ in page] == [ids[4], ids[1], ids[2]]
    total, page = labels.list_images(pid, "labeled", 0, 10, only=chosen)
    assert total == 2 and [item.id for item, _ in page] == [ids[4], ids[1]]
    total, page = labels.list_images(pid, "unlabeled", 0, 10, only=chosen)
    assert total == 1 and [item.id for item, _ in page] == [ids[2]]
    total, page = labels.list_images(pid, "all", 1, 1, class_id="c001", only=chosen)
    assert total == 2 and [item.id for item, _ in page] == [ids[1]]
    assert labels.list_images(pid, "all", 0, 10, only=[]) == (0, [])


def test_the_list_filters_by_class(labels, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0)
    labels.set_class(pid, ids[2], "c002", 0)
    labels.set_class(pid, ids[3], "c001", 0)
    total, page = labels.list_images(pid, "all", 0, 10, class_id="c001")
    assert total == 2 and [item.id for item, _ in page] == [ids[0], ids[3]]
    assert labels.list_images(pid, "unlabeled", 0, 10, "c001") == (0, [])  # the class composes with the state
    total, page = labels.list_images(pid, "labeled", 1, 10, "c001")
    assert total == 2 and [item.id for item, _ in page] == [ids[3]]
    assert labels.list_images(pid, "all", 0, 10, "c099") == (0, [])


def test_the_list_filters_by_part_of_the_file_name_and_composes_with_the_rest(labels, pid, ids):
    labels.set_class(pid, ids[2], "c001", 0)
    labels.set_class(pid, ids[4], "c001", 0)
    total, page = labels.list_images(pid, "all", 0, 10, name="3.jpg")
    assert total == 1 and [item.id for item, _ in page] == [ids[2]]
    total, page = labels.list_images(
        pid, "all", 0, 10, name="  .JPG "
    )  # case and surrounding spaces do not matter
    assert total == 6 and len(page) == 6
    assert (
        labels.list_images(pid, "all", 0, 10, name="   ")[0] == 6
        and labels.list_images(pid, "all", 0, 10, name="")[0] == 6
    )
    assert labels.list_images(pid, "all", 0, 10, name="nothing") == (0, [])
    assert labels.list_images(pid, "unlabeled", 0, 10, name="3") == (
        0,
        [],
    )  # the name composes with the state
    total, page = labels.list_images(pid, "labeled", 0, 10, class_id="c001", name="5")
    assert total == 1 and [item.id for item, _ in page] == [ids[4]]
    total, page = labels.list_images(pid, "all", 0, 10, only=[ids[4], ids[2], ids[0]], name="jpg")
    assert [item.id for item, _ in page] == [ids[4], ids[2], ids[0]]  # the order of the scope stays
    assert labels.list_images(pid, "all", 0, 10, only=[ids[0]], name="3") == (0, [])
    total, page = labels.list_images(pid, "all", 1, 1, name="jpg")
    assert total == 6 and [item.id for item, _ in page] == [ids[1]]


def test_summary_of_a_project_without_images_or_labels(labels, projects, pid):
    summary = labels.summary(pid)
    assert (summary.total_images, summary.labeled, summary.unlabeled) == (0, 0, 0)
    assert summary.per_class == {"c001": 0, "c002": 0}
    assert labels.list_images(pid, "all", 0, 10) == (0, [])


def test_a_summary_of_some_images_counts_only_those(labels, pid, ids):
    labels.bulk_set(pid, ids[:3], "c001")
    labels.import_references(pid, [ClassImport(ids[4], "c002")], "measure_all")
    # an unknown id is left out
    summary = labels.summary(pid, only=[ids[0], ids[3], ids[4], "0000000000000fff"])
    assert (summary.total_images, summary.labeled, summary.unlabeled) == (3, 1, 2)
    assert summary.per_class == {"c001": 1, "c002": 0} and summary.reference.total == 1


def test_the_summary_of_the_project_is_kept_until_a_label_the_images_or_the_classes_change(
    labels, images, classes, pid, ids
):
    labels.bulk_set(pid, ids[:2], "c001")
    first = labels.summary(pid)
    assert labels.summary(pid) is first and labels.summary(pid, only=ids[:2]) is not first
    labels.set_class(pid, ids[2], "c002", 0)
    second = labels.summary(pid)
    assert second is not first and (second.labeled, second.per_class["c002"]) == (3, 1)
    assert labels.summary(pid) is second
    labels.clear(pid, ids[2], 1)
    assert labels.summary(pid).labeled == 2
    images.remove(pid, [ids[0]])
    assert labels.summary(pid).total_images == 5
    kept = labels.summary(pid)
    classes.add(pid, "New")
    assert labels.summary(pid) is not kept and len(labels.summary(pid).per_class) == 3


def test_removing_images_removes_their_labels(labels, images, pid, ids):
    labels.bulk_set(pid, ids, "c001")
    assert images.remove(pid, [ids[0], ids[1]]) == [ids[0], ids[1]]
    assert not labels.path_of(pid, ids[0]).exists()
    assert labels.path_of(pid, ids[2]).exists()
    summary = labels.summary(pid)
    assert (summary.total_images, summary.labeled, summary.per_class["c001"]) == (4, 4, 4)
    assert labels.count_class(pid, "c001") == 4


def test_a_label_of_an_image_the_project_no_longer_lists_is_ignored(labels, projects, pid, ids):
    labels.bulk_set(pid, ids, "c001")
    fake_images(projects, pid, 4)  # the index lost two images behind the labels' back
    summary = labels.summary(pid)
    assert (summary.total_images, summary.labeled, summary.per_class["c001"]) == (4, 4, 4)
    assert set(labels.support(pid)) == set(ids[:4]) and labels.count_class(pid, "c001") == 4
    with pytest.raises(ImageNotFound):
        labels.get(pid, ids[5])


def test_5000_labels_summary_filters_and_counts_are_read_from_the_index(projects, images, pid, monkeypatch):
    count = 5000
    ids = fake_images(projects, pid, count)
    folder = projects.path_of(pid) / "labels"
    folder.mkdir()
    index = LabelIndex()
    for position, key in enumerate(ids[: count // 2]):
        item = LabelFile(key).with_record(LabelRecord(key, 1)).to_json()
        class_id = f"c00{position % 2 + 1}"
        item["image_classes"] = [{"class": class_id, "source": "human", "at": "t"}]
        path = folder / f"{key}.json"
        path.write_text(json.dumps(item), encoding="utf-8")
        info = path.stat()
        index.put(LabelEntry(key, 1, class_id, "human"), (info.st_mtime_ns, info.st_size))
    # The index of a server that ran before (building it by reading the files is covered with few files above;
    # reading thousands of cold files depends on the disk and the antivirus, so it is not timed here).
    save_cache(index, projects.path_of(pid) / "labels.index.json")
    reads = []
    original = Labels._entry_of
    monkeypatch.setattr(
        Labels,
        "_entry_of",
        staticmethod(lambda annotation_type, path: reads.append(path) or original(annotation_type, path)),
    )
    restarted = Labels(projects, images)
    for _ in range(20):
        summary = restarted.summary(pid)
        total, page = restarted.list_images(pid, "unlabeled", 0, 200)
        restarted.count_class(pid, "c001")
        restarted.support(pid)
    assert reads == []  # not one label file was opened after the restart
    assert summary.per_class == {"c001": count // 4, "c002": count // 4}
    assert total == count // 2 and len(page) == 200


RELEASED_KEYS = [
    "format_version",
    "image_id",
    "rev",
    "state",
    "image_classes",
    "objects",
    "suggestions",
    "rejected_suggestions",
    "updated",
]


def test_counts_filters_and_support_are_per_type(labels, two_types):
    pid, ids = two_types
    labels.bulk_set(pid, ids[:3], "c001")
    labels.set_class(pid, ids[3], "c004", 0, annotation_type="detection")
    detection = labels.summary(pid, annotation_type="detection")
    assert (detection.labeled, detection.per_class) == (1, {"c002": 0, "c004": 1})
    assert labels.summary(pid).labeled == 3
    total, page = labels.list_images(pid, "labeled", 0, 10, annotation_type="detection")
    assert total == 1 and page[0][0].id == ids[3]
    assert list(labels.support(pid, annotation_type="detection")) == [ids[3]]
    assert labels.count_class(pid, "c004", "detection") == 1 and labels.count_class(pid, "c004") == 0
    assert labels.count_labeled(pid, "detection") == 1 and labels.count_labeled(pid, "classification") == 3
    assert (
        labels.type_facts(pid, "detection").labeled == 1
        and labels.type_facts(pid, "classification").labeled == 3
    )


def read_sets(labels, pid):
    """The answers the store keeps between writes: the sets of ids, the support and two listed pages."""
    return (
        labels.labeled_ids(pid, "classification"),
        labels.reference_ids(pid, "classification"),
        labels.support(pid),
        [item.id for item, _ in labels.list_images(pid, "unlabeled", 0, 99)[1]],
        [item.id for item, _ in labels.list_images(pid, "labeled", 0, 99, "c001")[1]],
    )


def test_the_sets_and_lists_follow_every_write_the_exclusions_and_the_removal_after_they_were_kept(
    labels, images, pid, ids
):
    assert read_sets(labels, pid)[:3] == (set(), set(), {})
    labels.set_class(pid, ids[0], "c001", 0)
    labels.import_references(pid, [ClassImport(ids[1], "c001")], "measure_all")
    assert read_sets(labels, pid) == (
        {ids[0]},
        {ids[1]},
        {ids[0]: "c001"},
        ids[1:],
        [ids[0]],
    )
    labels.set_class(pid, ids[1], "c001", 0)  # it leaves the evaluation
    assert read_sets(labels, pid)[:2] == ({ids[0], ids[1]}, set())
    images.exclusions.exclude(pid, ids[:1])
    assert read_sets(labels, pid) == ({ids[1]}, set(), {ids[1]: "c001"}, ids[2:], [ids[1]])
    images.exclusions.restore(pid, ids[:1])
    assert read_sets(labels, pid)[2] == {ids[0]: "c001", ids[1]: "c001"}
    images.remove(pid, [ids[0]])
    assert read_sets(labels, pid) == ({ids[1]}, set(), {ids[1]: "c001"}, ids[2:], [ids[1]])


def test_the_support_is_a_copy_the_caller_may_change(labels, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0)
    labels.support(pid).clear()
    assert labels.support(pid) == {ids[0]: "c001"}


def test_the_facts_of_a_type_follow_every_write_after_they_were_kept(labels, two_types):
    pid, ids = two_types
    assert labels.type_facts(pid, "classification") == TypeFacts(0, 0, False)
    labels.bulk_set(pid, ids[:2], "c001")  # the facts above are kept; the writes must not leave them stale
    assert labels.type_facts(pid, "classification") == TypeFacts(2, 0, True)
    assert labels.type_facts(pid, "classification") == TypeFacts(2, 0, True)
    labels.clear(pid, ids[0], 1)
    assert labels.type_facts(pid, "classification").labeled == 1
    assert labels.type_facts(pid, "detection") == TypeFacts(0, 0, False)


def test_the_facts_count_the_images_the_project_lists_but_a_label_in_the_trash_still_uses_the_type(
    labels, images, two_types
):
    pid, ids = two_types
    labels.bulk_set(pid, ids[:3], "c001")
    assert labels.type_facts(pid, "classification") == TypeFacts(3, 0, True)
    images.exclusions.exclude(pid, ids[:3])  # the facts above are kept; the images they cover changed
    assert labels.type_facts(pid, "classification") == TypeFacts(0, 0, True)
    images.exclusions.restore(pid, ids[:1])
    assert labels.type_facts(pid, "classification") == TypeFacts(1, 0, True)


def test_discard_removes_the_file_of_every_type(labels, images, two_types):
    pid, ids = two_types
    labels.set_class(pid, ids[0], "c001", 0)
    labels.set_class(pid, ids[0], "c002", 0, annotation_type="detection")
    labels.summary(pid, annotation_type="detection")
    images.remove(pid, [ids[0]])
    assert not labels.path_of(pid, ids[0]).exists()
    assert labels.summary(pid).labeled == 0 and labels.summary(pid, annotation_type="detection").labeled == 0


def test_a_type_the_project_does_not_have_is_refused(labels, pid, ids):
    for call in (
        lambda: labels.get(pid, ids[0], annotation_type="detection"),
        lambda: labels.clear(pid, ids[0], 0, annotation_type="detection"),
        lambda: labels.summary(pid, annotation_type="detection"),
        lambda: labels.list_images(pid, "all", 0, 10, annotation_type="detection"),
        lambda: labels.support(pid, annotation_type="detection"),
    ):
        with pytest.raises(TypeNotFound):
            call()


def test_a_person_labelling_an_image_with_a_reference_takes_it_out_of_the_evaluation(labels, pid, ids):
    for image, reference in zip(ids[:4], ("c001", "c001", "c002", "c002"), strict=True):
        labels.import_references(pid, [ClassImport(image, reference)], "measure_all")
    summary = labels.summary(pid).reference
    assert (summary.total, summary.seen, summary.paired, summary.agree) == (4, 0, 0, 0)
    assert summary.per_class == {"c001": 2, "c002": 2}
    labels.set_class(pid, ids[0], "c001", 0)  # agrees
    labels.set_class(pid, ids[2], "c001", 0)  # disagrees
    summary = labels.summary(pid).reference
    assert (summary.total, summary.seen, summary.paired, summary.agree) == (2, 2, 2, 1)
    assert summary.per_class == {"c001": 1, "c002": 1}
    record = labels.get(pid, ids[0])
    assert record.reference.seen_at is not None and record.class_label.class_id == "c001"
    roles = {
        role: labels.list_images(pid, "all", 0, 10, role=role)[0]
        for role in ("measure", "taught", "unlabeled")
    }
    assert roles == {"measure": 2, "taught": 2, "unlabeled": 2}
    assert sorted(labels.roles(pid, "classification").values()) == ["measure", "measure", "taught", "taught"]
    labels.clear(pid, ids[0], 1)  # the image stays seen: it does not come back to the evaluation
    assert labels.summary(pid).reference.total == 2
    assert labels.list_images(pid, "all", 0, 10, role="measure")[0] == 2


def test_the_index_keeps_the_reference_after_a_restart(tmp_path):
    root = tmp_path / "ws"
    with Workspace.open(root) as workspace:
        projects = Projects(workspace)
        store = Labels(projects, Images(projects))
        created = projects.create("P")
        Classes(projects, store.count_class).add(created.id, "A")
        found = fake_images(projects, created.id, 2)
        store.import_references(created.id, [ClassImport(found[0], "c001")], "measure_all")
        store.flush()
    with Workspace.open(root) as workspace:
        projects = Projects(workspace)
        store = Labels(projects, Images(projects))
        summary = store.summary(created.id).reference
        assert (summary.total, summary.per_class) == (1, {"c001": 1})


def test_a_guess_is_never_a_label_and_leaves_the_support_alone(labels, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0, CONFIRMED)
    labels.suggest_many(pid, [(ids[i], guess("c001")) for i in range(1, 6)])
    assert labels.support(pid) == {ids[0]: "c001"} and labels.summary(pid).labeled == 1


def test_the_list_filters_by_the_level_of_the_guess_among_the_unlabelled(labels, pid, ids):
    levels = ["likely", "uncertain", "dont_know", "likely", "uncertain", "likely"]
    labels.suggest_many(pid, [(ids[i], guess("c001", level)) for i, level in enumerate(levels)])
    labels.set_class(pid, ids[0], "c002", 0)  # a person labelled a "likely" one: it leaves the filter
    total, page = labels.list_images(pid, "all", 0, 10, level="likely")
    assert total == 2 and [item.id for item, _ in page] == [ids[3], ids[5]]
    assert labels.list_images(pid, "all", 0, 10, level="dont_know")[0] == 1
    assert labels.list_images(pid, "all", 0, 10, level="uncertain")[0] == 2


def test_suggestions_give_the_guess_of_an_unlabelled_image_that_may_show_it(labels, pid, ids):
    labels.suggest_many(pid, [(ids[0], guess("c001", "likely")), (ids[1], guess("c002", "uncertain"))])
    labels.set_class(pid, ids[0], "c001", 0)  # labelled by a person: its guess is not shown any more
    assert labels.suggestions(pid, "classification") == {ids[1]: ("c002", "uncertain")}


def test_the_review_list_holds_only_pending_images_in_review_order(labels, pid, ids):
    levels = ["likely", "uncertain", "dont_know", "likely", "uncertain"]
    labels.suggest_many(pid, [(ids[i], guess("c001", level)) for i, level in enumerate(levels)])
    labels.set_class(pid, ids[1], "c002", 0)  # validated: it leaves the list at once
    total, page = labels.list_images(pid, "all", 0, 10, suggested=True, review_order=True)
    assert total == 4 and [item.id for item, _ in page] == [ids[4], ids[2], ids[0], ids[3]]
    total, page = labels.list_images(pid, "all", 0, 10, suggested=True, level=["likely", "dont_know"])
    assert total == 3 and [item.id for item, _ in page] == [ids[0], ids[2], ids[3]]
    # pages never repeat an image
    first = labels.list_images(pid, "all", 0, 2, suggested=True, review_order=True)[1]
    second = labels.list_images(pid, "all", 2, 2, suggested=True, review_order=True)[1]
    assert [item.id for item, _ in first + second] == [ids[4], ids[2], ids[0], ids[3]]


def test_an_image_kept_to_measure_is_held_back_from_the_review_unless_asked(labels, pid, ids):
    labels.import_references(pid, [ClassImport(ids[0], "c001")], "measure_some")
    labels.suggest_many(pid, [(ids[0], guess("c001")), (ids[1], guess("c002"))])
    assert labels.list_images(pid, "all", 0, 10, suggested=True)[0] == 1
    assert labels.list_images(pid, "all", 0, 10, level="likely")[0] == 1
    total, page = labels.list_images(pid, "all", 0, 10, suggested=True, include_reference=True)
    assert total == 2 and page[0][0].id == ids[0]
    counts = labels.review_summary(pid)
    assert (counts.to_review, counts.held_back, counts.to_label, counts.kept) == (1, 1, 4, 1)
    to_label = labels.list_images(pid, "all", 0, 10, suggested=False)
    assert to_label[0] == 4 and ids[0] not in [item.id for item, _ in to_label[1]]  # not work to do
    assert labels.list_images(pid, "all", 0, 10, suggested=False, include_reference=True)[0] == 4
    assert labels.review_summary(pid, include_reference=True).to_review == 2


def test_count_for_adds_labels_references_and_suggestions_of_the_images_asked(labels, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0)
    labels.set_class(pid, ids[1], "c002", 0)
    labels.import_references(pid, [ClassImport(ids[2], "c001")], "measure_all")
    labels.suggest(pid, ids[3], "c001", 0.9, 1, "r1")
    labels.suggest(pid, ids[2], "c001", 0.9, 1, "r1")  # on an image kept to measure: nobody reviews it
    everything = labels.count_for(pid, ids)
    assert (everything.labels, everything.references, everything.suggestions) == (2, 1, 1)
    some = labels.count_for(pid, [ids[0], ids[2], image_id(99)])  # an id the project does not have is ignored
    assert (some.labels, some.references, some.suggestions) == (1, 1, 0)
    assert labels.count_for(pid, []) == LabelCounts(0, 0, 0)
    with pytest.raises(ProjectNotFound):
        labels.count_for("p9999", ids)


def test_counts_per_class_filters_and_class_use_read_the_boxes(labels, classes, boxes_project):
    pid, ids = boxes_project
    two = [box("c002", [0.1, 0.1, 0.5, 0.5]), box("c002", [0.5, 0.5, 0.4, 0.4])]
    labels.set_boxes(pid, ids[0], [*two, box("c003", [0.0, 0.0, 0.5, 0.5])], 0, complete=True)
    labels.set_boxes(pid, ids[1], [box("c002", [0.2, 0.2, 0.5, 0.5])], 0, complete=True)
    summary = labels.summary(pid, annotation_type="detection")
    assert summary.per_class == {"c002": 2, "c003": 1}
    assert summary.boxes_per_class == {"c002": 3, "c003": 1}
    assert labels.summary(pid).boxes_per_class == {"c001": 0}
    total, page = labels.list_images(pid, "all", 0, 10, "c003", annotation_type="detection")
    assert total == 1 and page[0][0].id == ids[0] and page[0][1].boxes == (("c002", 2), ("c003", 1))
    total, _ = labels.list_images(pid, "labeled", 0, 10, annotation_type="detection")
    assert total == 2
    assert labels.count_class(pid, "c002", "detection") == 2
    with pytest.raises(ClassInUse):
        classes.delete(pid, "c003", annotation_type="detection")
    assert labels.support(pid, annotation_type="detection") == {}  # boxes never enter the class support


def test_the_object_support_counts_the_complete_images_and_their_objects_from_the_index(
    labels, boxes_project, monkeypatch
):
    pid, ids = boxes_project
    two = [box("c002", [0.1, 0.1, 0.5, 0.5]), box("c002", [0.5, 0.5, 0.4, 0.4])]
    labels.set_boxes(pid, ids[0], [*two, box("c003", [0.0, 0.0, 0.5, 0.5])], 0, complete=True)
    labels.set_boxes(pid, ids[1], [box("c002", [0.2, 0.2, 0.5, 0.5])], 0, complete=True)
    labels.set_boxes(pid, ids[2], [box("c003", [0.2, 0.2, 0.5, 0.5])], 0, complete=False)  # in progress
    monkeypatch.setattr(Labels, "_read_path", staticmethod(lambda *args: pytest.fail("a file was read")))
    assert labels.object_support(pid, "detection") == (2, {"c002": 3, "c003": 1})
    with pytest.raises(TypeNotFound):
        labels.object_support(pid, "segmentation")
    with pytest.raises(ProjectNotFound):
        labels.object_support("p9999", "detection")


def test_the_set_support_gives_every_class_of_each_image_that_teaches(labels, several):
    first, second, third = (image_id(number) for number in (1, 2, 3))
    labels.set_classes(several, first, ["c001", "c002"], 0)
    labels.set_classes(several, second, [], 0)  # "none of these" teaches as the set of no class
    assert labels.support_sets(several) == {first: ("c001", "c002"), second: ()}
    assert third not in labels.support_sets(several)  # not labelled: no example
    with pytest.raises(TypeNotFound):
        labels.support_sets(several, annotation_type="detection")


def test_a_released_workspace_takes_boxes_and_keeps_its_class_labels(released_workspace):
    folder = released_workspace / "projects" / "p0001"
    path = folder / "labels" / f"{image_id(2)}.json"
    before = json.loads(path.read_text(encoding="utf-8"))
    with Workspace.open(released_workspace) as opened:
        projects = Projects(opened)
        labels = Labels(projects, Images(projects))
        projects.add_type("p0001", "detection")
        scratch = Classes(projects, labels.count_class).add("p0001", "Scratch", annotation_type="detection")
        labels.set_boxes("p0001", image_id(2), [box(scratch.id, [0.0, 0.0, 0.5, 0.5])], 0)
        assert labels.summary("p0001").per_class == {"c001": 1, "c002": 2}
        assert labels.summary("p0001", annotation_type="detection").boxes_per_class == {scratch.id: 1}
    after = json.loads(path.read_text(encoding="utf-8"))
    assert after["format_version"] == 2
    kept = [key for key in RELEASED_KEYS if key != "format_version"]
    assert {key: after[key] for key in kept} == {key: before[key] for key in kept}


LIKELY_BOX = {"class": "c002", "bbox": [0.1, 0.1, 0.5, 0.5], "score": 0.9, "level": "likely"}

UNSURE_BOX = {"class": "c003", "bbox": [0.5, 0.5, 0.4, 0.4], "score": 0.4, "level": "uncertain"}


def test_a_box_drawn_beside_a_pending_suggestion_never_makes_the_image_labeled(labels, boxes_project):
    """A box drawn on an image in review made it labeled while its suggestion waited."""
    pid, ids = boxes_project
    labels.suggest_boxes_many(pid, [(ids[0], box_answer(LIKELY_BOX, UNSURE_BOX))])
    labels.set_boxes(pid, ids[0], [box("c002", [0.5, 0.0, 0.5, 0.5])], 0, complete=True)
    summary = labels.summary(pid, annotation_type="detection")
    assert (summary.labeled, summary.unlabeled) == (0, summary.total_images)
    assert summary.per_class["c002"] == 1  # the drawn box still counts for its class
    accepted = labels.review(pid, ids[0], 1, [ReviewOp("s2", "accept")], annotation_type="detection")
    assert labels.summary(pid, annotation_type="detection").labeled == 0  # one suggestion still waits
    labels.review(pid, ids[0], accepted.rev, [ReviewOp("s1", "reject")], annotation_type="detection")
    assert labels.summary(pid, annotation_type="detection").labeled == 1  # every suggestion answered


def test_several_classes_are_a_union_and_an_unknown_one_matches_nothing(labels, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0)
    labels.set_class(pid, ids[2], "c002", 0)
    labels.set_class(pid, ids[3], "c001", 0)
    total, page = labels.list_images(pid, "all", 0, 10, ["c001", "c002"])
    assert total == 3 and [item.id for item, _ in page] == [ids[0], ids[2], ids[3]]
    assert labels.list_images(pid, "all", 0, 10, ["c002", "c099"])[0] == 1
    assert labels.list_images(pid, "all", 0, 10, ["c099"]) == (0, [])
    assert labels.list_images(pid, "all", 0, 10, ["c001", "c001"])[0] == 2  # a repeated id counts once
    assert labels.list_images(pid, "all", 0, 10, [])[0] == 6  # no id is no filter


def test_the_class_filter_composes_with_suggested_level_and_scope(labels, pid, ids):
    levels = [("c001", "likely"), ("c002", "uncertain"), ("c001", "uncertain"), ("c002", "likely")]
    labels.suggest_many(pid, [(ids[i], guess(class_id, level)) for i, (class_id, level) in enumerate(levels)])
    total, page = labels.list_images(pid, "all", 0, 10, "c001", suggested=True)
    assert total == 2 and [item.id for item, _ in page] == [ids[0], ids[2]]
    total, page = labels.list_images(pid, "all", 0, 10, "c001", level="uncertain")
    assert total == 1 and page[0][0].id == ids[2]
    total, page = labels.list_images(pid, "all", 0, 10, ["c001", "c002"], suggested=True, review_order=True)
    assert [item.id for item, _ in page] == [ids[1], ids[2], ids[0], ids[3]]
    assert labels.list_images(pid, "all", 0, 10, "c001", suggested=True, only=[ids[1], ids[2]])[0] == 1
    labels.set_class(pid, ids[0], "c002", 0)  # labelled: it leaves the review and is of the class it got
    assert labels.list_images(pid, "all", 0, 10, "c001", suggested=True)[0] == 1
    assert labels.list_images(pid, "labeled", 0, 10, "c002")[0] == 1
    assert labels.list_images(pid, "labeled", 0, 10, "c001")[0] == 0
    assert (
        labels.list_images(pid, "all", 0, 10, "c001", suggested=False)[0] == 0
    )  # nothing to label has a class


def test_more_than_fifty_class_ids_are_refused(labels, pid, ids):
    many = [f"c{number:03d}" for number in range(51)]
    with pytest.raises(InvalidRequest):
        labels.list_images(pid, "all", 0, 10, many)
    with pytest.raises(InvalidRequest):
        labels.review_summary(pid, class_id=many)
    assert labels.list_images(pid, "all", 0, 10, many[:50]) == (0, [])


def test_the_most_useful_order_sorts_both_lists_and_keeps_the_held_images_last(labels, pid, ids):
    labels.import_references(pid, [ClassImport(ids[0], "c001")], "measure_some")
    levels = ["likely", "uncertain", "dont_know", "likely", "uncertain"]
    labels.suggest_many(pid, [(ids[i], guess("c001", level)) for i, level in enumerate(levels)])
    order = [ids[0], ids[3], ids[1], ids[4]]  # the held image is first in the file: it still goes last
    total, page = labels.list_images(
        pid, "all", 0, 10, suggested=True, include_reference=True, useful_order=order
    )
    assert total == 5 and [item.id for item, _ in page] == [ids[3], ids[1], ids[4], ids[2], ids[0]]
    first = labels.list_images(pid, "all", 0, 2, suggested=True, useful_order=order)[1]
    second = labels.list_images(pid, "all", 2, 2, suggested=True, useful_order=order)[1]
    assert [item.id for item, _ in first + second] == [ids[3], ids[1], ids[4], ids[2]]
    to_label = labels.list_images(pid, "all", 0, 50, suggested=False, useful_order=[ids[-1], ids[0]])[1]
    assert [item.id for item, _ in to_label] == [ids[5]]  # the held image is not work to do
    assert labels.list_images(pid, "all", 0, 3, useful_order=[ids[2]])[1][0][0].id == ids[0]  # no suggested


def test_the_origins_of_a_type_that_labels_boxes_are_not_available(labels, boxes_project):
    bpid, _ = boxes_project
    with pytest.raises(TypeNotAvailable):
        labels.reviewed_origins(bpid, "detection")


def test_recent_label_times_give_only_what_a_person_labeled_recently(labels, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0)
    labels.set_class(pid, ids[2], "c002", 0, "accepted_batch")
    assert len(labels.recent_label_times(pid, 0)) == 2
    assert labels.recent_label_times(pid, time.time_ns() + 10**12) == []  # no file changed after that moment
    with pytest.raises(TypeNotFound):
        labels.recent_label_times(pid, 0, annotation_type="detection")


def test_recent_label_times_read_a_label_file_once_per_change(labels, pid, ids, monkeypatch):
    for image in ids[:3]:
        labels.set_class(pid, image, "c001", 0)
    read = []
    real = store_module.read_json
    monkeypatch.setattr(
        store_module, "read_json", lambda path, *args, **kw: read.append(path) or real(path, *args, **kw)
    )
    assert len(labels.recent_label_times(pid, 0)) == 3
    assert read == []  # the labels written are kept with the stamp of their file
    restarted = Labels(labels.projects, labels.images)
    restarted.summary(pid)  # builds the index (it reads the files whose index was not saved)
    read.clear()
    assert len(restarted.recent_label_times(pid, 0)) == 3
    assert read == []  # a new store finds the times saved with the stamps of the files
    (labels.projects.path_of(pid) / "labels.classification.pace.index.json").unlink()
    again = Labels(labels.projects, labels.images)
    again.summary(pid)
    read.clear()
    assert len(again.recent_label_times(pid, 0)) == 3  # without them it reads each file once
    assert len(read) == 3
    read.clear()
    assert len(again.recent_label_times(pid, 0)) == 3
    assert read == []


def test_evaluation_stamps_refuse_a_type_the_project_does_not_have(labels, pid, ids):
    with pytest.raises(TypeNotFound):
        labels.evaluation_stamps(pid, "detection")
    assert not (labels.projects.path_of(pid) / "labels.detection.index.json").exists()


def test_the_listing_reads_the_index_under_the_lock_and_file_reads_go_outside(labels, pid, ids, lock_probe):
    labels.suggest_many(pid, [(ids[0], guess("c001"))])
    labels.review(pid, ids[0], 0, [ReviewOp("s1", "accept")])
    lock_probe.watch(labels, "_index")
    lock_probe.watch(labels, "_peek")
    lock_probe.watch(labels, "_read")
    lock_probe.watch(labels, "_read_path")
    labels.list_images(pid, "all", 0, 10)
    assert lock_probe.depths("_index") == {True}
    lock_probe.calls.clear()
    assert len(labels.recent_label_times(pid, 0)) == 1
    assert len(labels.reviewed_origins(pid, "classification")) == 1
    assert lock_probe.depths("_peek") == {False}
    assert not lock_probe.depths("_read") | lock_probe.depths("_read_path")
