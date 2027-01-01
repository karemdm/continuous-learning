"""Tests of labeling.classes.edits."""

import json
from pathlib import Path

import pytest
from tests.continuous_learning.labeling.conftest import (
    block_mask,
    box,
    fake_images,
    image_id,
    reference_file,
)

from continuous_learning.core.errors_labels import LabelConflict, LabelProtected, NotMultiLabel, NotReservable
from continuous_learning.core.errors_projects import (
    ClassInUse,
    ClassNotFound,
    ProjectNotFound,
    TypeNotAvailable,
    TypeNotFound,
    WriteFailed,
)
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.constants import (
    ACCEPTED_BATCH,
    CONFIRMED,
    CORRECTED,
    HISTORY_MAX,
    HUMAN,
)
from continuous_learning.labeling.classes.edits import ClassEdits, with_class
from continuous_learning.labeling.classes.filters import ensure_image_class_type
from continuous_learning.labeling.classes.records import ClassLabel, LabelRecord
from continuous_learning.labeling.classes.summaries import ClassImport
from continuous_learning.labeling.labels import Labels
from continuous_learning.labeling.shapes.shapes import ShapeInput
from continuous_learning.projects.projects import Projects


def test_several_classes_are_set_as_a_set_and_none_of_them_is_a_label(labels, several):
    first = image_id(1)
    record = labels.set_classes(several, first, ["c001", "c002", "c001"], 0, how="key")
    assert [item.class_id for item in record.image_classes] == ["c001", "c002"]
    assert (record.rev, record.state, record.complete, record.updated["via"]) == (1, "labeled", False, "key")
    assert labels.set_classes(several, first, ["c001", "c002"], 1).rev == 1  # the same set writes nothing
    kept = labels.set_classes(several, first, ["c002"], 1)
    assert [item.class_id for item in kept.image_classes] == ["c002"]
    assert kept.image_classes[0] == record.image_classes[1]  # a class it keeps keeps its provenance
    assert [item["class"] for item in kept.history] == ["c001"]
    none = labels.set_classes(several, first, [], 2)
    assert (none.image_classes, none.complete, none.state, none.none_answer) == ((), True, "labeled", None)
    assert labels.summary(several).labeled == 1
    cleared = labels.clear(several, first, 3)
    assert (cleared.complete, cleared.state) == (False, "unlabeled")


def test_a_set_chosen_over_a_suggestion_answers_it_and_is_counted_in_the_review(labels, several):
    first, second, third = image_id(1), image_id(2), image_id(3)
    offered = [{"class": "c001", "score": 0.9}, {"class": "c002", "score": 0.8}]
    guess = {"class": "c001", "score": 0.9, "level": "likely", "model": 2, "run": "j1", "classes": offered}
    labels.suggest_many(several, [(image, guess) for image in (first, second)])
    labels.suggest_many(several, [(third, {**guess, "classes": []})])  # it suggests "none of these"
    edited = labels.set_classes(several, first, ["c001", "c002", "c003"], 0, how="key")
    assert {item.source for item in edited.image_classes} == {CORRECTED}
    assert edited.image_classes[0].origin == {"model": 2, "run": "j1", "level": "likely", "class": "c001"}
    same = labels.set_classes(several, second, ["c002", "c001"], 0)
    assert {item.source for item in same.image_classes} == {CONFIRMED}
    top = labels.set_classes(several, third, ["c001"], 0)  # its best class is not what it suggested
    assert top.image_classes[0].source == CORRECTED
    later = labels.set_classes(several, first, ["c001", "c002"], 1)  # an edit of a label answers nothing new
    assert [item.source for item in later.image_classes] == [CORRECTED, CORRECTED]
    found = labels.reviewed_origins(several, "classification")
    assert sorted(source for source, _ in found) == [CONFIRMED, CORRECTED, CORRECTED]


def test_none_of_these_chosen_over_a_suggestion_answers_it_and_is_counted_in_the_review(labels, several):
    first, second = image_id(1), image_id(2)
    offered = [{"class": "c001", "score": 0.9}]
    guess = {"class": "c001", "score": 0.9, "level": "likely", "model": 2, "run": "j1", "classes": offered}
    labels.suggest_many(several, [(first, guess), (second, {**guess, "classes": []})])
    over_a_set = labels.set_classes(several, first, [], 0)
    origin = {"model": 2, "run": "j1", "level": "likely", "class": "c001"}
    assert over_a_set.none_answer == {"source": CORRECTED, "from": origin}
    over_none = labels.set_classes(several, second, [], 0)
    assert over_none.none_answer == {"source": CONFIRMED, "from": origin}
    found = labels.reviewed_origins(several, "classification")
    assert sorted(found, key=lambda item: item[0]) == [(CONFIRMED, origin), (CORRECTED, origin)]
    counts = labels.review_summary(several)  # answered: both leave the review for the labeled images
    assert (counts.to_review, counts.labeled, counts.check) == (0, 2, 0)
    assert labels.summary(several).labeled == 2
    labels.set_classes(several, first, ["c002"], over_a_set.rev)  # a class later: the answer goes
    assert "none_answer" not in json.loads(labels.path_of(several, first).read_text(encoding="utf-8"))
    assert labels.reviewed_origins(several, "classification") == [(CONFIRMED, origin)]


def test_a_set_chosen_while_the_suggestion_is_hidden_for_the_measure_is_a_persons(labels, several):
    first = image_id(1)
    labels.set_classes(several, first, ["c001"], 0)
    labels.set_classes(several, image_id(2), ["c001"], 0)  # an example of the class stays
    labels.reserve(several, [first])  # kept to measure: the suggestion stays hidden
    guess = {"class": "c001", "score": 0.9, "level": "likely", "model": 2, "run": "j1"}
    labels.suggest_many(several, [(first, guess)])
    blind = labels.get(several, first)
    assert blind.reference_hidden()
    record = labels.set_classes(several, first, ["c001", "c002"], blind.rev)
    assert [(item.source, item.origin) for item in record.image_classes] == [(HUMAN, None), (HUMAN, None)]


def test_one_class_is_added_to_the_others_of_an_image_with_several(labels, several):
    first = image_id(1)
    labels.set_classes(several, first, [], 0)
    added = labels.set_class(several, first, "c003", 1)
    assert ([item.class_id for item in added.image_classes], added.complete) == (["c003"], False)
    labels.bulk_set(several, [first, image_id(2)], "c001")
    entry = labels.get(several, first).entry()
    assert entry.class_ids == ("c003", "c001")
    assert labels.ids_of_classes(several, "classification", ["c001"]) == {first, image_id(2)}
    total, page = labels.list_images(several, "labeled", 0, 10, "c003")
    assert total == 1 and page[0][1].class_ids == ("c003", "c001")
    assert labels.summary(several).per_class == {"c001": 2, "c002": 0, "c003": 1}


def test_several_classes_are_refused_with_one_class_per_image_or_an_unknown_class(labels, pid, ids, several):
    with pytest.raises(NotMultiLabel):
        labels.set_classes(pid, ids[0], ["c001"], 0)
    with pytest.raises(ClassNotFound):
        labels.set_classes(several, image_id(1), ["c001", "c999"], 0)
    assert labels.get(several, image_id(1)).rev == 0


def test_several_classes_move_into_the_reference_and_back(labels, several):
    first, second = image_id(1), image_id(2)
    labels.set_classes(several, first, ["c001", "c003"], 0)
    labels.set_classes(several, second, [], 0)
    labels.set_classes(several, image_id(3), ["c001", "c003"], 0)  # an example of each class stays
    assert labels.reserve(several, [first, second]).updated == (first, second)
    kept = labels.get(several, first)
    assert (kept.image_classes, kept.complete, kept.reference.image_classes) == ((), False, ("c001", "c003"))
    assert kept.reference.to_json()["classes"] == ["c001", "c003"]
    entry = kept.entry()
    assert (entry.reference, entry.reference_classes, entry.labeled) == ("boxes", ("c001", "c003"), False)
    assert labels.summary(several).reference.per_class == {"c001": 1, "c002": 0, "c003": 1}
    assert labels.promote_reference(several, [first, second]).updated == (first, second)
    back = labels.get(several, first)
    assert ([item.class_id for item in back.image_classes], back.complete, back.reference) == (
        ["c001", "c003"],
        False,
        None,
    )
    assert (labels.get(several, second).complete, labels.get(several, second).state) == (True, "labeled")


def test_the_share_of_several_classes_is_drawn_for_the_rarest_class_of_each_image(labels, projects, several):
    fake_images(projects, several, 8)
    for number in range(1, 9):
        labels.set_classes(several, image_id(number), ["c001", "c002"] if number < 3 else ["c001"], 0)
    assert labels.reserve_share_preview(several, 50) == {"c002": 1, "c001": 3}


def test_set_get_and_clear_with_revisions_and_history(labels, pid, ids):
    first = labels.set_class(pid, ids[0], "c001", 0)
    assert (first.rev, first.state) == (1, "labeled")
    assert first.class_label.class_id == "c001" and first.class_label.source == "human"
    assert first.updated["by"] == "human" and first.updated["at"] == first.class_label.at
    second = labels.set_class(pid, ids[0], "c002", 1)
    assert second.rev == 2 and labels.get(pid, ids[0]) == second
    cleared = labels.clear(pid, ids[0], 2)
    assert (cleared.rev, cleared.state, cleared.image_classes) == (3, "unlabeled", ())
    assert labels.path_of(pid, ids[0]).is_file()  # the file stays, so a rev is never reused
    assert labels.set_class(pid, ids[0], "c001", 3).rev == 4


def test_file_has_the_documented_shape(labels, pid, ids):
    labels.set_class(pid, ids[0], "c002", 0)
    data = json.loads(labels.path_of(pid, ids[0]).read_text(encoding="utf-8"))
    assert data["format_version"] == 1 and data["image_id"] == ids[0] and data["rev"] == 1
    assert data["state"] == "labeled" and data["objects"] == [] and data["suggestions"] == []
    assert data["rejected_suggestions"] == []
    assert data["image_classes"][0].keys() == {"class", "source", "at"}
    assert data["image_classes"][0]["class"] == "c002"


def test_clearing_an_image_without_a_file_writes_nothing(labels, pid, ids):
    record = labels.clear(pid, ids[0], 0)
    assert record.rev == 0 and not labels.path_of(pid, ids[0]).exists()
    with pytest.raises(LabelConflict):
        labels.clear(pid, ids[0], 1)


def test_clearing_a_label_already_cleared_keeps_its_revision(labels, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0)
    labels.clear(pid, ids[0], 1)
    before = labels.path_of(pid, ids[0]).read_bytes()
    again = labels.clear(pid, ids[0], 2)
    assert again.rev == 2 and labels.get(pid, ids[0]).rev == 2  # nothing to remove: no new revision
    assert labels.path_of(pid, ids[0]).read_bytes() == before
    assert labels.set_class(pid, ids[0], "c002", 2).rev == 3  # a tab that saw revision 2 is still current


def test_two_writers_the_second_gets_a_conflict_with_the_current_label(labels, pid, ids):
    seen_by_a = seen_by_b = labels.get(pid, ids[0]).rev
    labels.set_class(pid, ids[0], "c001", seen_by_a)
    with pytest.raises(LabelConflict) as caught:
        labels.set_class(pid, ids[0], "c002", seen_by_b)
    error = caught.value
    assert error.code == "label_conflict"
    assert (error.params["rev"], error.params["current_rev"]) == (0, 1)
    assert error.params["current"]["image_classes"][0]["class"] == "c001"
    assert labels.get(pid, ids[0]).class_label.class_id == "c001"  # the loser changed nothing
    with pytest.raises(LabelConflict):
        labels.clear(pid, ids[0], seen_by_b)
    assert labels.set_class(pid, ids[0], "c002", error.params["current_rev"]).rev == 2


@pytest.mark.parametrize("source", ["human", "corrected", "confirmed", "accepted_batch"])
def test_every_label_provenance_can_be_stored_and_read_back(labels, pid, ids, source):
    labels.set_class(pid, ids[0], "c001", 0, source)
    assert labels.get(pid, ids[0]).class_label.source == source
    assert labels.summary(pid).labeled == 1


def test_a_batch_that_replaces_a_persons_class_keeps_the_class_it_replaced(labels, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0)
    labels.bulk_set(pid, [ids[0]], "c002")
    after = labels.get(pid, ids[0])
    assert after.class_label.class_id == "c002" and after.rev == 2
    (item,) = after.history
    assert (item["class"], item["source"], item["replaced_by"], item["replaced_via"]) == (
        "c001",
        "human",
        "human",
        "batch",
    )
    assert item["replaced_at"] == after.class_label.at and "via" not in item
    stored = json.loads(labels.path_of(pid, ids[0]).read_text(encoding="utf-8"))
    assert stored["history"] == [item]


def test_the_history_follows_every_replace_and_clear_and_nothing_else(labels, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0)
    assert labels.get(pid, ids[0]).history == ()  # a first label replaces nothing
    labels.set_class(pid, ids[0], "c002", 1, CORRECTED)
    labels.suggest(pid, ids[0], "c001", 0.9, 1, "r1")
    labels.set_class(pid, ids[0], "c002", 2, CORRECTED)  # the same class and source: no write, no history
    cleared = labels.clear(pid, ids[0], 2)
    assert [(item["class"], item["source"], item["replaced_by"]) for item in cleared.history] == [
        ("c001", "human", "corrected"),
        ("c002", "corrected", "human"),
    ]
    assert "replaced_via" not in cleared.history[0]
    assert labels.get(pid, ids[0]).history == cleared.history


def test_the_history_keeps_the_last_items_only(labels, pid, ids):
    rev = 0
    for turn in range(HISTORY_MAX + 3):
        rev = labels.set_class(pid, ids[0], "c001" if turn % 2 == 0 else "c002", rev).rev
    history = labels.get(pid, ids[0]).history
    assert len(history) == HISTORY_MAX
    assert history[-1]["class"] == "c002"  # the class the last write replaced


def test_a_label_without_history_keeps_the_shape_of_the_released_files(labels, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0)
    data = json.loads(labels.path_of(pid, ids[0]).read_text(encoding="utf-8"))
    assert "history" not in data and data["format_version"] == 1


def test_bulk_needs_a_known_project_and_class(labels, pid, ids):
    with pytest.raises(ClassNotFound):
        labels.bulk_set(pid, ids, "c099")
    with pytest.raises(ProjectNotFound):
        labels.bulk_set("p9999", ids, "c001")
    assert labels.summary(pid).labeled == 0


def test_class_with_labels_cannot_be_deleted_until_they_are_gone(labels, classes, projects, pid, ids):
    labels.bulk_set(pid, ids[:3], "c001")
    with pytest.raises(ClassInUse) as caught:
        classes.delete(pid, "c001")
    assert caught.value.params == {"name": "Rose", "count": 3}
    classes.delete(pid, "c002")  # no labels: free to go
    for image in ids[:3]:
        labels.clear(pid, image, 1)
    classes.delete(pid, "c001")
    assert projects.get(pid).classes == ()


def test_renaming_and_recolouring_a_class_does_not_touch_the_labels(labels, classes, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0)
    path = labels.path_of(pid, ids[0])
    before = path.read_bytes()
    classes.edit(pid, "c001", "Red rose")
    classes.edit(pid, "c001", color="#112233")
    assert path.read_bytes() == before
    assert labels.summary(pid).per_class["c001"] == 1


def test_summary_and_filters_give_golden_numbers(labels, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0)
    labels.set_class(pid, ids[1], "c001", 0)
    labels.set_class(pid, ids[2], "c002", 0)
    labels.set_class(pid, ids[3], "c002", 0)
    labels.clear(pid, ids[3], 1)  # cleared: back to unlabeled
    summary = labels.summary(pid)
    assert (summary.total_images, summary.labeled, summary.unlabeled) == (6, 3, 3)
    assert summary.per_class == {"c001": 2, "c002": 1} and summary.damaged == ()
    total, page = labels.list_images(pid, "labeled", 0, 10)
    assert total == 3 and [item.id for item, _ in page] == ids[:3]
    assert [entry.class_id for _, entry in page] == ["c001", "c001", "c002"]
    total, page = labels.list_images(pid, "unlabeled", 0, 10)
    assert total == 3 and [item.id for item, _ in page] == ids[3:]
    assert page[0][1].class_id is None  # the cleared image keeps an entry without class
    assert page[1][1] is None  # never labelled: no entry
    total, page = labels.list_images(pid, "all", 4, 10)
    assert total == 6 and [item.id for item, _ in page] == ids[4:]
    total, page = labels.list_images(pid, "unlabeled", 1, 1)
    assert total == 3 and [item.id for item, _ in page] == [ids[4]]


def test_labeled_ids_come_from_the_index_and_only_images_of_the_project(labels, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0)
    labels.set_class(pid, ids[2], "c002", 0)
    labels.set_class(pid, ids[3], "c002", 0)
    labels.clear(pid, ids[3], 1)
    assert labels.labeled_ids(pid, "classification") == {ids[0], ids[2]}
    labels.discard(pid, [ids[2]])
    assert labels.labeled_ids(pid, "classification") == {ids[0]}
    with pytest.raises(TypeNotFound):
        labels.labeled_ids(pid, "detection")
    with pytest.raises(ProjectNotFound):
        labels.labeled_ids("p9999", "classification")


def test_support_follows_the_provenance(labels, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0, HUMAN)
    labels.set_class(pid, ids[1], "c002", 0, CORRECTED)
    labels.set_class(pid, ids[2], "c001", 0, CONFIRMED)
    labels.set_class(pid, ids[3], "c002", 0, ACCEPTED_BATCH)
    labels.suggest(pid, ids[4], "c001", 0.9, 1, "r1")
    assert labels.support(pid) == {ids[0]: "c001", ids[1]: "c002", ids[2]: "c001"}


def test_only_a_class_a_person_gave_or_reviewed_is_kept_to_measure(labels, pid, ids):
    for number, iid in enumerate(ids):
        source = ACCEPTED_BATCH if number % 2 else HUMAN
        labels.set_class(pid, iid, "c001" if number < 4 else "c002", 0, source)
    guessed = ids[1::2]
    assert labels.reserve_share_preview(pid, 50) == {"c001": 1}  # c002 has a single image a person gave
    assert not set(labels.reserve_share(pid, 90).updated) & set(guessed)
    report = labels.reserve(pid, [ids[1]])
    assert (report.updated, [item.code for item in report.failed]) == ((), ["not_reservable"])


def test_accepting_in_bulk_never_replaces_what_a_person_decided(labels, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0, HUMAN)
    with pytest.raises(LabelProtected) as caught:
        labels.set_class(pid, ids[0], "c002", 1, ACCEPTED_BATCH)
    assert caught.value.params == {"image": ids[0], "source": "human"}
    assert labels.get(pid, ids[0]).class_label.class_id == "c001"
    labels.set_class(pid, ids[1], "c001", 0, ACCEPTED_BATCH)
    assert labels.set_class(pid, ids[1], "c002", 1, ACCEPTED_BATCH).rev == 2
    assert labels.set_class(pid, ids[1], "c001", 2, CORRECTED).class_label.source == "corrected"


def test_labels_can_be_edited_while_a_job_uses_the_project(labels, projects, pid, ids):
    projects.mark_busy(pid, "import")
    assert labels.set_class(pid, ids[0], "c001", 0).rev == 1
    assert labels.bulk_set(pid, ids[1:3], "c002").updated == tuple(ids[1:3])
    assert labels.clear(pid, ids[0], 1).rev == 2


def test_deleting_a_project_moves_its_labels_to_the_trash_and_refuses_new_ones(labels, projects, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0)
    trashed = projects.delete(pid)
    assert (trashed / "labels" / f"{ids[0]}.json").is_file()
    with pytest.raises(ProjectNotFound):
        labels.set_class(pid, ids[0], "c001", 1)
    labels.flush()  # a project that is gone has nothing to save
    assert not projects.path_of(pid).exists()


def test_discard_reports_a_label_file_that_another_program_keeps_open(labels, pid, ids, monkeypatch):
    labels.set_class(pid, ids[0], "c001", 0)

    def locked(self, missing_ok=False):
        raise PermissionError("in use")

    monkeypatch.setattr(Path, "unlink", locked)
    with pytest.raises(WriteFailed):
        labels.discard(pid, [ids[0]])


def test_setting_the_same_class_again_neither_writes_nor_bumps_the_revision(labels, pid, ids):
    first = labels.set_class(pid, ids[0], "c001", 0)
    path = labels.path_of(pid, ids[0])
    before = path.stat().st_mtime_ns, path.read_bytes()
    again = labels.set_class(pid, ids[0], "c001", 1)
    assert again == first and again.rev == 1
    assert (path.stat().st_mtime_ns, path.read_bytes()) == before
    # a second tab that still has rev 1 can go on without a false conflict
    assert labels.set_class(pid, ids[0], "c001", 1).rev == 1
    assert labels.set_class(pid, ids[0], "c002", 1).rev == 2


def test_the_same_class_from_another_source_is_still_a_change(labels, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0, ACCEPTED_BATCH)
    assert labels.set_class(pid, ids[0], "c001", 1, HUMAN).rev == 2


def test_a_stale_revision_still_conflicts_even_with_the_same_class(labels, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0)
    labels.set_class(pid, ids[0], "c002", 1)
    with pytest.raises(LabelConflict):
        labels.set_class(pid, ids[0], "c002", 1)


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


def test_a_write_keeps_the_released_shape_of_the_file(released_workspace):
    path = released_workspace / "projects" / "p0001" / "labels" / f"{image_id(2)}.json"
    with Workspace.open(released_workspace) as opened:
        projects = Projects(opened)
        Labels(projects, Images(projects)).set_class("p0001", image_id(2), "c001", 1)
    data = json.loads(path.read_text(encoding="utf-8"))
    # the class it replaced goes to an added key: the released versions read only the keys they know
    assert list(data) == [*RELEASED_KEYS, "history"] and data["format_version"] == 1 and data["rev"] == 2
    assert [item["class"] for item in data["history"]] == ["c002"]
    assert data["suggestions"][0]["class"] == "c001"  # kept


def test_each_type_has_its_own_block_and_revision(labels, projects, two_types):
    pid, ids = two_types
    labels.set_class(pid, ids[0], "c001", 0)
    box = labels.set_class(pid, ids[0], "c002", 0, annotation_type="detection")
    assert (box.rev, box.annotation_type, box.class_label.class_id) == (1, "detection", "c002")
    assert labels.set_class(pid, ids[0], "c003", 1).rev == 2  # no conflict with the detection write
    data = json.loads(labels.path_of(pid, ids[0]).read_text(encoding="utf-8"))
    assert data["format_version"] == 2 and data["rev"] == 2 and data["image_classes"][0]["class"] == "c003"
    assert data["types"]["detection"]["rev"] == 1
    assert data["types"]["detection"]["image_classes"][0]["class"] == "c002"
    assert labels.get(pid, ids[0], annotation_type="detection").rev == 1
    with pytest.raises(LabelConflict) as caught:
        labels.set_class(pid, ids[0], "c004", 0, annotation_type="detection")
    assert caught.value.params["current"]["type"] == "detection"


def test_a_class_of_another_type_is_refused(labels, two_types):
    pid, ids = two_types
    with pytest.raises(ClassNotFound):
        labels.set_class(pid, ids[0], "c002", 0)  # c002 is a detection class
    with pytest.raises(ClassNotFound):
        labels.bulk_set(pid, ids[:2], "c001", annotation_type="detection")


def test_a_type_without_image_classes_takes_no_class(labels, projects, classes, monkeypatch):
    pid = projects.create("Boxes", types=["detection"]).id
    box = classes.add(pid, "Box", annotation_type="detection")
    ids = fake_images(projects, pid, 2)
    with pytest.raises(TypeNotAvailable):
        labels.set_class(pid, ids[0], box.id, 0, annotation_type="detection")
    with pytest.raises(TypeNotAvailable):
        labels.bulk_set(pid, ids, box.id, annotation_type="detection")
    with pytest.raises(TypeNotFound):
        labels.get(pid, ids[0])  # this project has no classification type
    with pytest.raises(TypeNotAvailable):
        ensure_image_class_type("segmentation")


def test_clearing_a_type_with_no_block_writes_nothing(labels, two_types):
    pid, ids = two_types
    labels.set_class(pid, ids[0], "c001", 0)
    before = labels.path_of(pid, ids[0]).read_text(encoding="utf-8")
    assert labels.clear(pid, ids[0], 0, annotation_type="detection").rev == 0
    assert labels.path_of(pid, ids[0]).read_text(encoding="utf-8") == before


def test_a_file_without_a_reference_keeps_the_bytes_of_the_released_versions(labels, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0)
    data = reference_file(labels, pid, ids[0])
    assert data["format_version"] == 1 and "reference" not in data


def test_a_reference_of_an_image_a_person_already_labelled_counts_as_seen(labels, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0)
    labels.import_references(pid, [ClassImport(ids[0], "c002")], "measure_all")
    summary = labels.summary(pid).reference
    assert (summary.total, summary.seen, summary.paired, summary.agree) == (0, 1, 1, 0)


def test_boxes_have_their_own_revision_and_never_touch_the_class(labels, boxes_project):
    pid, ids = boxes_project
    labels.set_class(pid, ids[0], "c001", 0)
    saved = labels.set_boxes(pid, ids[0], [box("c002", [0.1, 0.1, 0.5, 0.5])], 0)
    assert (saved.rev, saved.state, saved.annotation_type) == (1, "labeled", "detection")
    assert saved.objects[0]["id"] == "o1" and saved.objects[0]["source"] == "human"
    assert labels.set_class(pid, ids[0], "c001", 1).rev == 1  # same class: no write, no conflict
    with pytest.raises(LabelConflict) as caught:
        labels.set_boxes(pid, ids[0], [], 0)
    assert caught.value.params["current"]["type"] == "detection"
    assert caught.value.params["current"]["objects"][0]["class"] == "c002"
    data = json.loads(labels.path_of(pid, ids[0]).read_text(encoding="utf-8"))
    assert data["format_version"] == 2 and data["image_classes"][0]["class"] == "c001"
    block = data["types"]["detection"]
    assert block["rev"] == 1 and block["objects"][0]["bbox"] == [0.1, 0.1, 0.5, 0.5]
    assert "complete" not in block and "absent" not in block
    assert labels.get(pid, ids[0]).rev == 1  # the class keeps its revision


def test_every_write_says_how_it_was_made(labels, pid, ids):
    assert labels.set_class(pid, ids[0], "c001", 0, how="key").updated["via"] == "key"
    assert labels.set_class(pid, ids[0], "c002", 1, how="click").updated["via"] == "click"
    assert labels.clear(pid, ids[0], 2, how="key").updated["via"] == "key"
    labels.bulk_set(pid, [ids[1]], "c001")
    assert labels.get(pid, ids[1]).updated["via"] == "batch"
    labels.import_classes(pid, [ClassImport(ids[2], "c002")], False)
    assert labels.get(pid, ids[2]).updated["via"] == "import"
    labels.import_references(pid, [ClassImport(ids[3], "c001")], "measure_some")
    labels.promote_reference(pid, [ids[3]])
    assert labels.get(pid, ids[3]).updated["via"] == "import"
    history = labels.get(pid, ids[0]).history
    assert [item["replaced_via"] for item in history] == ["click", "key"]
    assert "via" not in labels.set_class(pid, ids[4], "c001", 0).updated  # not known: not invented


def test_reserving_moves_the_class_into_the_reference_and_promoting_gives_it_back(labels, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0)
    labels.set_class(pid, ids[1], "c002", 0)
    labels.set_class(pid, ids[3], "c001", 0)  # an example of each class stays
    labels.set_class(pid, ids[4], "c002", 0)
    report = labels.reserve(pid, [ids[0], ids[0], ids[1], ids[2]])
    assert report.updated == (ids[0], ids[1])
    assert [(item.image_id, item.code) for item in report.failed] == [(ids[2], "not_reservable")]
    record = labels.get(pid, ids[0])
    assert record.class_label is None and record.rev == 2
    assert (record.reference.class_id, record.reference.via, record.reference.seen_at) == (
        "c001",
        "measure_hand",
        None,
    )
    summary = labels.summary(pid)
    assert (summary.reference.total, summary.reference.per_class["c001"], summary.labeled) == (2, 1, 2)
    assert labels.reserve(pid, [ids[0]]).failed[0].code == "not_reservable"  # already kept
    assert labels.promote_reference(pid, [ids[0]]).updated == (ids[0],)
    assert labels.get(pid, ids[0]).class_label.class_id == "c001"


def test_reserving_checks_the_type(labels, boxes_project):
    pid, ids = boxes_project
    with pytest.raises(TypeNotFound):
        labels.reserve(pid, ids, annotation_type="anomaly")


def test_reserving_a_share_draws_inside_each_class_and_leaves_examples(labels, pid, ids):
    for position, iid in enumerate(ids):
        labels.set_class(pid, iid, "c001" if position < 4 else "c002", 0)
    report = labels.reserve_share(pid, 50)
    assert len(report.updated) == 3  # 2 of the 4 of c001, 1 of the 2 of c002
    summary = labels.summary(pid)
    assert (summary.reference.per_class["c001"], summary.reference.per_class["c002"]) == (2, 1)
    assert summary.per_class == {"c001": 2, "c002": 1}  # the rest keeps teaching
    assert len(labels.reserve_share(pid, 50).updated) == 1  # only the labelled left are drawn: c001 has two
    assert labels.reserve_share(pid, 50).updated == ()  # one example of each class always stays


def test_the_preview_of_a_share_counts_what_the_share_keeps_and_keeps_nothing(labels, pid, ids):
    # the dialog says how many images each class gives before anything is kept
    for position, iid in enumerate(ids):
        labels.set_class(pid, iid, "c001" if position < 4 else "c002", 0)
    assert labels.reserve_share_preview(pid, 50) == {"c001": 2, "c002": 1}
    assert labels.summary(pid).reference.total == 0  # nothing was kept
    report = labels.reserve_share(pid, 50)
    assert len(report.updated) == 3  # the same draw


def test_a_class_reference_needs_a_class_or_a_none_of_these_answer(projects, several, pid):
    single, multi = projects.get(pid), projects.get(several)
    stamp = "2026-01-01T00:00:00Z"
    marked = LabelRecord(image_id(1), absent=("c001",))  # labelled, yet with no class and not complete
    for project in (single, multi):
        with pytest.raises(NotReservable):
            ClassEdits._class_reference(project, marked, stamp)
    none = ClassEdits._class_reference(multi, LabelRecord(image_id(1), complete=True), stamp)
    assert (none.class_id, none.image_classes) == ("", ())
    both = (ClassLabel("c001", HUMAN, stamp), ClassLabel("c002", HUMAN, stamp))
    chosen = ClassEdits._class_reference(multi, LabelRecord(image_id(1), image_classes=both), stamp)
    assert chosen.image_classes == ("c001", "c002")
    assert (
        ClassEdits._class_reference(single, LabelRecord(image_id(1), image_classes=both[:1]), stamp).class_id
        == "c001"
    )


def test_boxes_are_reserved_only_when_a_person_drew_them_or_marked_the_image_complete(labels, boxes_project):
    pid, ids = boxes_project
    labels.set_boxes(pid, ids[0], [box("c002", [0.1, 0.1, 0.5, 0.5])], 0)
    labels.set_boxes(pid, ids[1], [], 0, absent=["c002"])  # only "not here": nothing to measure on
    guessed = box("c002", [0.1, 0.1, 0.5, 0.5], source=ACCEPTED_BATCH)
    labels.set_boxes(pid, ids[2], [guessed], 0)  # a model's own guess is never graded on
    report = labels.reserve(pid, ids[:3], annotation_type="detection")
    assert (report.updated, report.boxes) == ((ids[0],), 1)
    assert [item.code for item in report.failed] == ["not_reservable"] * 2
    assert labels.get(pid, ids[1], annotation_type="detection").absent == ("c002",)  # left as it was
    assert labels.get(pid, ids[0], annotation_type="detection").reference.objects[0]["class"] == "c002"


def test_shapes_are_reserved_only_when_a_person_drew_them_or_marked_the_image_complete(
    labels, shapes_project
):
    pid, ids = shapes_project
    pixels = block_mask(0, 0, 10, 10)
    labels.set_shapes(
        pid, ids[0], [ShapeInput(None, "c002", "mask", mask=pixels)], 0, annotation_type="segmentation"
    )
    labels.set_shapes(pid, ids[1], [], 0, annotation_type="segmentation", absent=["c002"])
    guessed = ShapeInput(None, "c002", "mask", mask=pixels, source=ACCEPTED_BATCH)
    labels.set_shapes(pid, ids[2], [guessed], 0, annotation_type="segmentation")
    report = labels.reserve(pid, ids[:3], annotation_type="segmentation")
    assert (report.updated, report.boxes) == ((ids[0],), 1)
    assert [item.code for item in report.failed] == ["not_reservable", "not_reservable"]


def test_a_class_added_again_takes_the_place_of_the_one_the_image_has():
    old, other = ClassLabel("c001", ACCEPTED_BATCH, "t1"), ClassLabel("c002", HUMAN, "t1")
    new = ClassLabel("c001", HUMAN, "t2")
    current = LabelRecord(image_id(1), image_classes=(old, other))
    assert with_class(current, new) == (new, other)
    assert with_class(current, ClassLabel("c003", HUMAN, "t2"))[-1].class_id == "c003"


def test_a_set_chosen_over_a_dont_know_suggestion_answers_nothing(labels, several):
    first = image_id(1)
    guess = {"class": "c001", "score": 0.4, "level": "dont_know", "model": 2, "run": "j1"}
    labels.suggest_many(several, [(first, {**guess, "classes": [{"class": "c001", "score": 0.4}]})])
    chosen = labels.set_classes(several, first, ["c001"], 0)
    assert [(item.source, item.origin) for item in chosen.image_classes] == [(HUMAN, None)]


def test_the_preview_of_a_share_of_boxes_counts_the_images_a_person_drew(labels, boxes_project):
    pid, ids = boxes_project
    for iid in ids:
        labels.set_boxes(pid, iid, [box("c002", [0.1, 0.1, 0.5, 0.5])], 0, complete=True)
    assert labels.reserve_share_preview(pid, 50, annotation_type="detection") == {"c002": 2}


def test_keeping_then_using_as_examples_gives_back_what_a_person_gave_with_its_provenance(
    labels, pid, ids, boxes_project, shapes_project
):
    bpid, bids = boxes_project
    drawn = [box("c002", [0.1, 0.1, 0.5, 0.5]), box("c003", [0.5, 0.5, 0.4, 0.4])]
    labels.set_boxes(bpid, bids[0], drawn, 0)
    labels.set_boxes(bpid, bids[1], drawn, 0)  # an example of each class stays
    labels.set_class(pid, ids[0], "c001", 0, how="key")
    labels.set_class(pid, ids[1], "c001", 0)
    spid, sids = shapes_project
    shape = ShapeInput(None, "c002", "mask", mask=block_mask(0, 0, 10, 10))
    labels.set_shapes(spid, sids[0], [shape], 0, annotation_type="segmentation")
    labels.set_shapes(spid, sids[1], [shape], 0, annotation_type="segmentation")
    cases = [
        (bpid, bids[0], "detection"),
        (pid, ids[0], "classification"),
        (spid, sids[0], "segmentation"),
    ]
    for project, iid, kind in cases:
        before = labels.get(project, iid, annotation_type=kind)
        labels.reserve(project, [iid], annotation_type=kind)
        labels.promote_reference(project, [iid], annotation_type=kind)
        after = labels.get(project, iid, annotation_type=kind)
        assert (after.objects, after.image_classes, after.updated) == (
            before.objects,
            before.image_classes,
            before.updated,
        ), kind  # drawn, not imported: same source, via and time
        assert after.rev == before.rev + 2 and after.reference is None


def test_keeping_a_selection_leaves_each_class_an_image_to_teach(labels, pid, ids, boxes_project):
    for position, iid in enumerate(ids[:3]):
        labels.set_class(pid, iid, "c001" if position < 2 else "c002", 0)
    report = labels.reserve(pid, ids[:3])
    assert report.updated == (ids[0],)  # the second c001 and the only c002 are the last that teach them
    assert sorted((item.image_id, item.code, item.params["class"]) for item in report.failed) == [
        (ids[1], "last_example", "c001"),
        (ids[2], "last_example", "c002"),
    ]
    bpid, bids = boxes_project
    for iid in bids:
        labels.set_boxes(bpid, iid, [box("c002", [0.1, 0.1, 0.5, 0.5])], 0, complete=True)
    kept = labels.reserve(bpid, bids, annotation_type="detection")
    assert len(kept.updated) == len(bids) - 1 and [item.code for item in kept.failed] == ["last_example"]
