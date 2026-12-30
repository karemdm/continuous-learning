import json
from collections import Counter
from dataclasses import replace
from unittest.mock import Mock

import pytest
from tests.conftest import answer_of
from tests.continuous_learning.labeling.conftest import block_mask, image_id

from continuous_learning.core.errors import AppError
from continuous_learning.core.storage import write_json
from continuous_learning.labeling.boxes.boxes import BoxInput
from continuous_learning.labeling.classes.constants import (
    HUMAN,
    ROLE_IN_PROGRESS,
    ROLE_TAUGHT,
    ROLE_UNLABELED,
)
from continuous_learning.labeling.classes.filters import teaching_per_class
from continuous_learning.labeling.classes.label_index import BOX_REFERENCE, SEPARATOR, SHAPED_ROW, LabelEntry
from continuous_learning.labeling.classes.review import is_pending
from continuous_learning.labeling.classes.store import LabelStore
from continuous_learning.labeling.classes.summaries import (
    ClassImport,
    LabelSummary,
    ObjectImport,
    ReferenceSummary,
    is_image_id,
    is_labeled,
    is_settled,
    role_of,
)
from continuous_learning.labeling.labels import Labels
from continuous_learning.labeling.shapes.mask_review import MaskGuess
from continuous_learning.labeling.shapes.shapes import MASK, POLYGON, ShapeInput
from continuous_learning.projects.image_records import ImageRecord

CLASSIFICATION, DETECTION, SEGMENTATION = "classification", "detection", "segmentation"
TYPES = (CLASSIFICATION, DETECTION, SEGMENTATION)
TRIANGLE = [[0.1, 0.1], [0.6, 0.1], [0.3, 0.7]]


def test_an_image_id_is_sixteen_lower_case_hex_digits():
    assert is_image_id("a1b2c3d4e5f60718")
    assert not is_image_id("A1B2C3D4E5F60718")
    assert not is_image_id("../a1b2c3d4e5f6")


def test_an_image_without_a_label_file_is_unlabeled_and_not_settled():
    assert not is_labeled(None)
    assert not is_settled(None)
    assert role_of(None) == ROLE_UNLABELED


def test_objects_nobody_marked_complete_are_in_progress_and_complete_ones_teach():
    drawn = LabelEntry(image_id="a", rev=1, class_id=None, source=None, boxes=(("A", 1),), objects=1)
    assert role_of(drawn) == ROLE_IN_PROGRESS
    assert role_of(replace(drawn, complete=True)) == ROLE_TAUGHT


def test_a_label_that_does_not_teach_is_not_taught_as_learning_reads_it():
    batch = LabelEntry(image_id="a", rev=1, class_id="A", source="accepted_batch")
    assert role_of(batch) == ROLE_IN_PROGRESS  # learning leaves a bulk-accepted class out
    assert role_of(replace(batch, source="confirmed")) == ROLE_TAUGHT
    held = LabelEntry(
        image_id="a", rev=1, class_id=None, source=None, boxes=(("A", 1),), held=(("A", 1),), objects=1
    )
    assert role_of(replace(held, complete=True)) == ROLE_IN_PROGRESS  # every box held back


@pytest.fixture
def every_type(projects, classes):
    """A project of ten images of 40 x 30 px with the three kinds of label and one damaged label file.

    Classes: A c001 and B c002 (classification), Scratch c003 and Void c004 (detection), Cell c005 and
    Dust c006 (segmentation).
    """
    project = projects.create("Every type", types=list(TYPES))
    for name, kind in (("A", 0), ("B", 0), ("Scratch", 1), ("Void", 1), ("Cell", 2), ("Dust", 2)):
        classes.add(project.id, name, annotation_type=TYPES[kind])
    records = {
        image_id(n): ImageRecord(image_id(n), f"{n}.png", (), ".png", "x", 10, 40, 30, "2026-01-01", "g")
        for n in range(1, 11)
    }
    data = {"format_version": 1, "images": {key: item.to_json() for key, item in records.items()}}
    write_json(projects.path_of(project.id) / "images.json", data)
    damaged = projects.path_of(project.id) / "labels" / f"{image_id(10)}.json"
    damaged.parent.mkdir(parents=True, exist_ok=True)
    damaged.write_text("{not json", encoding="utf-8")  # before any index: every type lists it as damaged
    return project.id, list(records)


def box(class_id, bbox=(0.1, 0.1, 0.4, 0.4)):
    return BoxInput(None, class_id, list(bbox), HUMAN)


def write_classes(labels, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0)
    labels.import_references(pid, [ClassImport(ids[1], "c002")], "measure_some")  # kept to measure
    for iid, mine in ((ids[2], "c002"), (ids[3], "c001")):  # a person labels a reference: a pair
        labels.import_references(pid, [ClassImport(iid, "c001")], "measure_some")
        labels.set_class(pid, iid, mine, 0)
    labels.import_references(pid, [ClassImport(ids[5], "c001")], "measure_all")
    guess = {"score": 0.8, "margin": 0.3, "model": 1, "run": "j1"}
    labels.suggest_many(pid, [(ids[4], {**guess, "class": "c002", "level": "uncertain"})])  # pending review
    labels.suggest_many(pid, [(ids[5], {**guess, "class": "c001", "level": "likely"})])  # held back


def write_boxes(labels, pid, ids):
    labels.set_boxes(pid, ids[0], [box("c003"), box("c004", (0.5, 0.5, 0.3, 0.3))], 0, complete=True)
    answer_of(
        labels.import_box_reference_batch(
            pid, [ObjectImport(ids[1], (box("c003"), box("c003"), box("c004")), True)], "measure_some"
        )
    )
    answer_of(
        labels.import_box_reference_batch(pid, [ObjectImport(ids[2], (box("c004"),), True)], "measure_some")
    )
    labels.set_boxes(pid, ids[2], [box("c004")], 0)  # a person draws it: it leaves the evaluation
    answer_of(
        labels.import_box_reference_batch(pid, [ObjectImport(ids[3], (), True)], "measure_some")
    )  # a reference with no object
    labels.set_boxes(pid, ids[4], [], 0, absent=["c004"])
    labels.set_boxes(pid, ids[5], [], 0, complete=True)  # No object
    suggested = {"class": "c003", "bbox": [0.1, 0.1, 0.5, 0.5], "score": 0.9, "level": "likely"}
    labels.suggest_boxes_many(pid, [(ids[6], {"boxes": [suggested], "model": 2, "run": "j9"})])
    answer_of(
        labels.import_box_reference_batch(pid, [ObjectImport(ids[7], (box("c004"),), False)], "measure_all")
    )
    labels.suggest_boxes_many(pid, [(ids[7], {"boxes": [suggested], "model": 2, "run": "j9"})])


def write_shapes(labels, pid, ids):
    triangle = [ShapeInput(None, "c005", POLYGON, points=TRIANGLE)]
    both = [*triangle, ShapeInput(None, "c006", MASK, mask=block_mask(5, 5, 15, 25))]
    labels.set_shapes(pid, ids[0], both, 0, complete=True, annotation_type=SEGMENTATION)
    answer_of(
        labels.import_shape_reference_batch(
            pid, [ObjectImport(ids[1], tuple(both), True)], "measure_some", annotation_type=SEGMENTATION
        )
    )
    answer_of(
        labels.import_shape_reference_batch(
            pid, [ObjectImport(ids[2], tuple(triangle), True)], "measure_some", annotation_type=SEGMENTATION
        )
    )
    labels.set_shapes(pid, ids[2], triangle, 0, annotation_type=SEGMENTATION)
    answer_of(
        labels.import_shape_reference_batch(
            pid, [ObjectImport(ids[3], (), True)], "measure_some", annotation_type=SEGMENTATION
        )
    )
    labels.set_shapes(pid, ids[4], [], 0, absent=["c006"], annotation_type=SEGMENTATION)
    guess = [(ids[6], [MaskGuess("c006", block_mask(0, 0, 10, 10), 0.4, "uncertain")], 3, "j2")]
    labels.suggest_masks_many(pid, guess, kind="mask", annotation_type=SEGMENTATION)


def scanned_summary(labels, project_id, annotation_type):
    """The summary as an older version made it: the label file of every image of the evaluation whose
    reference holds objects is read to count its classes. Here every label file is read, not only those."""
    project = labels.projects.get(project_id)
    known = labels.images.load(project_id)
    found, damaged, objects = [], [], {}
    for path in sorted((labels.projects.path_of(project_id) / "labels").glob("*.json")):
        if path.stem not in known:
            continue
        try:
            record = labels._read(project_id, path.stem).record(annotation_type)
        except AppError:
            damaged.append(path.stem)
            continue
        found.append(record.entry())
        objects[path.stem] = () if record.reference is None else record.reference.objects
    class_ids = [item.id for item in project.classes_of(annotation_type)]
    counts = Counter(entry.class_id for entry in found if entry.class_id is not None)
    boxes = Counter()
    for entry in found:
        counts.update(class_id for class_id, _ in entry.boxes)
        boxes.update(dict(entry.boxes))
    labeled = sum(1 for entry in found if entry.labeled and not is_pending(entry))
    teaching = teaching_per_class(found)
    held = Counter(entry.reference for entry in found if entry.in_evaluation)
    if any(entry.reference == BOX_REFERENCE for entry in found):
        held = Counter()
        for entry in found:
            if entry.reference == BOX_REFERENCE and entry.in_evaluation:
                held.update({str(item.get("class")) for item in objects[entry.image_id]})
    pairs = [entry for entry in found if entry.reference is not None and entry.seen]
    paired = [entry for entry in pairs if entry.class_id is not None]
    reference = ReferenceSummary(
        total=sum(1 for entry in found if entry.in_evaluation),
        per_class={class_id: held.get(class_id, 0) for class_id in class_ids},
        seen=len(pairs),
        paired=len(paired),
        agree=sum(1 for entry in paired if entry.class_id == entry.reference),
    )
    return LabelSummary(
        annotation_type=annotation_type,
        total_images=len(known),
        labeled=labeled,
        unlabeled=len(known) - labeled,
        per_class={class_id: counts.get(class_id, 0) for class_id in class_ids},
        reference=reference,
        damaged=tuple(damaged),
        boxes_per_class={class_id: boxes.get(class_id, 0) for class_id in class_ids},
        complete=sum(1 for entry in found if entry.complete),
        teaching_per_class={class_id: teaching.get(class_id, 0) for class_id in class_ids},
    )


def strip_reference_classes(cache):
    """Rewrite a saved index as an older version wrote it: no cell for the reference classes and after it.

    Returns:
        The ids of the rows that lost cells.
    """
    data = json.loads(cache.read_text(encoding="utf-8"))
    stripped = set()
    for key, text in data["rows"].items():
        cells = text.split(SEPARATOR)
        if len(cells) >= SHAPED_ROW:
            stripped.add(key)
        data["rows"][key] = SEPARATOR.join(cells[: SHAPED_ROW - 1])
    cache.write_text(json.dumps(data), encoding="utf-8")
    return stripped


@pytest.fixture
def reads(monkeypatch):
    """Count the label files read (the summary of the index reads none)."""
    spy = Mock(wraps=LabelStore._read_path)
    monkeypatch.setattr(LabelStore, "_read_path", spy)
    return spy


def test_the_summary_from_the_index_is_the_summary_of_a_full_scan(
    labels, projects, images, every_type, reads
):
    """The reference per class of objects comes from the index, field for field the same."""
    pid, ids = every_type
    write_classes(labels, pid, ids)
    write_boxes(labels, pid, ids)
    write_shapes(labels, pid, ids)
    expected = {kind: scanned_summary(labels, pid, kind) for kind in TYPES}
    assert expected[DETECTION].reference.per_class == {"c003": 1, "c004": 2}  # ids[1] counts once for c003
    assert expected[SEGMENTATION].reference.per_class == {"c005": 1, "c006": 1}
    assert expected[CLASSIFICATION].reference == ReferenceSummary(2, {"c001": 1, "c002": 1}, 2, 2, 1)
    assert expected[DETECTION].damaged == (ids[9],) and expected[DETECTION].complete == 2
    reads.reset_mock()
    for kind in TYPES:
        assert labels.summary(pid, annotation_type=kind) == expected[kind], kind
    labels.flush()
    restarted = Labels(projects, images)  # the saved index, read again
    for kind in TYPES:
        assert restarted.summary(pid, annotation_type=kind) == expected[kind], kind
    assert reads.call_count == 0


def test_an_index_saved_without_the_reference_classes_reads_their_files_again(
    labels, projects, images, every_type, reads
):
    pid, ids = every_type
    write_boxes(labels, pid, ids)
    write_shapes(labels, pid, ids)
    labels.flush()
    folder = projects.path_of(pid)
    stripped = {
        kind: strip_reference_classes(folder / f"labels.{kind}.index.json")
        for kind in (DETECTION, SEGMENTATION)
    }
    older = Labels(projects, images)
    assert {ids[1], ids[2], ids[3]} <= stripped[SEGMENTATION] and ids[7] in stripped[DETECTION]
    for kind in (DETECTION, SEGMENTATION):
        reads.reset_mock()
        summary = older.summary(pid, annotation_type=kind)
        assert {call.args[1] for call in reads.call_args_list} == stripped[
            kind
        ]  # only the rows that lost cells
        assert summary == scanned_summary(labels, pid, kind), kind
        rows = json.loads((folder / f"labels.{kind}.index.json").read_text(encoding="utf-8"))["rows"]
        assert len(rows[ids[1]].split(SEPARATOR)) >= SHAPED_ROW  # saved again with the classes
