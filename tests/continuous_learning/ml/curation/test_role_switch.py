"""Tests of role_switch."""

from dataclasses import dataclass
from pathlib import Path

from continuous_learning.labeling.classes.summaries import BulkFailure, BulkReport
from continuous_learning.ml.curation.role_switch import switch_roles
from continuous_learning.ml.curation.roles import role_changes


@dataclass
class FakeProjects:
    folder: Path

    def path_of(self, project_id):
        return self.folder


class FakeLabels:
    """Two reference images (r1, r2), two taught images (t1, t2); t2 cannot move."""

    def __init__(self, folder):
        self.projects = FakeProjects(folder)
        self.moved = []

    def reference_ids(self, project_id, annotation_type):
        return {"r1", "r2"}

    def labeled_ids(self, project_id, annotation_type):
        return {"r1", "r2", "t1", "t2"}

    def reserve(self, project_id, ids, annotation_type):
        self.moved.append(("measure", list(ids)))
        done = tuple(item for item in ids if item != "t2")
        return BulkReport(done, tuple(BulkFailure(item, "image_busy", {}) for item in ids if item == "t2"))

    def promote_reference(self, project_id, ids, annotation_type):
        self.moved.append(("teach", list(ids)))
        return BulkReport(tuple(ids), ())


def test_without_confirm_nothing_moves_and_the_answer_says_what_would(tmp_path):
    labels = FakeLabels(tmp_path)
    found = switch_roles(labels, "p", "classification", {"r1", "t1"}, ["r1", "r1", "t1", "x"], "teach", False)
    assert (found.applied, found.changes, found.leaving_measure, found.versions) == (False, 1, 1, [])
    assert labels.moved == [] and role_changes(tmp_path).of("classification") is None


def test_keeping_to_measure_moves_the_taught_images_and_stamps_the_change(tmp_path):
    labels = FakeLabels(tmp_path)
    found = switch_roles(
        labels, "p", "classification", {"r1", "t1", "t2"}, ["t1", "t2", "r1"], "measure", True
    )
    assert labels.moved == [("measure", ["t1", "t2"])]
    assert (found.applied, found.changes, found.leaving_measure, found.failed) == (
        True,
        1,
        0,
        [("t2", "image_busy")],
    )
    change = role_changes(tmp_path).of("classification")
    assert change is not None and change.measure == {"r1", "r2"}  # what is kept to measure after it
