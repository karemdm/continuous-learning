from collections import Counter
from types import SimpleNamespace

import pytest

from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.data.importing.classification.labeled_plan import CONFLICTS_KEPT, MISSING_KEPT
from continuous_learning.data.importing.labeled_jobs import (
    check_purpose,
    ingest_then_label,
    kept_lists,
    labeled_params,
    outcome_counts,
)
from continuous_learning.labeling.classes.constants import KEPT, REPLACED, SAME, SET
from continuous_learning.projects.image_records import ImportReport


class FakeImages:
    """An image store whose ingest resolves every candidate to an image id, cancelled or not."""

    def __init__(self, cancelled):
        self.cancelled = cancelled
        self.calls = []

    def ingest(self, project_id, candidates, progress, cancelled, ignored, detect_masks, placed):
        self.calls.append((project_id, candidates, ignored, detect_masks))
        progress(2, 5)
        report = ImportReport()
        report.resolved = {index: f"i{index:04d}" for index, _ in enumerate(candidates)}
        report.cancelled = self.cancelled
        return report


def stop_labelling(resolved, context):
    return sorted(resolved.values()), True


def keep_labelling(resolved, context):
    return len(resolved), False


def test_a_purpose_or_a_count_no_import_accepts_is_refused():
    check_purpose("teach_some", 1)
    with pytest.raises(InvalidRequest) as purpose:
        check_purpose("guess", 5)
    with pytest.raises(InvalidRequest) as count:
        check_purpose("teach_all", 0)
    assert purpose.value.params == {"fields": "purpose"} and count.value.params == {"fields": "per_class"}


def test_the_labels_are_set_after_the_ingest_and_a_cancel_of_either_step_is_reported():
    context = SimpleNamespace(progress=lambda *args, **kwargs: None, cancelled=lambda: False)
    images = FakeImages(cancelled=False)
    report, tally = ingest_then_label(images, "p0001", ["a", "b"], None, context, stop_labelling)
    assert tally == ["i0000", "i0001"] and report.cancelled
    assert images.calls == [("p0001", ["a", "b"], 0, False)]
    report, tally = ingest_then_label(
        FakeImages(cancelled=True), "p0001", ["a"], None, context, keep_labelling
    )
    assert tally == 1 and report.cancelled


def test_the_outcomes_are_reported_with_the_same_keys_by_every_type():
    outcomes = Counter({SET: 3, REPLACED: 1, KEPT: 2, SAME: 4, "taught": 5})
    assert outcome_counts(outcomes) == {
        "set": 3,
        "replaced": 1,
        "kept": 2,
        "same": 4,
        "unlabeled": 0,
        "in_import": 0,
        "taught": 5,
        "reference": 0,
    }


def test_only_the_first_conflicts_and_missing_files_are_listed_with_the_count_of_the_rest():
    conflicts = [{"image": str(index)} for index in range(CONFLICTS_KEPT + 3)]
    missing = [f"{index}.jpg" for index in range(MISSING_KEPT + 1)]
    kept = kept_lists(conflicts, missing)
    assert len(kept["conflicts"]) == CONFLICTS_KEPT and kept["conflicts_omitted"] == 3
    assert len(kept["missing"]) == MISSING_KEPT and kept["missing_omitted"] == 1
    assert kept["missing_count"] == MISSING_KEPT + 1
    assert kept_lists([], []) == {
        "conflicts": [],
        "conflicts_omitted": 0,
        "missing": [],
        "missing_omitted": 0,
        "missing_count": 0,
    }


def test_the_job_shows_the_type_the_conflicts_and_the_split():
    shown = labeled_params({"source": "boxes"}, None, "detection", True, "teach_some", 10, 7)
    assert shown == {
        "source": "boxes",
        "labeled": 1,
        "type": "detection",
        "conflicts": "replace",
        "purpose": "teach_some",
        "per_class": 10,
        "seed": 7,
    }
    shown = labeled_params({}, None, "detection", False, "teach_all", 1, 0)
    assert shown["conflicts"] == "keep" and shown["labeled"] == 1


def test_the_images_and_the_labels_report_under_their_own_step_so_the_count_does_not_go_back():
    reported = []
    context = SimpleNamespace(
        progress=lambda *args, **kwargs: reported.append((args, kwargs)), cancelled=lambda: False
    )
    ingest_then_label(FakeImages(cancelled=False), "p0001", ["a"], None, context, keep_labelling)
    assert reported == [((2, 5), {"unit": "items", "phase": "images"})]
