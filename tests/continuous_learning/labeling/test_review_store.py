"""Tests of labeling.review_store."""

import pytest

from continuous_learning.core.errors_data import ImageNotFound
from continuous_learning.labeling.classes.records import LabelRecord
from continuous_learning.labeling.review import AnswerBlock
from continuous_learning.labeling.review_store import waits_for_check


def test_a_label_marked_empty_with_nothing_else_waits_for_a_check():
    assert waits_for_check(LabelRecord("a", complete=True), 3)
    assert waits_for_check(LabelRecord("a", absent=("c1",)), 3)


def test_a_label_with_objects_suggestions_or_no_mark_never_waits_for_a_check():
    assert not waits_for_check(LabelRecord("a"), 3)
    assert not waits_for_check(LabelRecord("a", complete=True, objects=({"id": "o1"},)), 3)
    assert not waits_for_check(LabelRecord("a", complete=True, suggestions=({"id": "s1"},)), 3)


def test_a_previous_check_is_replaced_but_a_rejected_check_of_the_same_version_stops_it():
    checked = LabelRecord("a", complete=True, suggestions=({"id": "s1", "check": True},))
    assert waits_for_check(checked, 3)
    refused = LabelRecord("a", complete=True, rejected_suggestions=({"check": True, "model": 3},))
    assert not waits_for_check(refused, 3) and waits_for_check(refused, 4)


SEEN = []


def mark_complete(block, updated, stamp):
    """An undo that keeps what it was given and marks the image complete."""
    SEEN.append((block, updated))
    return AnswerBlock((), (), (), (), True), {"by": "human", "at": stamp}


def test_an_undo_writes_the_block_it_gives_with_the_next_revision(labels, pid, ids):
    SEEN.clear()
    written = labels._undo_review(pid, ids[0], 0, "classification", mark_complete)
    assert written.rev == 1 and written.complete is True and written.updated["by"] == "human"
    assert SEEN == [(AnswerBlock((), (), (), (), False), None)]
    assert labels._undo_review(pid, ids[0], 1, "classification", mark_complete).rev == 2


def test_an_undo_on_an_image_the_project_does_not_list_is_refused(labels, pid, ids):
    with pytest.raises(ImageNotFound):
        labels._undo_review(pid, "f" * 16, 0, "classification", lambda block, updated, stamp: (block, {}))
