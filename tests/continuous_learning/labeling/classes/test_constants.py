"""Tests of labeling.classes.constants."""

from continuous_learning.labeling.classes.constants import ACCEPTED_BATCH, LABEL_SOURCES, REVIEWED_SOURCES


def test_a_reviewed_label_is_a_stored_label_and_a_bulk_acceptance_is_not_reviewed():
    assert REVIEWED_SOURCES < frozenset(LABEL_SOURCES)
    assert set(LABEL_SOURCES) - REVIEWED_SOURCES == {ACCEPTED_BATCH}
