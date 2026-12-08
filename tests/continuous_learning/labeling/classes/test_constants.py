"""Tests of labeling.classes.constants."""

from continuous_learning.labeling.classes.constants import LABEL_SOURCES, SOURCES


def test_provenance_values_are_the_ones_of_d5():
    assert SOURCES == ("human", "corrected", "confirmed", "accepted_batch", "model", "rejected")
    assert LABEL_SOURCES == SOURCES[:4]
