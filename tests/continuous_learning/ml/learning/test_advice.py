import pytest

from continuous_learning.core.errors_ml import ModelsNotComparable
from continuous_learning.ml.learning import advice
from continuous_learning.ml.learning.advice import (
    EXAMPLES_PER_CLASS,
    FINETUNE_FAMILY,
    NOT_COMPARED,
    finetune_advice,
    memory_versions,
)

CARDS = [
    {"number": 1},  # learned before cards named their approach: a memory one
    {"number": 2, "approach": "finetune"},
    {"number": 3, "approach": "memory"},
    {"number": 4, "approach": "memory"},
]


class Compared:
    """A stand-in for ``compare_versions`` that records the versions and answers a fixed verdict."""

    def __init__(self, verdict):
        self.verdict = verdict
        self.calls = []

    def __call__(self, project_dir, annotation_type, a, b, entries, groups):
        self.calls.append((a, b))
        if self.verdict is None:
            raise ModelsNotComparable(a, b, "no_common_reference")
        return {"verdict": self.verdict}


def advise(monkeypatch, tmp_path, per_class, cards, verdict):
    compared = Compared(verdict)
    monkeypatch.setattr(advice, "compare_versions", compared)
    return finetune_advice(tmp_path, "classification", per_class, cards, {}, {}), compared


def test_memory_versions_skip_the_fine_tuned_ones():
    assert memory_versions(CARDS) == [1, 3, 4]
    assert memory_versions([]) == []


def test_recommended_with_enough_examples_and_no_clear_difference(monkeypatch, tmp_path):
    found, compared = advise(monkeypatch, tmp_path, {"a": 60, "b": 50}, CARDS, "no_clear_difference")
    assert compared.calls == [(3, 4)]  # the last two memory versions, older first
    assert found == {
        "family": FINETUNE_FAMILY,
        "examples_per_class": EXAMPLES_PER_CLASS,
        "smallest_class": 50,
        "examples_ready": True,
        "versions": [3, 4],
        "verdict": "no_clear_difference",
        "recommended": True,
    }


@pytest.mark.parametrize(
    ("per_class", "verdict", "ready"),
    [
        ({"a": 60, "b": 49}, "no_clear_difference", False),  # a class still has too few examples
        ({"a": 60, "b": 60}, "better", True),  # the memory still improves
        ({"a": 60, "b": 60}, None, True),  # the two versions share no reference image
        ({}, "no_clear_difference", False),  # no class yet
    ],
)
def test_not_recommended_while_a_part_of_the_rule_is_missing(
    monkeypatch, tmp_path, per_class, verdict, ready
):
    found, _ = advise(monkeypatch, tmp_path, per_class, CARDS, verdict)
    assert found["recommended"] is False and found["examples_ready"] is ready
    assert found["verdict"] == (verdict or NOT_COMPARED)


def test_fewer_than_two_memory_versions_are_not_compared(monkeypatch, tmp_path):
    found, compared = advise(monkeypatch, tmp_path, {"a": 80, "b": 80}, CARDS[:2], "no_clear_difference")
    assert compared.calls == [] and found["verdict"] == NOT_COMPARED and found["versions"] == []
    assert found["recommended"] is False
