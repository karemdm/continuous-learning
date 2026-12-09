import pytest

from continuous_learning.core.errors_ml import ModelsNotComparable
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.ml.learning import advice
from continuous_learning.ml.learning.advice import (
    EXAMPLES_PER_CLASS,
    FINETUNE_FAMILY,
    NOT_COMPARED,
    Verdicts,
    finetune_advice,
    fingerprint,
    memory_versions,
)
from continuous_learning.ml.versions.models import version_dir
from continuous_learning.ml.versions.versions import ANSWERS_FILE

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
    monkeypatch.setattr(advice, "VERDICTS", Verdicts())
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


def reference(image_id, class_id):
    return LabelEntry(image_id=image_id, rev=0, class_id=None, source=None, reference=class_id)


def write_answers(project_dir, number, text):
    folder = version_dir(project_dir, number)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / ANSWERS_FILE).write_text(text, encoding="utf-8")


def test_the_verdict_is_compared_once_until_what_it_depends_on_changes(monkeypatch, tmp_path):
    compared = Compared("no_clear_difference")
    monkeypatch.setattr(advice, "compare_versions", compared)
    monkeypatch.setattr(advice, "VERDICTS", Verdicts())
    write_answers(tmp_path, 3, "{}")
    write_answers(tmp_path, 4, "{}")
    entries = {"i1": reference("i1", "a"), "i2": reference("i2", "b")}
    groups = {"i1": "g1"}
    for _ in range(3):  # the Models screen opened again and again
        assert finetune_advice(tmp_path, "classification", {"a": 60}, CARDS, entries, groups)["verdict"]
    assert compared.calls == [(3, 4)]
    changed = [
        ({**entries, "i2": reference("i2", "a")}, groups),  # a reference label changed
        (entries, {"i1": "g1", "i2": "g1"}),  # the near-duplicate groups changed
    ]
    for others, other_groups in changed:
        finetune_advice(tmp_path, "classification", {"a": 60}, CARDS, others, other_groups)
    write_answers(tmp_path, 4, '{"i1": {"class": "a"}}')  # the answers of a version changed
    finetune_advice(tmp_path, "classification", {"a": 60}, CARDS, entries, groups)
    assert compared.calls == [(3, 4)] * 4


def test_an_image_out_of_the_evaluation_does_not_change_the_fingerprint(tmp_path):
    entries = {"i1": reference("i1", "a"), "i2": None, "i3": reference("i3", None)}
    labelled = LabelEntry(image_id="i4", rev=1, class_id="a", source="human", reference="a", seen=True)
    first = fingerprint(tmp_path, [1, 2], entries, {})
    assert fingerprint(tmp_path, [1, 2], {**entries, "i4": labelled}, {"i3": "g"}) == first
    assert fingerprint(tmp_path, [1, 2], {"i1": reference("i1", "b")}, {}) != first


def test_the_cache_keeps_the_newest_verdicts_and_drops_the_oldest():
    verdicts, calls = Verdicts(kept=2), []
    for key in ["k1", "k2", "k1", "k3", "k1", "k2"]:
        verdicts.get(("p", "classification", 1, 2, key), lambda key=key: calls.append(key) or key)
    assert calls == ["k1", "k2", "k3", "k2"]  # k1 was used again before k3 came, so k2 was dropped
