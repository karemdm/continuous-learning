import numpy as np
import pytest

from continuous_learning.core.errors import ModelsNotComparable
from continuous_learning.labeling.label_index import LabelEntry
from continuous_learning.ml import compare as cmp
from continuous_learning.ml.models import reserve_number, write_card
from continuous_learning.ml.versions import write_answers

CLASSES = ("a", "b", "c")


def reference(count_per_class):
    truth = {f"i{name}{n:02d}": name for name in CLASSES for n in range(count_per_class)}
    entries = {image: LabelEntry(image, 0, None, None, reference=name) for image, name in truth.items()}
    entries["labelled"] = LabelEntry("labelled", 1, "a", "human", reference="a", seen=True)
    entries["free"] = None
    return truth, entries


def version(project, answers, family="cls-memory-dinov2"):
    number = reserve_number(project)
    write_card(project, number, {"type": "classification", "family": family})
    if answers is not None:
        write_answers(project, number, {image: {"class": name} for image, name in answers.items()})
    return number


def wrong(truth, share, seed):
    rng = np.random.default_rng(seed)
    return {
        image: (name if rng.random() >= share else CLASSES[(CLASSES.index(name) + 1) % 3])
        for image, name in truth.items()
    }


def test_a_clearly_better_version_is_better_and_the_other_way_round_worse(tmp_path):
    truth, entries = reference(30)
    weak, strong = version(tmp_path, wrong(truth, 0.5, 1)), version(tmp_path, wrong(truth, 0.02, 2))
    result = cmp.compare_versions(tmp_path, "classification", weak, strong, entries, {})
    assert result["verdict"] == cmp.BETTER and result["n"] == 90 and result["groups"] == 90
    assert result["difference"]["low"] > 0
    assert result["b"]["macro_f1"]["value"] > result["a"]["macro_f1"]["value"]
    assert result["a"]["family"] == "cls-memory-dinov2" and result["primary"] == "macro_f1"
    assert cmp.compare_versions(tmp_path, "classification", strong, weak, entries, {})["verdict"] == cmp.WORSE


def test_the_same_answers_make_no_clear_difference_and_groups_are_resampled_together(tmp_path):
    truth, entries = reference(12)
    answers = wrong(truth, 0.2, 3)
    a, b = version(tmp_path, answers), version(tmp_path, answers)
    groups = {image: image[:2] for image in truth}  # one group per class
    result = cmp.compare_versions(tmp_path, "classification", a, b, entries, groups)
    assert result["verdict"] == cmp.NO_CLEAR_DIFFERENCE and result["difference"]["value"] == 0.0
    assert result["groups"] == 3


def test_few_reference_images_give_not_enough_data(tmp_path):
    truth, entries = reference(5)
    a, b = version(tmp_path, truth), version(tmp_path, wrong(truth, 0.5, 1))
    result = cmp.compare_versions(tmp_path, "classification", a, b, entries, {})
    assert result["verdict"] == cmp.NOT_ENOUGH_DATA and "difference" not in result and result["n"] == 15


def test_versions_without_answers_or_without_common_images_cannot_be_compared(tmp_path):
    truth, entries = reference(10)
    kept, lost = version(tmp_path, truth), version(tmp_path, None)
    with pytest.raises(ModelsNotComparable):
        cmp.compare_versions(tmp_path, "classification", kept, lost, entries, {})
    elsewhere = version(tmp_path, {"other": "a"})
    with pytest.raises(ModelsNotComparable):
        cmp.compare_versions(tmp_path, "classification", kept, elsewhere, entries, {})


def test_the_verdict_follows_the_interval():
    assert cmp.verdict_of(0.01, 0.2) == cmp.BETTER
    assert cmp.verdict_of(-0.2, -0.01) == cmp.WORSE
    assert cmp.verdict_of(-0.1, 0.1) == cmp.NO_CLEAR_DIFFERENCE
