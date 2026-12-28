import numpy as np
import pytest

from continuous_learning.core.errors_ml import ModelsNotComparable
from continuous_learning.labeling.classes.label_index import BOX_REFERENCE, LabelEntry
from continuous_learning.ml.measure import compare as cmp
from continuous_learning.ml.measure import compare_multi as multi
from continuous_learning.ml.versions.models import reserve_number, write_card
from continuous_learning.ml.versions.versions import write_answers

SETS = (("a",), ("b",), ("a", "b"), ("c",), ())


def reference(per_set):
    truth = {f"i{k}-{n:02d}": found for k, found in enumerate(SETS) for n in range(per_set)}
    entries = {
        image: LabelEntry(image, 0, None, None, reference=BOX_REFERENCE, reference_classes=found)
        for image, found in truth.items()
    }
    entries["labelled"] = LabelEntry("labelled", 1, "a", "human", reference=BOX_REFERENCE, seen=True)
    entries["free"] = None
    return truth, entries


def version(project, answers, multi_label=True):
    number = reserve_number(project)
    write_card(
        project, number, {"type": "classification", "family": "cls-memory-dinov2", "multi_label": multi_label}
    )
    if answers is not None:
        kept = {
            image: {"class": "a", "classes": [{"class": name, "score": 0.9} for name in found]}
            for image, found in answers.items()
        }
        write_answers(project, number, kept)
    return number


def wrong(truth, share, seed):
    rng = np.random.default_rng(seed)
    return {
        image: (found if rng.random() >= share else ("c",) if found != ("c",) else ("a",))
        for image, found in truth.items()
    }


def test_a_clearly_better_multi_label_version_is_better_with_plain_scores_on_each_side(tmp_path):
    truth, entries = reference(12)
    weak, strong = version(tmp_path, wrong(truth, 0.6, 1)), version(tmp_path, wrong(truth, 0.02, 2))
    result = multi.compare_multi(tmp_path, "classification", weak, strong, entries, {})
    assert result["verdict"] == cmp.BETTER and result["multi_label"] is True and result["n"] == 60
    assert result["difference"]["low"] > 0 and result["primary"] == "macro_f1"
    assert result["b"]["macro_f1"] > result["a"]["macro_f1"] and isinstance(result["a"]["micro_f1"], float)
    assert result["discordant"]["b_only"] > result["discordant"]["a_only"] and result["same_answers"] is False
    assert multi.compare_multi(tmp_path, "classification", strong, weak, entries, {})["verdict"] == cmp.WORSE


def test_the_same_sets_make_no_clear_difference_and_a_rare_class_not_enough_data(tmp_path):
    truth, entries = reference(12)
    a, b = version(tmp_path, truth), version(tmp_path, truth)
    same = multi.compare_multi(
        tmp_path, "classification", a, b, entries, {image: image[:2] for image in truth}
    )
    assert (
        same["verdict"] == cmp.NO_CLEAR_DIFFERENCE
        and same["difference"]["value"] == 0.0
        and same["groups"] == 5
        and same["same_answers"] is True
    )
    assert same["a"]["macro_f1"] == 1.0 and same["a"]["subset_accuracy"] == 1.0
    few_truth, few_entries = reference(4)
    few = multi.compare_multi(
        tmp_path,
        "classification",
        version(tmp_path, few_truth),
        version(tmp_path, few_truth),
        few_entries,
        {},
    )
    assert few["verdict"] == cmp.NOT_ENOUGH_DATA and "difference" not in few
    assert {row["class"]: row["n"] for row in few["classes"]} == {"a": 8, "b": 8, "c": 4}


def test_a_mixed_pair_or_a_pair_without_answers_cannot_be_compared(tmp_path):
    truth, entries = reference(10)
    sets, lost = version(tmp_path, truth), version(tmp_path, None)
    single = version(tmp_path, None, multi_label=False)
    assert multi.is_multi_pair(tmp_path, "classification", sets, lost) is True
    with pytest.raises(ModelsNotComparable):
        multi.is_multi_pair(tmp_path, "classification", sets, single)
    with pytest.raises(ModelsNotComparable):
        multi.compare_multi(tmp_path, "classification", sets, lost, entries, {})
    elsewhere = version(tmp_path, {"other": ("a",)})
    with pytest.raises(ModelsNotComparable):
        multi.compare_multi(tmp_path, "classification", sets, elsewhere, entries, {})


def test_the_macro_f1_gives_each_class_the_same_weight():
    truth = np.array([[True, False], [True, False], [False, True]])
    answers = np.array([[True, False], [True, False], [False, False]])
    counts = multi.class_counts(truth, answers, np.zeros(3, dtype=int), 1)
    assert float(multi.macro_f1_of(counts.sum(axis=0))) == pytest.approx(0.5)
    assert multi.micro_f1_of(truth, answers) == pytest.approx(0.8)
