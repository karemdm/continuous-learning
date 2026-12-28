import numpy as np
import pytest

from continuous_learning.core.errors_ml import ModelsNotComparable
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.ml.measure import compare as cmp
from continuous_learning.ml.versions.models import reserve_number, write_card
from continuous_learning.ml.versions.versions import write_answers

CLASSES = ("a", "b", "c")


def reference(count_per_class):
    truth = {f"i{name}{n:02d}": name for name in CLASSES for n in range(count_per_class)}
    entries = {image: LabelEntry(image, 0, None, None, reference=name) for image, name in truth.items()}
    entries["labelled"] = LabelEntry("labelled", 1, "a", "human", reference="a", seen=True)
    entries["free"] = None
    return truth, entries


def version(project, answers, family="cls-memory-dinov2", examples=None):
    number = reserve_number(project)
    write_card(project, number, {"type": "classification", "family": family}, examples)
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
    assert result["groups"] == 3 and result["same_answers"] is True
    other = version(tmp_path, wrong(truth, 0.2, 4))
    differ = cmp.compare_versions(tmp_path, "classification", a, other, entries, groups)
    assert differ["same_answers"] is False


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


def test_exact_mcnemar_matches_hand_computed_values():
    assert cmp.mcnemar_exact(0, 0) == 1.0
    assert cmp.mcnemar_exact(6, 0) == pytest.approx(0.03125)
    assert cmp.mcnemar_exact(5, 0) == pytest.approx(0.0625)
    assert cmp.mcnemar_exact(3, 3) == 1.0
    assert cmp.mcnemar_exact(2, 8) == pytest.approx(2 * 56 / 1024)
    assert cmp.mcnemar_exact(8, 2) == cmp.mcnemar_exact(2, 8)
    assert cmp.mcnemar_exact(3, 11) == pytest.approx(2 * 470 / 2**14)  # 0.0574: not below 0.05


def test_exact_mcnemar_holds_for_more_discordant_images_than_a_float_power_of_two_allows():
    assert cmp.mcnemar_exact(600, 600) == 1.0
    assert 0.001 < cmp.mcnemar_exact(600, 500) < 0.01  # z = 100 / sqrt(1,100) = 3.0
    assert cmp.mcnemar_exact(3000, 10) == pytest.approx(0.0, abs=1e-300)


def test_discordant_images_are_counted_against_the_reference():
    found = cmp.discordant_pairs(
        ["a", "a", "b", "b", "c"], ["a", "x", "x", "b", "c"], ["a", "a", "b", "x", "c"]
    )
    assert (found["b_only"], found["a_only"]) == (2, 1)
    assert found["p_value"] == pytest.approx(1.0) and found["floor"] == cmp.DISCORDANT_FLOOR


def test_a_comparison_carries_the_confirmation_and_few_discordant_images_hold_the_verdict_back(tmp_path):
    truth, entries = reference(30)
    weak, strong = version(tmp_path, wrong(truth, 0.5, 1)), version(tmp_path, wrong(truth, 0.02, 2))
    result = cmp.compare_versions(tmp_path, "classification", weak, strong, entries, {})
    assert result["blocked"] is False and result["discordant"]["b_only"] >= cmp.DISCORDANT_FLOOR
    assert result["discordant"]["p_value"] < 0.001
    assert cmp.guarded(cmp.BETTER, {"b_only": 5, "a_only": 0}) == (cmp.NO_CLEAR_DIFFERENCE, True)
    assert cmp.guarded(cmp.WORSE, {"b_only": 0, "a_only": 5}) == (cmp.NO_CLEAR_DIFFERENCE, True)
    assert cmp.guarded(cmp.WORSE, {"b_only": 0, "a_only": 6}) == (cmp.WORSE, False)


def test_images_nearly_the_same_as_an_example_of_either_version_are_left_out_of_both(tmp_path):
    truth, entries = reference(12)
    a = version(tmp_path, truth, examples=["ea"])
    b = version(tmp_path, wrong(truth, 0.2, 3), examples=["ea", "eb"])
    groups = {"ea": "ga", "ia00": "ga", "eb": "gb", "ib00": "gb", "ib01": "gb", "ic00": "gc", "ic01": "gc"}
    result = cmp.compare_versions(tmp_path, "classification", a, b, entries, groups)
    # ia00 is near an example of A and B, ib00 and ib01 near the new example of B: out for both versions
    assert result["similar_to_example"] == 3 and result["n"] == 36 - 3 and result["groups"] == 33 - 1
    assert {item["class"]: item["n"] for item in result["classes"]} == {"a": 11, "b": 10, "c": 12}
    old = version(tmp_path, truth)  # a version made before its examples were kept adds none
    earlier = cmp.compare_versions(tmp_path, "classification", old, a, entries, groups)
    assert earlier["similar_to_example"] == 1
