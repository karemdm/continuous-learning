from types import SimpleNamespace

import numpy as np
import pytest

from continuous_learning.core.errors_ml import ModelsNotComparable
from continuous_learning.ml.measure import compare_segment as cs
from continuous_learning.ml.segmentation.measure import KeptMatches

UNMATCHED = -1


def card(number, classes=("cat",), threshold=0.5):
    return {
        "number": number,
        "classes": list(classes),
        "family": "f",
        "variant": "v",
        "measure": {"score_threshold": threshold},
    }


def entries(count):
    return {f"i{n:03d}": SimpleNamespace(in_evaluation=True, reference=object()) for n in range(count)}


def kept(count, found, label="cat"):
    """One reference mask per image; ``found(n)`` is the score of its prediction and whether it matched."""
    predictions = []
    for n in range(count):
        score, matched = found(n)
        predictions.append((f"i{n:03d}", score, 0 if matched else UNMATCHED))
    predictions.sort(key=lambda row: -row[1])
    return KeptMatches({f"i{n:03d}": {label: 1} for n in range(count)}, {label: predictions})


def half_and_all(count=40):
    first = kept(count, lambda n: (0.9, True) if n % 2 == 0 else (0.3, False))
    second = kept(count, lambda n: (0.9, True))
    return first, second


def test_the_golden_pair_gives_the_known_difference_and_better():
    first, second = half_and_all()
    result = cs.compare_instances(card(1), card(2), first, second, entries(40), {}, False)
    assert result["primary"] == "mask_map50"
    assert result["a"]["map50"] == pytest.approx(51 / 101, abs=1e-4) and result["b"]["map50"] == 1.0
    assert result["difference"]["value"] == pytest.approx(1 - 51 / 101, abs=1e-4)
    assert result["difference"]["low"] > 0 and result["verdict"] == "better"
    assert result["discordant"] == {"b_only": 20, "a_only": 0, "floor": cs.DISCORDANT_FLOOR}
    assert result["recall"]["difference"]["value"] == 0.5 and not result["blocked"]
    assert result["n"] == {"images": 40, "instances": 40} and result["groups"] == 40
    assert result["classes"][0]["verdict"] == "better" and result["reference_changed"] == 0
    assert (result["iou"], result["only_in"], result["worse_on"]) == (0.5, {"a": [], "b": []}, [])


def test_the_comparison_says_how_many_difficult_masks_both_measures_left_out():
    first, second = half_and_all()
    plain = cs.compare_instances(card(1), card(2), first, second, entries(40), {}, False)
    assert plain["left_out"] == 0
    first = KeptMatches(first.references, first.predictions, {"i000": 1, "i001": 2})
    result = cs.compare_instances(card(1), card(2), first, second, entries(40), {}, False)
    assert result["left_out"] == 3


def test_the_comparison_is_deterministic_and_swapping_the_versions_says_worse():
    first, second = half_and_all()
    one = cs.compare_instances(card(1), card(2), first, second, entries(40), {}, True)
    again = cs.compare_instances(card(1), card(2), first, second, entries(40), {}, True)
    assert one == again
    swapped = cs.compare_instances(card(2), card(1), second, first, entries(40), {}, True)
    assert swapped["verdict"] == "worse" and swapped["worse_on"] == ["cat"]
    assert swapped["difference"]["value"] == pytest.approx(-one["difference"]["value"], abs=1e-4)


def test_the_same_answers_make_no_clear_difference():
    first, _ = half_and_all()
    result = cs.compare_instances(card(1), card(2), first, first, entries(40), {}, True)
    assert result["verdict"] == "no_clear_difference" and result["difference"]["value"] == 0.0


def test_a_verdict_few_masks_support_is_held_back():
    first = kept(400, lambda n: (0.9, n % 80 != 0))
    second = kept(400, lambda n: (0.9, True))
    result = cs.compare_instances(card(1), card(2), first, second, entries(400), {}, True)
    assert result["difference"]["low"] > 0 and result["discordant"]["b_only"] == 5
    assert result["blocked"] and result["verdict"] == "no_clear_difference"


def test_a_class_with_few_masks_gives_not_enough_data_and_no_difference():
    first, second = half_and_all(8)
    result = cs.compare_instances(card(1), card(2), first, second, entries(8), {}, True)
    assert result["verdict"] == "not_enough_data" and "difference" not in result
    assert result["classes"][0]["enough"] is False and result["a"]["map50"] is None


def test_groups_are_resampled_together():
    first, second = half_and_all()
    groups = {f"i{n:03d}": f"g{n // 10}" for n in range(40)}
    result = cs.compare_instances(card(1), card(2), first, second, entries(40), groups, True)
    assert result["groups"] == 4 and result["approximate"] is True


def test_only_the_classes_both_know_are_compared_and_a_changed_reference_is_left_out():
    first, second = half_and_all()
    second.references["i000"]["cat"] = 2  # the reference of that image changed between the measures
    result = cs.compare_instances(card(1, ("cat", "dog")), card(2), first, second, entries(40), {}, True)
    assert result["only_in"] == {"a": ["dog"], "b": []}
    assert result["reference_changed"] == 1 and result["n"]["images"] == 39
    with pytest.raises(ModelsNotComparable) as error:
        cs.compare_instances(card(1, ("dog",)), card(2), first, second, entries(40), {}, True)
    assert error.value.params["reason"] == "no_common_classes"


def test_images_no_longer_kept_to_measure_are_left_out_and_none_in_common_is_refused():
    first, second = half_and_all()
    held = entries(40)
    held["i001"] = None
    assert cs.compare_instances(card(1), card(2), first, second, held, {}, True)["n"]["images"] == 39
    with pytest.raises(ModelsNotComparable) as error:
        cs.compare_instances(card(1), card(2), first, second, {}, {}, True)
    assert error.value.params["reason"] == "no_common_reference"


def test_the_classes_of_a_map_are_put_in_the_classes_both_versions_know():
    codes = np.array([[-1, 0, 1], [2, 1, 0]])
    mapped = cs.shared_codes(codes, ["a", "b", "c"], {"b": 0, "c": 1})
    assert mapped.tolist() == [[-1, -1, 0], [1, 0, -1]]
