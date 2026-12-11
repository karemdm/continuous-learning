import json

import numpy as np
import pytest

from continuous_learning.core.errors_ml import ModelsNotComparable
from continuous_learning.core.errors_projects import DamagedFile
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.ml.anomaly import compare_anomaly as cmp
from continuous_learning.ml.measure.compare import BETTER, NO_CLEAR_DIFFERENCE, NOT_ENOUGH_DATA, WORSE
from continuous_learning.ml.versions.models import reserve_number, version_dir, write_card

NORMAL = "c001"
DEFECT = "c002"
TYPE = "anomaly"


def reference(normal, defect):
    """Images kept to measure: ``normal`` Normal and ``defect`` defect ones, a labelled one and a free one."""
    truth = {f"n{index:03d}": NORMAL for index in range(normal)}
    truth.update({f"d{index:03d}": DEFECT for index in range(defect)})
    entries = {image: LabelEntry(image, 0, None, None, reference=name) for image, name in truth.items()}
    entries["labelled"] = LabelEntry("labelled", 1, NORMAL, "human", reference=NORMAL, seen=True)
    entries["free"] = None
    return truth, entries


def scores_with(truth, overlap, seed):
    """Scores where the defect images are above the Normal ones, mixed by ``overlap``."""
    rng = np.random.default_rng(seed)
    return {
        image: float(rng.normal(1.0 if name == DEFECT else 0.0, overlap)) for image, name in truth.items()
    }


def version(project, scores, examples=None):
    number = reserve_number(project)
    write_card(project, number, {"type": TYPE, "family": "ano-anomalydino", "variant": "vits14"}, examples)
    if scores is not None:
        cmp.write_reference_scores(project, number, scores)
    return number


def test_a_clearly_better_version_is_better_and_the_other_way_round_worse(tmp_path):
    truth, entries = reference(40, 20)
    weak, strong = (
        version(tmp_path, scores_with(truth, 2.0, 1)),
        version(tmp_path, scores_with(truth, 0.2, 2)),
    )
    result = cmp.compare_anomaly(tmp_path, TYPE, weak, strong, entries, {}, NORMAL, {})
    assert result["verdict"] == BETTER and result["primary"] == "auroc"
    assert result["n"] == 60 and result["groups"] == 60 and result["blocked"] is False
    assert result["difference"]["low"] > 0 and result["b"]["auroc"] > result["a"]["auroc"]
    assert result["a"]["family"] == "ano-anomalydino" and result["a"]["variant"] == "vits14"
    assert result["sides"] == [
        {"side": "normal", "n": 40, "groups": 40},
        {"side": "abnormal", "n": 20, "groups": 20},
    ]
    assert result["classes"] == [{"class": NORMAL, "n": 40}, {"class": DEFECT, "n": 20}]
    assert cmp.compare_anomaly(tmp_path, TYPE, strong, weak, entries, {}, NORMAL, {})["verdict"] == WORSE


def test_the_same_scores_make_no_clear_difference_and_groups_are_resampled_together(tmp_path):
    truth, entries = reference(20, 12)
    scores = scores_with(truth, 0.8, 3)
    a, b = version(tmp_path, scores), version(tmp_path, scores)
    groups = {image: image[:3] for image in truth}  # groups of up to ten images
    result = cmp.compare_anomaly(tmp_path, TYPE, a, b, entries, groups, NORMAL, {})
    assert result["verdict"] == NO_CLEAR_DIFFERENCE and result["difference"]["value"] == 0.0
    assert result["groups"] == 4


def test_images_nearly_the_same_as_an_example_of_either_version_are_left_out_of_both(tmp_path):
    truth, entries = reference(20, 12)
    a = version(tmp_path, scores_with(truth, 0.5, 1), examples=["bank1"])
    b = version(tmp_path, scores_with(truth, 0.5, 2), examples=["bank1", "bank2"])
    near = {"bank1": "g1", "n000": "g1", "bank2": "g2", "d000": "g2", "d001": "g2"}
    result = cmp.compare_anomaly(tmp_path, TYPE, a, b, entries, {}, NORMAL, near)
    assert result["similar_to_example"] == 3 and result["n"] == 32 - 3
    assert [(side["side"], side["n"]) for side in result["sides"]] == [("normal", 19), ("abnormal", 10)]


def test_a_side_below_the_floor_gives_not_enough_data(tmp_path):
    truth, entries = reference(30, cmp.FLOOR_PER_SIDE - 1)
    a, b = version(tmp_path, scores_with(truth, 2.0, 1)), version(tmp_path, scores_with(truth, 0.1, 2))
    result = cmp.compare_anomaly(tmp_path, TYPE, a, b, entries, {}, NORMAL, {})
    assert result["verdict"] == NOT_ENOUGH_DATA and "difference" not in result
    assert result["sides"][1]["n"] == cmp.FLOOR_PER_SIDE - 1


def test_only_images_still_kept_to_measure_and_scored_by_both_count(tmp_path):
    truth, entries = reference(12, 12)
    first = scores_with(truth, 0.5, 1)
    second = {image: value for image, value in scores_with(truth, 0.5, 2).items() if image != "n000"}
    first["labelled"] = second["labelled"] = 0.0
    a, b = version(tmp_path, first), version(tmp_path, second)
    result = cmp.compare_anomaly(tmp_path, TYPE, a, b, entries, {}, NORMAL, {})
    assert result["n"] == 23


def test_versions_without_scores_or_common_images_cannot_be_compared(tmp_path):
    truth, entries = reference(12, 12)
    kept, old = version(tmp_path, scores_with(truth, 0.5, 1)), version(tmp_path, None)
    with pytest.raises(ModelsNotComparable) as raised:
        cmp.compare_anomaly(tmp_path, TYPE, old, kept, entries, {}, NORMAL, {})
    assert raised.value.params["reason"] == "answers_not_kept"
    other = version(tmp_path, {"elsewhere": 0.3})
    with pytest.raises(ModelsNotComparable) as raised:
        cmp.compare_anomaly(tmp_path, TYPE, kept, other, entries, {}, NORMAL, {})
    assert raised.value.params["reason"] == "no_common_reference"


def test_paired_difference_is_zero_for_equal_scores_and_positive_for_a_better_ranking():
    abnormal = [False] * 15 + [True] * 15
    groups = [str(index) for index in range(30)]
    good = [0.0] * 15 + [1.0] * 15
    mixed = [float(index % 2) for index in range(30)]
    assert cmp.paired_auroc_difference(good, good, abnormal, groups, resamples=50) == (0.0, 0.0, 0.0)
    value, low, high = cmp.paired_auroc_difference(mixed, good, abnormal, groups, resamples=200)
    assert value == pytest.approx(1.0 - 120 / 225) and 0 < low <= value <= high


def test_reference_scores_round_trip_and_a_damaged_file_is_refused(tmp_path):
    number = version(tmp_path, {"a": 0.25})
    assert cmp.read_reference_scores(tmp_path, number) == {"a": 0.25}
    assert cmp.read_reference_scores(tmp_path, version(tmp_path, None)) is None
    path = version_dir(tmp_path, number) / cmp.REFERENCE_SCORES_FILE
    path.write_text(json.dumps({"format_version": 1, "scores": {"a": "high"}}), encoding="utf-8")
    with pytest.raises(DamagedFile):
        cmp.read_reference_scores(tmp_path, number)


def test_a_side_with_no_image_has_no_auroc():
    assert cmp.side_of({"number": 3}, [0.1, 0.2], [False, False])["auroc"] is None
