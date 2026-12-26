from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest

from continuous_learning.core.errors_ml import GroupsNotAvailable
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.ml.detection.box_matching import Detection, ImageBoxes, Reference, match_dataset
from continuous_learning.ml.measure import by_group_compare as bc
from continuous_learning.ml.measure.by_group import (
    Answered,
    MeasuredImage,
    ObjectPart,
    class_measured,
    compare_rows,
)
from continuous_learning.ml.measure.by_group_anomaly import Scored
from continuous_learning.ml.measure.by_group_read import box_sizes
from continuous_learning.ml.measure.measure import FLOOR_PER_CLASS, MEASURED
from continuous_learning.ml.versions.models import reserve_number, write_card
from continuous_learning.ml.versions.versions import write_answers


def stored(tmp_path, answers):
    """A classifier version kept with ``answers`` (image id to class)."""
    number = reserve_number(tmp_path)
    write_card(tmp_path, number, {"type": "classification"})
    write_answers(tmp_path, number, {image_id: {"class": name} for image_id, name in answers.items()})
    return number


def keys_of(night, ids):
    """The tag of each image: ``Night`` when it is in ``night``."""
    return [["Night"] if image_id in night else [] for image_id in ids]


def labels_in(tmp_path):
    return SimpleNamespace(projects=SimpleNamespace(path_of=lambda _: tmp_path))


def test_two_classifiers_are_compared_only_on_the_images_both_answered(tmp_path):
    truth = {f"{name}{n:02d}": name for name in ("a", "b") for n in range(2 * FLOOR_PER_CLASS + 2)}
    kept = {image_id: LabelEntry(image_id, 0, None, None, reference=name) for image_id, name in truth.items()}
    night = {image_id for image_id in truth if int(image_id[1:]) % 2}
    flipped = {
        image_id: ("b" if name == "a" else "a") if image_id in night else name
        for image_id, name in truth.items()
    }
    first = stored(tmp_path, flipped)
    second = stored(tmp_path, {image_id: name for image_id, name in truth.items() if image_id != "a00"})
    keys = partial(keys_of, night)
    count, rows = bc.classification_compare(labels_in(tmp_path), keys, "p", (first, second), kept, {}, True)
    assert count == len(truth) - 1  # a00 was answered by A only
    tagged, untagged = rows
    assert tagged["group"] == "Night" and tagged["status"] == MEASURED and tagged["change"] == "better"
    assert tagged["a"]["value"] == 0.0 and tagged["b"]["value"] == 1.0
    assert untagged["group"] is None and untagged["n"] == len(truth) - len(night) - 1
    assert untagged["change"] == "no_clear_difference"
    _, back = bc.classification_compare(labels_in(tmp_path), keys, "p", (second, first), kept, {}, True)
    assert back[0]["change"] == "worse"


def test_nothing_answered_by_both_gives_no_group(tmp_path):
    kept = {
        "x": LabelEntry("x", 0, None, None, reference="a"),
        "y": LabelEntry("y", 0, None, None, reference="a"),
    }
    pair = (stored(tmp_path, {"x": "a"}), stored(tmp_path, {"y": "a"}))
    keys = partial(keys_of, set())
    assert bc.classification_compare(labels_in(tmp_path), keys, "p", pair, kept, {}, True) == (0, [])


def test_a_version_without_answers_cannot_be_compared(tmp_path):
    number = reserve_number(tmp_path)
    write_card(tmp_path, number, {"type": "classification"})
    other = stored(tmp_path, {"x": "a"})
    with pytest.raises(GroupsNotAvailable):
        bc.classification_compare(labels_in(tmp_path), list, "p", (number, other), {}, {}, True)


def fixed(count, a_wrong, b_wrong):
    """``count`` images of each of two classes: A misses the first ``a_wrong``, B the first ``b_wrong``."""
    first, second = [], []
    for name, other in (("a", "b"), ("b", "a")):
        for n in range(count):
            first.append(Answered(f"{name}{n:02d}", name, other if n < a_wrong else name))
            second.append(Answered(f"{name}{n:02d}", name, other if n < b_wrong else name))
    return first, second


def test_a_group_is_judged_by_the_paired_difference_although_the_two_intervals_overlap():
    first, second = fixed(20, 5, 1)  # A 75%, B 95%: B fixes 8 of the 10 errors of A
    rows = compare_rows(
        [("Night", list(range(40)), [])],
        partial(class_measured, first),
        partial(class_measured, second),
        partial(bc.class_difference, first, second),
    )
    row = rows[0]
    assert row["b"]["low"] < row["a"]["high"]  # the two intervals overlap, kept for reading
    assert row["change"] == "better" and row["blocked"] is False
    assert row["difference"]["low"] > 0 and row["discordant"]["b_only"] == 8
    back = bc.class_difference(second, first, list(range(40)))
    assert back["change"] == "worse" and back["difference"]["high"] < 0


def test_a_paired_gain_on_too_few_discordant_images_is_held_back():
    first, second = fixed(20, 3, 0)
    chosen = [position for position in range(40) if position != 22]  # B fixes 5 images of the group
    found = bc.class_difference(first, second, chosen)
    assert found["discordant"]["b_only"] == 5 and found["difference"]["low"] > 0
    assert found["change"] == "no_clear_difference" and found["blocked"] is True


def test_a_group_of_one_class_is_judged_by_the_difference_of_its_recall():
    first, second = fixed(20, 10, 0)
    found = bc.class_difference(first, second, list(range(20)))  # the images of class a only
    assert found["difference"]["value"] == 0.5 and found["change"] == "better"


def test_two_versions_of_the_anomaly_type_are_judged_by_the_paired_auroc_difference():
    first = [Scored(f"i{n:02d}", float(n % 7), n >= 20, f"i{n:02d}") for n in range(40)]
    second = [
        Scored(image.image_id, float(image.abnormal) + n / 100, image.abnormal, image.part)
        for n, image in enumerate(first)
    ]
    found = bc.anomaly_difference(first, second, list(range(40)))
    assert found["change"] == "better" and found["difference"]["low"] > 0
    assert bc.anomaly_difference(first, first, list(range(40)))["change"] == "no_clear_difference"
    defects = bc.anomaly_difference(first, second, list(range(20, 40)))  # ranked against every Normal image
    assert defects["change"] == "better" and defects["difference"]["value"] is not None


def cats(count, found):
    """``count`` images with one cat each, found or missed."""
    box = [0.3, 0.3, 0.5, 0.5]
    predictions = (lambda: [Detection("cat", box, 0.9)]) if found else list
    return [ImageBoxes(f"i{n:02d}", [Reference("cat", box)], predictions(), None, True) for n in range(count)]


def test_two_versions_of_boxes_are_judged_by_the_paired_map50_difference():
    sides = [cats(FLOOR_PER_CLASS + 10, found) for found in (False, True)]
    classes = tuple(box_sizes(images, match_dataset(images, (0.5,))) for images in sides)
    images = [MeasuredImage(image.image_id) for image in sides[0]]
    part = ObjectPart(np.ones(len(images), dtype=bool))
    found = bc.objects_difference(classes, images, part)
    assert found["difference"]["value"] == 1.0 and found["change"] == "better"
