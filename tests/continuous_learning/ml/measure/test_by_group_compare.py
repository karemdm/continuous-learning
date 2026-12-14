from functools import partial
from types import SimpleNamespace

import pytest

from continuous_learning.core.errors_ml import GroupsNotAvailable
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.ml.measure import by_group_compare as bc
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
