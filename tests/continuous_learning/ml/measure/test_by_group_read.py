import numpy as np
import pytest

from continuous_learning.core.errors_ml import GroupsNotAvailable
from continuous_learning.data.media.image_records import ImageRecord
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.ml.measure import by_group as bg
from continuous_learning.ml.measure import by_group_read as reader
from continuous_learning.ml.measure.measure import FLOOR_PER_CLASS, MEASURED, NOT_ENOUGH_DATA
from continuous_learning.ml.segmentation.measure import KeptMatches
from continuous_learning.ml.versions.models import reserve_number, write_card
from continuous_learning.ml.versions.versions import write_answers


def record(image_id, group):
    return ImageRecord(image_id, f"{image_id}.png", (), ".png", "", 1, 64, 48, "2026-01-01T00:00:00Z", group)


def test_a_batch_is_named_by_its_folder_and_a_tag_group_by_the_tags_of_the_image():
    records = {"a": record("a", "C:/Users/someone/photos/night"), "b": record("b", "/data/day/")}
    assert reader.image_keys(bg.BATCH, ["a", "b", "gone"], records, {}) == [["night"], ["day"], [""]]
    tags = {"a": ["Night", "rain"]}
    assert reader.image_keys(bg.TAG, ["a", "b"], records, tags) == [["Night", "rain"], []]


def test_a_classifier_is_measured_only_on_the_images_kept_to_measure_it_answered(tmp_path):
    entries = {
        "r1": LabelEntry("r1", 0, None, None, reference="a"),
        "r2": LabelEntry("r2", 0, None, None, reference="b"),
        "seen": LabelEntry("seen", 1, "a", "human", reference="a", seen=True),
        "plain": LabelEntry("plain", 1, "a", "human"),
        "free": None,
    }
    number = reserve_number(tmp_path)
    write_card(tmp_path, number, {"type": "classification"})
    with pytest.raises(GroupsNotAvailable) as refused:
        reader.answered_images(tmp_path, number, entries, {})
    assert (
        refused.value.code == "groups_not_available" and refused.value.params["reason"] == "answers_not_kept"
    )
    write_answers(tmp_path, number, {name: {"class": "a"} for name in ("r1", "seen", "plain", "free")})
    found = reader.answered_images(tmp_path, number, entries, {"r1": "g1"})
    assert found == [bg.Answered("r1", "a", "a", "g1")]  # r2 was not answered


def kept_masks(count):
    """``count`` images with a small and a large cat each; the large one is found, the small one is not."""
    used = [f"i{n:02d}" for n in range(count)]
    references = {image_id: {"cat": 2} for image_id in used}
    predictions = {
        "cat": [(image_id, 0.9, 1) for image_id in used] + [(image_id, 0.4, -1) for image_id in used[:2]]
    }
    answers = {image_id: {"masks": [{"class": "cat", "score": 0.4, "area": 0.5}]} for image_id in used[:1]}
    areas = {image_id: [("cat", 0.001), ("cat", 0.2)] for image_id in used}
    return used, KeptMatches(references, predictions), answers, areas


def test_the_matches_kept_by_masks_get_the_size_of_their_reference_or_of_their_answer():
    used, kept, answers, areas = kept_masks(3)
    (cat,) = reader.mask_sizes(kept, used, answers, areas)
    assert cat.reference_sizes.tolist() == [[1, 0, 1, 0]] * 3
    assert sorted(cat.prediction_size.tolist()) == [
        2,
        2,
        2,
        2,
        bg.UNKNOWN,
    ]  # i01's false positive has no answer
    (bare,) = reader.mask_sizes(kept, used, answers, None)
    assert bare.reference_sizes[:, bg.UNKNOWN].tolist() == [2, 2, 2]
    assert set(bare.prediction_size.tolist()) == {bg.UNKNOWN}


def test_the_area_of_an_answer_is_found_by_class_and_score():
    answers = {"i": {"masks": [{"class": "cat", "score": 0.5, "area": 0.1}, {"class": "dog", "score": 0.4}]}}
    assert reader.answer_area(answers, "i", "cat", 0.5) == 0.1
    assert reader.answer_area(answers, "i", "cat", 0.4) is None
    assert reader.answer_area(answers, "i", "dog", 0.4) is None  # no area kept
    assert reader.answer_area(answers, "other", "cat", 0.5) is None


def test_masks_are_measured_by_size_and_by_image_from_what_the_version_kept():
    used, kept, answers, areas = kept_masks(FLOOR_PER_CLASS)
    classes = reader.mask_sizes(kept, used, answers, areas)
    images = [bg.MeasuredImage(image_id) for image_id in used]
    rows = bg.group_rows(
        bg.object_parts(None, len(used), untagged=False),
        lambda part: bg.objects_measured(classes, images, part, 100),
        "mask_map50",
    )
    small, medium, large = rows
    assert small["status"] == MEASURED and small["mask_map50"]["value"] == 0.0 and small["much_worse"]
    assert large["mask_map50"]["value"] == 1.0 and medium["n"] == 0
    plain = reader.mask_sizes(kept, used, answers, None)
    keys = [["first"] if n < 4 else [] for n in range(len(used))]
    by_tag = bg.group_rows(
        bg.object_parts(keys, len(used), untagged=True),
        lambda part: bg.objects_measured(plain, images, part, 100),
        "mask_map50",
    )
    assert [(row["group"], row["status"], row["n"]) for row in by_tag] == [
        ("first", NOT_ENOUGH_DATA, 8),
        (None, MEASURED, 12),
    ]
    assert np.isclose(by_tag[1]["mask_map50"]["value"], 0.505)
