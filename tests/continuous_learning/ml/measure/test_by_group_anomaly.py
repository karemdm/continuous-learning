from types import SimpleNamespace

import pytest

from continuous_learning.core.errors_ml import GroupsNotAvailable
from continuous_learning.ml.anomaly.anomaly import FLOOR_PER_SIDE
from continuous_learning.ml.anomaly.compare_anomaly import write_reference_scores
from continuous_learning.ml.measure import by_group_anomaly as ba
from continuous_learning.ml.measure.by_group import group_rows, image_parts
from continuous_learning.ml.measure.measure import MEASURED, NO_REFERENCE, NOT_ENOUGH_DATA
from continuous_learning.ml.versions.models import reserve_number, write_card

RESAMPLES = 200


def scored(count, swapped=False, prefix="i"):
    """``count`` Normal and ``count`` defect images, each its own part; swapped scores rank them backwards."""
    found = []
    for n in range(count):
        low, high = 0.1 + n / 1000, 0.9 - n / 1000
        normal, defect = (high, low) if swapped else (low, high)
        found.append(ba.Scored(f"{prefix}n{n:02d}", normal, False, f"{prefix}n{n:02d}"))
        found.append(ba.Scored(f"{prefix}d{n:02d}", defect, True, f"{prefix}d{n:02d}"))
    return found


def entry(reference, in_evaluation=True):
    return SimpleNamespace(reference=reference, in_evaluation=in_evaluation)


def test_the_scored_images_are_the_ones_kept_to_measure_the_version_scored(tmp_path):
    number = reserve_number(tmp_path)
    write_card(tmp_path, number, {"type": "anomaly"})
    kept = {
        "a": entry("normal"),
        "b": entry("crack"),
        "c": entry("crack", False),
        "d": None,
        "e": entry("normal"),
    }
    with pytest.raises(GroupsNotAvailable):
        ba.scored_images(tmp_path, number, kept, "normal", {})
    write_reference_scores(tmp_path, number, {"a": 0.1, "b": 0.8, "c": 0.9})
    found = ba.scored_images(tmp_path, number, kept, "normal", {"a": "part1"})
    assert found == [ba.Scored("a", 0.1, False, "part1"), ba.Scored("b", 0.8, True, "b")]


def test_a_group_gives_the_image_auroc_of_the_whole_measure_and_its_floor_per_side():
    images = scored(FLOOR_PER_SIDE)
    found = ba.anomaly_measured(images, range(len(images)), RESAMPLES)
    assert found.status == MEASURED and found.n == found.images == 2 * FLOOR_PER_SIDE
    assert found.value is not None and found.value["value"] == 1.0
    few = ba.anomaly_measured(images, range(2 * FLOOR_PER_SIDE - 2), RESAMPLES)
    assert few.status == NOT_ENOUGH_DATA and few.value is None and few.one_side is False
    normals_only = ba.anomaly_measured(images, range(0, len(images), 2), RESAMPLES)
    assert (
        normals_only.status == NOT_ENOUGH_DATA and normals_only.one_side is True
    )  # no size gives it an AUROC
    assert found.one_side is False
    assert ba.anomaly_measured(images, [], RESAMPLES).status == NO_REFERENCE


def test_a_group_of_one_defect_type_is_ranked_against_every_normal_image():
    images = scored(FLOOR_PER_SIDE)
    defects = [position for position, image in enumerate(images) if image.abnormal]
    found = ba.anomaly_measured(images, defects, RESAMPLES)
    assert found.status == MEASURED and found.vs_normal and not found.one_side
    assert found.n == found.images == FLOOR_PER_SIDE
    assert found.value is not None and found.value["value"] == 1.0
    few = ba.anomaly_measured(images, defects[: FLOOR_PER_SIDE - 1], RESAMPLES)
    assert few.status == NOT_ENOUGH_DATA and few.vs_normal and not few.one_side
    normals = [position for position, image in enumerate(images) if not image.abnormal]
    assert ba.ranked(images, defects[:2]) == [*defects[:2], *normals]
    assert ba.ranked(images, normals) == normals
    assert ba.defects_only(images, defects) and not ba.defects_only(images, normals + defects[:1])


def test_a_group_ranked_backwards_is_much_worse_than_the_rest():
    images = scored(12, prefix="g") + scored(12, swapped=True, prefix="b")
    keys = [["good"]] * 24 + [["glare"]] * 24
    rows = group_rows(
        image_parts(keys, untagged=False),
        lambda chosen: ba.anomaly_measured(images, chosen, RESAMPLES),
        "auroc",
        lambda chosen: ba.anomaly_wrong(images, 0.5, chosen),
    )
    glare, good = rows
    assert glare["much_worse"] and glare["auroc"]["value"] == 0.0 and glare["rest"]["value"] == 1.0
    assert glare["errors"] == 24 and not good["much_worse"]


def test_an_image_is_wrong_on_the_wrong_side_of_the_threshold():
    images = [
        ba.Scored("a", 0.2, False, "a"),
        ba.Scored("b", 0.7, False, "b"),
        ba.Scored("c", 0.5, True, "c"),
        ba.Scored("d", 0.9, True, "d"),
    ]
    assert ba.anomaly_wrong(images, 0.5, range(4)) == ["b", "c"]  # at the threshold is not above it
    assert ba.anomaly_wrong(images, 0.5, [0, 3]) == []
    assert ba.anomaly_wrong(images, None, range(4)) == []


def test_the_threshold_comes_from_the_levels_of_the_card():
    assert ba.anomaly_threshold({"levels": {"threshold": 0.35}}) == 0.35
    assert ba.anomaly_threshold({"levels": {"threshold": None}}) is None
    assert ba.anomaly_threshold({}) is None
