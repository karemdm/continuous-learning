import pytest

from continuous_learning.data.video_segments import FramePlace, segment_videos
from continuous_learning.ml.core.split import group_members, main_class, split_support
from continuous_learning.projects.image_records import gap_sides, is_gap_group


def support_of(per_class):
    return {f"{name}{n:02d}": name for name, count in per_class.items() for n in range(count)}


def test_each_class_sends_about_its_share_to_validation_and_keeps_training_images():
    support = support_of({"a": 10, "b": 5, "c": 2})
    split = split_support(support, {}, 0.2, seed=3)
    validation = [support[image] for image in split.validation]
    assert validation.count("a") == 2 and validation.count("b") == 1 and validation.count("c") == 1
    assert set(split.train) | set(split.validation) == set(support)
    assert not set(split.train) & set(split.validation)
    assert split_support(support, {}, 0.2, seed=3) == split
    assert split_support(support, {}, 0.2, seed=4).validation != split.validation


def test_a_near_duplicate_group_never_straddles_the_split():
    support = support_of({"a": 12, "b": 12})
    groups = {f"a{n:02d}": "ga" for n in range(6)} | {f"b{n:02d}": f"gb{n // 3}" for n in range(12)}
    for seed in range(10):
        split = split_support(support, groups, 0.3, seed)
        for group in {*groups.values()}:
            members = {image for image, found in groups.items() if found == group}
            assert members <= set(split.train) or members <= set(split.validation)


def test_a_class_with_a_single_group_stays_in_training_and_the_card_counts_the_sides():
    support = support_of({"a": 4, "b": 6})
    groups = {f"a{n:02d}": "only" for n in range(4)}
    split = split_support(support, groups, 0.25, seed=0)
    assert all(support[image] == "b" for image in split.validation)
    described = split.describe(support, groups)
    assert described["per_class"]["a"] == {"train": 4, "validation": 0}
    assert described["per_class"]["b"]["validation"] >= 1 and described["groups"]["train"] >= 2
    assert (described["seed"], described["share"], described["train"] + described["validation"]) == (
        0,
        0.25,
        10,
    )


def test_a_mixed_group_counts_for_its_most_frequent_class():
    support = {"x1": "b", "x2": "a", "x3": "a", "y": "b"}
    members = group_members(support, {"x1": "g", "x2": "g", "x3": "g"})
    assert members == {"g": ["x1", "x2", "x3"], "y": ["y"]}
    assert (
        main_class(members["g"], support) == "a" and main_class(["x1", "x2"], {"x1": "b", "x2": "a"}) == "a"
    )
    with pytest.raises(ValueError):
        split_support(support, {}, 1.0, 0)


def test_a_mixed_group_goes_to_validation_only_when_every_class_in_it_keeps_a_training_image():
    support = {"i00": "b", "i01": "a", "i02": "a", "i03": "c", "i04": "b"}
    groups = {"i01": "g", "i03": "g"}  # the group holds a and the only c
    for seed in range(8):
        found = split_support(support, groups, 0.3, seed)
        assert {support[image_id] for image_id in found.train} == {"a", "b", "c"}


def test_a_gap_of_a_video_never_validates_and_does_not_train_next_to_a_segment_that_does():
    support = {f"f{n:02}": "ab"[n // 10] for n in range(20)}
    groups = segment_videos({image_id: FramePlace("video:v", int(image_id[1:]), 0.0) for image_id in support})
    gaps = {image_id for image_id, group in groups.items() if is_gap_group(group)}
    for seed in range(10):
        split = split_support(support, groups, 0.2, seed)
        validating = {groups[image_id] for image_id in split.validation}
        assert split.validation and not gaps & set(split.validation)
        for image_id in gaps:
            assert (image_id in split.train) != any(
                side in validating for side in gap_sides(groups[image_id])
            )
        assert {support[image_id] for image_id in split.train} == {"a", "b"}
