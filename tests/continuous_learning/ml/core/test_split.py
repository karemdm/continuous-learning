import pytest

from continuous_learning.data.export.split import SplitImage
from continuous_learning.data.video_segments import FramePlace, segment_videos
from continuous_learning.ml.core.split import keep_each_class, one_class, split_support
from continuous_learning.projects.image_records import gap_sides, is_gap_group


def support_of(per_class):
    return {f"{name}{n:02d}": name for name, count in per_class.items() for n in range(count)}


def test_each_class_sends_about_its_share_to_validation_and_keeps_training_images():
    support = support_of({"a": 10, "b": 5, "c": 3})
    split = split_support(one_class(support), {}, 0.2, seed=3)
    validation = [support[image] for image in split.validation]
    assert validation.count("a") == 2 and validation.count("b") == 1 and validation.count("c") == 1
    assert set(split.train) | set(split.validation) == set(support)
    assert not set(split.train) & set(split.validation)
    assert split_support(one_class(support), {}, 0.2, seed=3) == split
    assert split_support(one_class(support), {}, 0.2, seed=4).validation != split.validation


def test_a_near_duplicate_group_never_straddles_the_split():
    support = support_of({"a": 12, "b": 12})
    groups = {f"a{n:02d}": "ga" for n in range(6)} | {f"b{n:02d}": f"gb{n // 3}" for n in range(12)}
    for seed in range(10):
        split = split_support(one_class(support), groups, 0.3, seed)
        for group in {*groups.values()}:
            members = {image for image, found in groups.items() if found == group}
            assert members <= set(split.train) or members <= set(split.validation)


def test_a_class_with_a_single_group_stays_in_training_and_the_card_counts_the_sides():
    support = support_of({"a": 4, "b": 6})
    groups = {f"a{n:02d}": "only" for n in range(4)}
    split = split_support(one_class(support), groups, 0.25, seed=0)
    assert all(support[image] == "b" for image in split.validation)
    described = split.describe(one_class(support), groups)
    assert described["per_class"]["a"] == {"train": 4, "validation": 0}
    assert described["per_class"]["b"]["validation"] >= 1 and described["groups"]["train"] >= 2
    assert (described["seed"], described["share"], described["train"] + described["validation"]) == (
        0,
        0.25,
        10,
    )
    with pytest.raises(ValueError):
        split_support(one_class(support), {}, 1.0, 0)


def test_a_large_group_goes_to_validation_only_when_the_validation_still_wants_that_many_images():
    support = {f"v{i}": ("a",) for i in range(50)} | {f"p{i}": ("a",) for i in range(10)}
    support |= {f"q{i}": ("b",) for i in range(30)}
    groups = {f"v{i}": "video:1" for i in range(50)}
    for seed in range(6):
        split = split_support(support, groups, 0.2, seed)
        assert sum(support[image] == ("a",) for image in split.validation) <= 12
        assert {f"v{i}" for i in range(50)} <= set(split.train)


def test_every_class_of_an_image_counts_so_a_secondary_class_keeps_a_training_image():
    held = {f"p{n:02d}": ("person",) for n in range(20)}
    held |= {f"c{n}": ("cup", "person") for n in range(2)} | {"c2": ("cup", "person", "dog")}
    for seed in range(20):
        split = split_support(held, {}, 0.2, seed)
        assert {name for image in split.train for name in held[image]} == {"cup", "dog", "person"}
        assert split.describe(held, {})["per_class"]["cup"]["train"] >= 1


def test_a_group_goes_back_to_training_when_the_validation_holds_every_image_of_a_class():
    items = [
        SplitImage("i1", ("a", "c"), "i1", "g"),
        SplitImage("i2", ("a",), "i2"),
        SplitImage("i3", ("c",), "i3"),
    ]
    left = keep_each_class(items, {"i1", "i3"}, {"i2"}, {"i1": "g"})
    assert left == {"i3"}


def test_a_gap_of_a_video_never_validates_and_does_not_train_next_to_a_segment_that_does():
    support = {f"f{n:02}": "ab"[n // 10] for n in range(20)}
    groups = segment_videos({image_id: FramePlace("video:v", int(image_id[1:]), 0.0) for image_id in support})
    gaps = {image_id for image_id, group in groups.items() if is_gap_group(group)}
    for seed in range(10):
        split = split_support(one_class(support), groups, 0.2, seed)
        validating = {groups[image_id] for image_id in split.validation}
        assert split.validation and not gaps & set(split.validation)
        for image_id in gaps:
            assert (image_id in split.train) != any(
                side in validating for side in gap_sides(groups[image_id])
            )
        assert {support[image_id] for image_id in split.train} == {"a", "b"}
