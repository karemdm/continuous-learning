"""Tests of the draw of the labelled images kept to measure."""

from continuous_learning.labeling.classes.reserve import (
    NO_CLASS,
    SHARE_MAX,
    SHARE_MIN,
    choose_reserved,
    default_seed,
    fill_whole,
    share_count,
    whole_videos,
)


def test_a_class_gives_its_share_but_never_all_its_images():
    assert [share_count(size, 20) for size in (0, 1, 2, 5, 10, 100)] == [0, 0, 1, 1, 2, 20]
    assert share_count(2, SHARE_MAX) == 1 and share_count(3, SHARE_MIN) == 1 and share_count(4, 90) == 3


def test_the_draw_is_stratified_by_class():
    items = [(f"a{n}", "A") for n in range(10)] + [(f"b{n}", "B") for n in range(4)] + [("c0", "C")]
    chosen = choose_reserved(items, 50, seed=3)
    assert sum(1 for item in chosen if item.startswith("a")) == 5
    assert sum(1 for item in chosen if item.startswith("b")) == 2
    assert not any(item.startswith("c") for item in chosen)  # a class of one image keeps it to teach


def test_the_draw_does_not_depend_on_the_order_and_changes_with_the_seed():
    items = [(f"a{n}", "A") for n in range(20)]
    first = choose_reserved(items, 30, seed=1)
    assert choose_reserved(list(reversed(items)), 30, seed=1) == first
    assert choose_reserved(items, 30, seed=2) != first
    assert first == sorted(first) and len(first) == 6


def test_images_without_a_class_are_drawn_together():
    items = [(f"x{n}", NO_CLASS) for n in range(4)]
    assert len(choose_reserved(items, 50, seed=0)) == 2


def test_the_seed_of_a_project_is_stable_and_differs_between_projects():
    assert default_seed("p0001") == default_seed("p0001") != default_seed("p0002")
    assert 0 <= default_seed("p0001") < 2**32


def test_near_duplicate_groups_are_reserved_whole():
    items = [(f"a{n:02}", "A") for n in range(30)]
    groups = {f"a{n:02}": f"g{n // 3}" for n in range(30)}
    chosen = choose_reserved(items, 20, seed=4, groups=groups)
    touched = {groups[i] for i in chosen}
    assert len(chosen) == 6 and len(touched) == 2
    assert sorted(chosen) == sorted(i for i in groups if groups[i] in touched)
    assert choose_reserved(list(reversed(items)), 20, seed=4, groups=groups) == chosen


def test_only_the_smallest_group_that_does_not_fit_is_split():
    chunks = [["a", "b", "c"], ["d"], ["e", "f"], ["g", "h", "i", "j"]]
    assert fill_whole(chunks, 5) == ["a", "b", "c", "d", "e"]
    assert fill_whole([["a", "b", "c"], ["d", "e", "f", "g"], ["h", "i"]], 4) == ["a", "b", "c", "h"]
    assert fill_whole([["a"], ["b"]], 0) == []


def test_the_frames_of_a_video_are_never_split_between_measure_and_examples():
    items = [(f"v{video}f{frame:02}", "A") for video in range(3) for frame in range(10)]
    groups = {image_id: f"video:{image_id[:2]}" for image_id, _ in items}
    chosen = choose_reserved(items, 20, seed=1, groups=groups)
    drawn = {groups[image_id] for image_id in chosen}
    assert chosen and all(sum(1 for item in chosen if groups[item] == video) == 10 for video in drawn)


def test_a_video_partly_drawn_is_completed_unless_a_class_would_lose_every_example():
    classes = {"a1": "A", "a2": "A", "b1": "B", "b2": "B", "c1": "C"}
    groups = {"a1": "video:x", "b1": "video:x", "a2": "video:y", "b2": "video:y", "c1": "video:y"}
    assert whole_videos(["a1"], classes, groups) == {"a1", "b1"}
    assert whole_videos(["a2"], classes, groups) == set()  # c1 is the only image of C
    assert whole_videos(["a1", "a2"], {**classes, "x": "A"}, {**groups, "a2": "near"}) == {"a1", "a2", "b1"}
