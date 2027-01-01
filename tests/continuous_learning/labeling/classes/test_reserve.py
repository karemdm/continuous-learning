"""Tests of the draw of the labelled images kept to measure."""

from continuous_learning.data.video_segments import FramePlace, segment_videos
from continuous_learning.labeling.classes.reserve import (
    NO_CLASS,
    SHARE_MAX,
    SHARE_MIN,
    choose_reserved,
    default_seed,
    draw_order,
    fill_whole,
    share_count,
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


def test_a_video_is_drawn_whole_with_every_class_of_its_frames_unless_a_class_would_lose_every_example():
    items = [("a1", "A"), ("b1", "B"), ("a5", "A"), ("c1", "C")] + [
        (f"{name}{n}", name.upper()) for name in "ab" for n in (2, 3, 4)
    ]
    groups = {"a1": "video:x", "b1": "video:x", "a5": "video:y", "c1": "video:y"}
    drawn = 0
    for seed in range(10):
        chosen = set(choose_reserved(items, 50, seed, groups))
        assert ("a1" in chosen) == ("b1" in chosen) and "c1" not in chosen  # c1 is the only image of C
        drawn += "a1" in chosen
    assert drawn


def one_video(frames, classes):
    """``frames`` labelled frames of one video, the class changing every ``frames // classes`` frames."""
    items = [(f"f{frame:03}", "ABCD"[frame * classes // frames]) for frame in range(frames)]
    groups = segment_videos(
        {image_id: FramePlace("video:v", int(image_id[1:]), 0.0) for image_id, _ in items}
    )
    return items, groups


def test_a_project_with_one_video_keeps_segments_to_measure_and_the_gaps_next_to_them():
    items, groups = one_video(100, 2)
    chosen = choose_reserved(items, 20, seed=1, groups=groups)
    kept = {groups[image_id] for image_id in chosen}
    segments = {group for group in kept if "|" not in group}
    assert segments and {class_id for image_id, class_id in items if image_id in chosen} == {"A", "B"}
    assert all(
        sum(1 for group in groups.values() if group == segment)
        == len([image_id for image_id in chosen if groups[image_id] == segment])
        for segment in segments
    )
    # no frame kept to measure is next to a frame that teaches: a gap is kept aside between them
    order = [image_id in chosen for image_id, _ in items]
    for number in range(1, len(order)):
        if order[number] != order[number - 1]:
            assert "|" in groups[items[number if order[number] else number - 1][0]]


def test_the_share_kept_from_one_video_stays_near_the_one_asked():
    items, groups = one_video(80, 2)
    chosen = choose_reserved(items, 20, seed=1, groups=groups)
    measured = [image_id for image_id in chosen if "|" not in groups[image_id]]
    assert 12 <= len(measured) <= 20 and len(chosen) <= 28


def test_the_share_kept_from_a_cut_video_counts_its_gaps_and_stays_near_the_one_asked():
    frames = {f"f{n:02}": FramePlace("video:A", n, float(n)) for n in range(80)}
    groups = segment_videos(frames)
    mixes = (
        {image_id: "ab"[n // 40] for n, image_id in enumerate(frames)},
        {image_id: "ab"[(n // 5) % 2] for n, image_id in enumerate(frames)},
        {image_id: "abc"[(n * 7) % 3] for n, image_id in enumerate(frames)},
    )
    for classes in mixes:
        for percent in (20, 40):
            chosen = choose_reserved(classes.items(), percent, 7, groups)
            assert abs(len(chosen) - 80 * percent / 100) <= 80 * 0.05  # 40% kept 62% before
            kept = [image_id in chosen for image_id in frames]
            assert sum(1 for n, inside in enumerate(kept) if inside and (n == 0 or not kept[n - 1])) <= 3


def test_the_segments_of_a_video_are_drawn_side_by_side():
    firsts = {f"video:v#{n}": f"f{n}" for n in range(6)} | {"near:a": "a"}
    order = draw_order(firsts, seed=3)
    walk = [int(group[-1]) for group in sorted(order, key=order.get) if group != "near:a"]
    start = walk[0]
    assert walk == [*range(start, 6), *range(start - 1, -1, -1)]
    items, groups = one_video(300, 2)
    chosen = set(choose_reserved(items, 40, seed=2, groups=groups))
    kept = [image_id in chosen for image_id, _ in items]
    starts = sum(1 for n, inside in enumerate(kept) if inside and (n == 0 or not kept[n - 1]))
    assert 1 <= starts <= 2  # one stretch of the video per class at most, with a gap at each end
