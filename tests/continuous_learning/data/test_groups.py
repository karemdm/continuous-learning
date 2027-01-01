import numpy as np
import pytest

from continuous_learning.core.errors_projects import DamagedFile
from continuous_learning.core.storage import write_json
from continuous_learning.data.groups import (
    GROUPS_FILE,
    Groups,
    connected_groups,
    kept_apart,
    load_groups,
    measure_groups,
    near_duplicate_groups,
    near_examples,
    save_groups,
    video_groups,
    with_videos,
)
from continuous_learning.data.video_segments import FramePlace, segment_videos
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.projects.image_records import IMAGES_FILE


def rows(*angles):
    """Unit vectors in the plane at the given angles (cosine between two = cos of the difference)."""
    return np.array([[np.cos(a), np.sin(a), 0.0] for a in angles], dtype=np.float32)


def test_groups_are_named_by_their_smallest_id_and_a_chain_is_not_one_group():
    # c-a and a-d are close (cos 0.995), c-d further (cos 0.98): d is no copy of c, so not in their group
    vectors = rows(0.0, 0.1, 1.5, -0.1, 3.0)
    groups = near_duplicate_groups(["c", "a", "z", "d", "b"], vectors, threshold=0.99)
    assert groups == {"c": "a", "a": "a", "d": "d", "z": "z", "b": "b"}


def test_connected_groups_follow_a_chain():
    vectors = rows(0.0, 0.1, 1.5, -0.1, 3.0)
    groups = connected_groups(["c", "a", "z", "d", "b"], vectors, 0.99, block=2)
    assert groups == {"c": "a", "a": "a", "d": "a", "z": "z", "b": "b"}


def test_every_image_of_a_group_is_alike_every_other():
    # a chain, each image 0.05 rad from the next: only images within 0.14 rad (cos 0.99) group
    vectors = rows(*(0.05 * step for step in range(12)))
    ids = [f"i{n:02d}" for n in range(12)]
    groups = near_duplicate_groups(ids, vectors, threshold=0.99, block=5)
    members: dict[str, list[int]] = {}
    for index, image_id in enumerate(ids):
        members.setdefault(groups[image_id], []).append(index)
    assert sorted(len(group) for group in members.values()) == [3, 3, 3, 3]
    for group in members.values():
        block = vectors[group] @ vectors[group].T
        assert (block >= 0.99).all()


def test_the_threshold_decides_and_blocks_give_the_same_answer():
    rng = np.random.default_rng(3)
    vectors = rng.standard_normal((40, 6)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    ids = [f"i{n:02d}" for n in range(40)]
    assert near_duplicate_groups(ids, vectors, 0.5) == near_duplicate_groups(ids, vectors, 0.5, block=7)
    alone = near_duplicate_groups(ids, vectors, 1.01)
    assert alone == {image_id: image_id for image_id in ids}
    assert set(near_duplicate_groups(ids, vectors, -1.0).values()) == {"i00"}


def test_the_order_of_the_images_does_not_change_the_groups():
    vectors = rows(0.0, 0.05, 2.0, 2.02)
    first = near_duplicate_groups(["a", "b", "c", "d"], vectors, 0.99)
    second = near_duplicate_groups(["d", "c", "b", "a"], vectors[::-1].copy(), 0.99)
    assert first == second


def test_shapes_must_match():
    with pytest.raises(ValueError):
        near_duplicate_groups(["a"], rows(0.0, 1.0))


def test_groups_are_saved_read_and_summarised(tmp_path):
    assert load_groups(tmp_path) is None
    saved = save_groups(tmp_path, "fp1", 0.95, {"b": "a", "a": "a", "c": "c"})
    read = load_groups(tmp_path)
    assert read == saved
    assert list(read.by_image) == ["a", "b", "c"]
    assert read.summary() == {
        "images": 3,
        "groups": 2,
        "largest": 2,
        "singletons": 1,
        "in_groups": 2,
        "threshold": 0.95,
        "extractor_fp": "fp1",
    }


def test_a_damaged_file_is_reported(tmp_path):
    (tmp_path / GROUPS_FILE).write_text('{"format_version": 1, "groups": []}', encoding="utf-8")
    with pytest.raises(DamagedFile):
        load_groups(tmp_path)


def test_an_image_kept_to_measure_in_the_group_of_an_example_is_near_it():
    by_image = {"e1": "e1", "r1": "e1", "r2": "r2", "e2": "e2", "r3": "e2", "r4": "e2"}
    # r1 shares the group of e1 and r3, r4 that of e2; r2 is alone; r5 has no group (not embedded)
    assert near_examples(["r1", "r2", "r3", "r4", "r5"], ["e1", "e2", "gone"], by_image) == {"r1", "r3", "r4"}
    assert near_examples(["r1", "r3"], [], by_image) == set()
    assert near_examples(["r1", "r3"], ["e1"], {}) == set()  # no groups yet: nothing is near


def test_an_example_kept_to_measure_after_the_version_is_near_itself_even_without_groups():
    # kept to measure after the learn: the version was shown these very images
    assert near_examples(["e1", "r1"], ["e1"], {}) == {"e1"}
    assert near_examples(["e1", "r1"], ["e1"], {"r1": "r1"}) == {"e1"}


def test_kept_apart_leaves_out_only_the_images_kept_to_measure_and_counts_them():
    entries = {
        "e1": LabelEntry("e1", 1, "a", "human"),
        "r1": LabelEntry("r1", 0, None, None, reference="a"),
        "r2": LabelEntry("r2", 0, None, None, reference="b"),
        "seen": LabelEntry("seen", 1, "a", "human", reference="a", seen=True),
        "free": None,
        "u1": LabelEntry("u1", 0, None, None),
    }
    by_image = {"e1": "e1", "r1": "e1", "seen": "e1", "free": "e1", "u1": "e1", "r2": "r2"}
    kept, left_out = kept_apart(entries, ["e1"], by_image)
    # r1 is left out; the example, the image a person labelled and the unlabelled ones stay for other uses
    assert left_out == 1 and list(kept) == ["e1", "r2", "seen", "free", "u1"]
    assert kept_apart(entries, [], by_image) == (entries, 0)


def test_without_leaves_the_excluded_images_out_of_every_group_count():
    groups = Groups("fp1", 0.95, "now", {"a": "a", "b": "a", "c": "c"})
    assert groups.without([]) is groups
    left = groups.without({"b"})
    assert left.by_image == {"a": "a", "c": "c"} and left.summary()["in_groups"] == 0


def test_with_videos_joins_the_frames_of_a_video_and_the_near_copies_of_a_frame():
    near = {"a": "a", "b": "a", "c": "c", "f2": "f2", "f3": "f2"}
    videos = {"b": "video:v", "f1": "video:v", "f2": "video:v", "g": "video:w"}
    assert with_videos(near, videos) == {
        "a": "video:v",
        "b": "video:v",
        "c": "c",
        "f1": "video:v",
        "f2": "video:v",
        "f3": "video:v",
        "g": "video:w",
    }
    assert with_videos(near, {}) == near


def test_a_near_copy_of_a_frame_of_a_cut_video_outside_its_video_joins_the_frame_segment():
    frames = {f"f{n:02}": FramePlace("video:A", n, float(n)) for n in range(40)}
    near = {image_id: image_id for image_id in frames} | {"photo": "f05", "f20": "f19"}
    groups = with_videos(near, segment_videos(frames))
    assert groups["photo"] == groups["f05"] and near_examples(["photo"], ["f05"], groups) == {"photo"}
    assert groups["f19"] != groups["f20"]  # consecutive frames do not join two segments of one video
    both = frames | {f"b{n:02}": FramePlace("video:B", n, float(n)) for n in range(40)}
    near = {image_id: image_id for image_id in both} | {"b03": "f03"}
    groups = with_videos(near, segment_videos(both))
    assert groups["b03"] == groups["f03"] == "video:A#0"
    assert near_examples(["b03"], ["f03"], groups) == {"b03"}
    gap = next(group for image_id, group in groups.items() if image_id.startswith("b") and "|" in group)
    assert gap == "video:A#0|video:B#1"  # the gap names the group its segment joined


def test_measure_groups_read_the_videos_of_the_image_index(tmp_path):
    entry = {"name": "x.jpg", "ext": ".jpg", "bytes": 1, "w": 1, "h": 1, "added": ""}
    images = {
        "f1": {**entry, "group": "video:v"},
        "f2": {**entry, "group": "video:v"},
        "u": {**entry, "group": "up"},
    }
    assert measure_groups(tmp_path) == {}
    write_json(tmp_path / IMAGES_FILE, {"format_version": 1, "images": images})
    assert video_groups(tmp_path) == {"f1": "video:v", "f2": "video:v"}
    save_groups(tmp_path, "fp", 0.95, {"f2": "f2", "u": "f2"})
    assert measure_groups(tmp_path) == {"f1": "video:v", "f2": "video:v", "u": "video:v"}
    write_json(tmp_path / IMAGES_FILE, {"format_version": 1, "images": []})
    with pytest.raises(DamagedFile):
        video_groups(tmp_path)


def test_the_frames_on_either_side_of_a_gap_next_to_an_example_are_left_out_of_a_measure():
    by_image = {"a": "video:v#0", "g": "video:v#0|video:v#1", "b": "video:v#1", "h": "video:v#1|video:v#2"}
    by_image["c"] = "video:v#2"
    assert near_examples(["g", "b", "h", "c"], [], by_image) == set()
    assert near_examples(["g", "b", "h", "c"], ["a"], by_image) == {"g"}
    assert near_examples(["a", "g", "b"], ["h", "c"], by_image) == {"b"}


def test_the_frames_of_a_cut_video_keep_their_segment_or_gap_whatever_their_near_copies():
    videos = {"a": "video:v#0", "g": "video:v#0|video:v#1", "b": "video:v#1", "w": "video:w"}
    near = {"a": "n", "g": "n", "b": "n", "x": "n", "w": "m", "y": "m"}
    assert with_videos(near, videos) == {**videos, "x": "video:v#0", "y": "video:w"}


def test_measure_groups_cut_a_single_video_into_segments(tmp_path):
    entry = {"name": "x.jpg", "ext": ".jpg", "bytes": 1, "w": 1, "h": 1, "added": ""}
    images = {
        f"f{n:02}": {**entry, "group": "video:v", "video": "v", "frame": n, "time": n} for n in range(20)
    }
    write_json(tmp_path / IMAGES_FILE, {"format_version": 1, "images": images})
    groups = measure_groups(tmp_path)
    assert groups["f00"] == "video:v#0" and groups["f19"] != "video:v#0"
    assert any("|" in group for group in groups.values())
    assert set(measure_groups(tmp_path, cut=False).values()) == {"video:v"}  # the export split keeps it whole


def test_a_near_copy_group_that_is_already_the_video_group_needs_no_join():
    assert with_videos({"a": "video:v", "b": "video:v"}, {"a": "video:v"}) == {"a": "video:v", "b": "video:v"}
