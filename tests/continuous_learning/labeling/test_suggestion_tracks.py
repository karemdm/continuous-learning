"""Tests of labeling.suggestion_tracks."""

import pytest
from tests.continuous_learning.labeling.conftest import box_answer, image_id

from continuous_learning.core.errors_projects import TypeNotAvailable
from continuous_learning.core.storage import write_json
from continuous_learning.labeling.boxes.boxes import BoxInput
from continuous_learning.labeling.classes.records import LabelRecord
from continuous_learning.labeling.suggestion_tracks import extent_of, frame_links, link_plan, with_tracks
from continuous_learning.projects.image_records import ImageRecord, VideoFrame

VIDEO = "v" * 16


def suggested(class_id, bbox, suggestion_id="s1", kind="box"):
    return {
        "id": suggestion_id,
        "kind": kind,
        "class": class_id,
        "bbox": bbox,
        "score": 0.7,
        "level": "likely",
    }


def label_of(key, suggestions=(), objects=()):
    return LabelRecord(key, 1, objects=tuple(objects), suggestions=tuple(suggestions))


@pytest.fixture
def video(projects, boxes_project):
    """The detection project of ``boxes_project`` with its four images as frames 1 to 4 of one video."""
    pid, _ids = boxes_project
    records = [
        ImageRecord(
            image_id(n),
            f"{n}.jpg",
            (),
            ".jpg",
            "x",
            10,
            100,
            100,
            "2026",
            f"video:{VIDEO}",
            video=VideoFrame(VIDEO, n, n / 10),
        )
        for n in range(1, 5)
    ]
    data = {"format_version": 1, "images": {item.id: item.to_json() for item in records}}
    write_json(projects.path_of(pid) / "images.json", data)
    return pid, [item.id for item in records]


def test_the_extent_of_a_polygon_is_the_box_around_its_points_and_a_region_gets_none():
    polygon = {"kind": "polygon", "points": [[0.1, 0.2], [0.5, 0.2], [0.3, 0.6]]}
    assert extent_of(polygon) == pytest.approx([0.1, 0.2, 0.4, 0.4])
    assert extent_of({"kind": "region", "png": "masks/x.png"}) is None


def test_greedy_links_take_the_best_overlap_first_and_never_share_a_track():
    before = [(1, suggested("c2", [0.0, 0.0, 0.2, 0.2])), (2, suggested("c2", [0.1, 0.0, 0.2, 0.2]))]
    now = [suggested("c2", [0.1, 0.0, 0.2, 0.2], "s1"), suggested("c2", [0.08, 0.0, 0.2, 0.2], "s2")]
    assert frame_links(before, now, ()) == {0: 2, 1: 1}  # s1 sits exactly on track 2, s2 takes what is left
    assert frame_links(before, now, {2}) == {1: 1}  # a track an object of the frame holds is never given
    other = [suggested("c3", [0.1, 0.0, 0.2, 0.2])]
    far = [suggested("c2", [0.6, 0.6, 0.2, 0.2])]
    assert frame_links(before, other, ()) == {} and frame_links(before, far, ()) == {}


def test_a_plan_links_consecutive_frames_and_numbers_new_tracks_after_the_objects():
    person = {"id": "o1", "kind": "box", "class": "c2", "bbox": [0.5, 0.5, 0.2, 0.2], "track": 4}
    labels = {
        "a": label_of("a", (suggested("c2", [0.0, 0.0, 0.2, 0.2]),)),
        "b": label_of(
            "b",
            (suggested("c2", [0.05, 0.0, 0.2, 0.2]), suggested("c2", [0.55, 0.5, 0.2, 0.2], "s2")),
            [person],
        ),
        "d": label_of("d", (suggested("c2", [0.05, 0.0, 0.2, 0.2]),)),
    }
    plan = link_plan(["a", "b", "c", "d"], labels)
    assert plan == {
        "a": {"s1": 5},
        "b": {"s1": 5, "s2": 6},
        "d": {"s1": 7},
    }  # "c" has nothing: the track ends
    after = {"c": label_of("c", (suggested("c2", [0.5, 0.5, 0.2, 0.2]),))}
    assert link_plan(["b", "c"], {**labels, **after})["c"] == {"s1": 4}  # a person's track goes on


def test_suggestions_before_a_persons_keyframe_take_its_track():
    # the same car suggested on two frames, then boxed by a person with a track from the third on
    person = {"id": "o1", "kind": "box", "class": "c2", "bbox": [0.354, 0.44, 0.268, 0.56], "track": 1}
    labels = {
        "60": label_of("60", (suggested("c2", [0.37, 0.77, 0.26, 0.23]),)),
        "65": label_of("65", (suggested("c2", [0.36, 0.59, 0.27, 0.41]),)),
        "70": label_of("70", objects=[person]),
        "75": label_of("75", (suggested("c2", [0.35, 0.42, 0.27, 0.56]),)),
    }
    assert link_plan(["60", "65", "70", "75"], labels) == {"60": {"s1": 1}, "65": {"s1": 1}, "75": {"s1": 1}}


def test_a_track_is_not_given_back_where_it_is_already_held():
    person = {"id": "o1", "kind": "box", "class": "c2", "bbox": [0.0, 0.0, 0.2, 0.2], "track": 1}
    elsewhere = {**person, "bbox": [0.6, 0.6, 0.2, 0.2]}
    labels = {
        "a": label_of("a", (suggested("c2", [0.0, 0.0, 0.2, 0.2]),), [elsewhere]),
        "b": label_of("b", (suggested("c2", [0.0, 0.0, 0.2, 0.2]),)),
        "c": label_of("c", objects=[person]),
    }
    # track 1 is already on frame "a" (another box of the person), so the suggestions keep their own track
    assert link_plan(["a", "b", "c"], labels) == {"a": {"s1": 2}, "b": {"s1": 2}}


def test_tracks_are_set_and_taken_off_by_suggestion_id():
    first = {**suggested("c2", [0.0, 0.0, 0.2, 0.2]), "track": 9}
    assert with_tracks([first, suggested("c2", [0.0, 0.0, 0.2, 0.2], "s2")], {"s2": 3}) == (
        suggested("c2", [0.0, 0.0, 0.2, 0.2]),
        {**suggested("c2", [0.0, 0.0, 0.2, 0.2], "s2"), "track": 3},
    )


def test_linking_writes_the_tracks_of_the_suggestions_and_the_summary_counts_them(labels, video):
    pid, ids = video
    labels.set_boxes(pid, ids[3], [BoxInput(None, "c002", [0.0, 0.0, 0.2, 0.2], track=2)], 0)
    answer = box_answer({"class": "c002", "bbox": [0.0, 0.0, 0.2, 0.2], "score": 0.8, "level": "likely"})
    labels.suggest_boxes_many(pid, [(key, answer) for key in ids[:3]])
    rev = labels.get(pid, ids[0], annotation_type="detection").rev
    assert labels.link_suggestion_tracks(pid, annotation_type="detection") == 3
    # the suggestions before the person's box take its track
    assert [labels.get(pid, key, annotation_type="detection").suggestions[0]["track"] for key in ids[:3]] == [
        2
    ] * 3
    assert labels.get(pid, ids[0], annotation_type="detection").rev == rev  # only the suggestions change
    assert labels.video_tracks(pid, VIDEO).next_track == 3
    assert labels.link_suggestion_tracks(pid, annotation_type="detection") == 0  # nothing new to write


def test_linking_needs_a_type_of_objects(labels, video):
    pid, _ids = video
    with pytest.raises(TypeNotAvailable):
        labels.link_suggestion_tracks(pid, annotation_type="classification")


def test_a_frame_whose_suggestions_changed_since_the_plan_is_left_alone(labels, video):
    pid, ids = video
    answer = box_answer({"class": "c002", "bbox": [0.1, 0.1, 0.2, 0.2], "score": 0.8, "level": "likely"})
    labels.suggest_boxes_many(pid, [(ids[0], answer)])
    seen = labels.get(pid, ids[0], annotation_type="detection")
    moved = LabelRecord(ids[0], 0, suggestions=(suggested("c002", [0.5, 0.5, 0.1, 0.1]),))
    assert labels._put_tracks(pid, ids[0], moved, {"s1": 1}, "detection") == 0
    assert labels._put_tracks(pid, ids[0], seen, {"s1": 1}, "detection") == 1
