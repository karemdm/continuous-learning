"""Tests of labeling.boxes.tracks."""

import pytest
from tests.continuous_learning.labeling.conftest import image_id

from continuous_learning.core.errors_projects import TypeNotAvailable
from continuous_learning.core.storage import write_json
from continuous_learning.labeling.boxes.boxes import BoxInput
from continuous_learning.labeling.boxes.tracks import (
    BOXES,
    INTERPOLATE,
    between,
    fill_plan,
    held_box,
    with_held,
)
from continuous_learning.labeling.classes.records import LabelRecord, ReferenceLabel
from continuous_learning.labeling.classes.summaries import ObjectImport
from continuous_learning.labeling.shapes.shapes import POLYGON, ShapeInput
from continuous_learning.projects.image_records import ImageRecord, VideoFrame

VIDEO = "v" * 16


def frame_record(number, video=VIDEO):
    key = image_id(number)
    origin = VideoFrame(video, (number - 1) * 10, number / 10)
    return ImageRecord(
        key, f"{number}.jpg", (), ".jpg", "x", 10, 100, 100, "2026", f"video:{video}", video=origin
    )


@pytest.fixture
def video(projects, boxes_project):
    """The detection project of ``boxes_project`` with six frames of one video, listed out of order."""
    pid, _ids = boxes_project
    records = [frame_record(n) for n in (4, 1, 6, 2, 5, 3)]
    data = {"format_version": 1, "images": {item.id: item.to_json() for item in records}}
    write_json(projects.path_of(pid) / "images.json", data)
    return pid, [image_id(n) for n in range(1, 7)]


def keyframe(class_id, bbox, track, box_id=None):
    return BoxInput(box_id, class_id, bbox, track=track)


def objects_of(labels, pid, key):
    return labels.get(pid, key, annotation_type="detection").objects


def test_a_box_moves_linearly_between_two_keyframes():
    assert between([0.0, 0.2, 0.2, 0.2], [0.4, 0.2, 0.4, 0.2], 0.25) == (0.1, 0.2, 0.25, 0.2)


def test_a_plan_fills_only_between_keyframes_of_one_class():
    order = ["a", "b", "c", "d", "e", "f"]
    first = {"kind": "box", "class": "c2", "bbox": [0.0, 0.0, 0.2, 0.2], "track": 1}
    objects = {
        "a": [first],
        "c": [{**first, "bbox": [0.4, 0.0, 0.2, 0.2]}],
        "d": [{**first, "bbox": [0.9, 0.9, 0.1, 0.1], "interpolated": True}],  # never a keyframe
        "e": [{**first, "class": "c3"}],
        "f": [{**first, "track": 2}],
    }
    assert fill_plan(order, objects, 1) == {"b": ("c2", (0.2, 0.0, 0.2, 0.2))}
    assert fill_plan(order, objects, 2) == {}


def test_interpolation_fills_the_frames_between_keyframes_and_marks_them(labels, video):
    pid, ids = video
    labels.set_boxes(pid, ids[0], [keyframe("c002", [0.0, 0.1, 0.2, 0.2], 1)], 0)
    labels.set_boxes(pid, ids[3], [keyframe("c002", [0.3, 0.1, 0.2, 0.2], 1)], 0)
    labels.set_boxes(pid, ids[1], [BoxInput(None, "c003", [0.5, 0.5, 0.2, 0.2])], 0)
    done = labels.interpolate_track(pid, VIDEO, 1)
    assert (done.filled, done.frames, done.skipped, done.failed) == (2, 2, 0, 0)
    second = objects_of(labels, pid, ids[1])
    assert second[0]["class"] == "c003"  # the box of a person stays
    assert (second[1]["id"], second[1]["bbox"], second[1]["track"], second[1]["interpolated"]) == (
        "o2",
        [0.1, 0.1, 0.2, 0.2],
        1,
        True,
    )
    assert objects_of(labels, pid, ids[2])[0]["bbox"] == [0.2, 0.1, 0.2, 0.2]
    assert labels.get(pid, ids[2], annotation_type="detection").updated["via"] == "interpolate"
    assert objects_of(labels, pid, ids[4]) == ()  # nothing after the last keyframe
    summary = labels.video_tracks(pid, VIDEO)
    assert [(item.track, item.class_id, item.keyframes, item.filled) for item in summary.tracks] == [
        (1, "c002", (0, 30), 2)
    ]
    assert summary.next_track == 2


def test_filling_again_replaces_the_old_boxes_and_skips_frames_kept_to_measure_or_absent(labels, video):
    pid, ids = video
    kept = ObjectImport(ids[3], (BoxInput(None, "c003", [0.1, 0.1, 0.5, 0.5]),), False)
    labels.import_box_reference_batch(pid, [kept], "measure_some")
    labels.set_boxes(pid, ids[0], [keyframe("c002", [0.0, 0.1, 0.2, 0.2], 1)], 0)
    labels.set_boxes(pid, ids[5], [keyframe("c002", [0.5, 0.1, 0.2, 0.2], 1)], 0)
    assert (labels.interpolate_track(pid, VIDEO, 1).filled, objects_of(labels, pid, ids[3])) == (3, ())
    rev = labels.get(pid, ids[2], annotation_type="detection").rev
    labels.set_boxes(pid, ids[2], [], rev, absent=["c002"])  # the person took the interpolated box away
    done = labels.interpolate_track(pid, VIDEO, 1)
    assert (done.filled, done.frames, done.skipped) == (2, 2, 2)
    assert objects_of(labels, pid, ids[2]) == ()
    reference = labels.get(pid, ids[3], annotation_type="detection").reference
    assert reference is not None and reference.seen_at is None
    labels.set_boxes(pid, ids[5], [], labels.get(pid, ids[5], annotation_type="detection").rev)
    emptied = labels.interpolate_track(pid, VIDEO, 1)
    assert (emptied.filled, emptied.frames) == (0, 2)  # no second keyframe: the interpolated boxes go
    assert labels.video_tracks(pid, VIDEO).tracks[0].filled == 0


def test_tracks_need_a_type_of_boxes_and_an_unknown_video_has_none(labels, video):
    pid, _ids = video
    with pytest.raises(TypeNotAvailable):
        labels.video_tracks(pid, VIDEO, annotation_type="classification")
    with pytest.raises(TypeNotAvailable):
        labels.interpolate_track(pid, VIDEO, 1, annotation_type="classification")
    assert labels.video_tracks(pid, "0" * 16).next_track == 1
    assert labels.interpolate_track(pid, "0" * 16, 1).frames == 0


def test_the_tracks_of_a_video_of_polygons_and_masks_count_their_held_objects(
    labels, projects, shapes_project
):
    pid, _ids = shapes_project
    records = [frame_record(n) for n in (1, 2, 3)]
    data = {"format_version": 1, "images": {item.id: item.to_json() for item in records}}
    write_json(projects.path_of(pid) / "images.json", data)
    cell = projects.get(pid).classes_of("segmentation")[0].id
    ring = [[0.1, 0.1], [0.5, 0.1], [0.3, 0.6]]
    labels.set_shapes(
        pid,
        image_id(1),
        [ShapeInput(None, cell, POLYGON, points=ring, track=2)],
        0,
        annotation_type="segmentation",
    )
    found = labels.video_tracks(pid, VIDEO, annotation_type="segmentation")
    assert found.tracks[0].track == 2 and found.tracks[0].keyframes == (0,) and found.next_track == 3


HELD = {"id": "o1", "kind": "box", "class": "c1", "bbox": [0, 0, 0.1, 0.1], "track": 3, "interpolated": True}
NEW = ("c1", (0.2, 0.2, 0.1, 0.1))


def test_the_held_objects_of_a_track_go_where_the_object_is_lost_or_its_class_absent():
    label = LabelRecord("i", objects=(HELD, {**HELD, "id": "o2", "track": 4}), annotation_type="detection")
    lost, made = with_held(label, BOXES, 3, None, "t", INTERPOLATE)
    assert lost is not None and made is None and [item["id"] for item in lost.objects] == ["o2"]
    absent = LabelRecord("i", objects=(HELD,), annotation_type="detection", absent=("c1",))
    gone, made = with_held(absent, BOXES, 3, lambda key: held_box(NEW, 3, "t", key), "t", INTERPOLATE)
    assert gone is not None and made is None and gone.objects == ()
    put, made = with_held(label, BOXES, 3, lambda key: held_box(NEW, 3, "t", key), "t", INTERPOLATE)
    assert put is not None and made is not None and made["id"] == "o3" and made["interpolated"] is True
    assert [item["id"] for item in put.objects] == ["o2", "o3"] and put.updated["via"] == INTERPOLATE


def test_the_held_objects_stay_on_a_frame_with_a_person_s_object_or_kept_to_measure():
    person = {**HELD, "id": "o2", "interpolated": False}
    mine = LabelRecord("i", objects=(HELD, person), annotation_type="detection")
    assert with_held(mine, BOXES, 3, None, "t", INTERPOLATE) == (None, None)
    measured = LabelRecord("i", objects=(HELD,), reference=ReferenceLabel("c1", "t", "measure_some"))
    assert with_held(measured, BOXES, 3, None, "t", INTERPOLATE) == (None, None)
    assert with_held(LabelRecord("i"), BOXES, 3, None, "t", INTERPOLATE) == (None, None)
