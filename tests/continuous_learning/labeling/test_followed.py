"""Tests of labeling.followed."""

import numpy as np
import pytest
from tests.continuous_learning.labeling.conftest import image_id

from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.core.errors_projects import TypeNotAvailable
from continuous_learning.core.storage import write_json
from continuous_learning.labeling.boxes.boxes import BoxInput
from continuous_learning.labeling.classes.summaries import ObjectImport
from continuous_learning.labeling.followed import BACKWARD, FORWARD, follow_frames
from continuous_learning.labeling.shapes.shapes import POLYGON, ShapeInput
from continuous_learning.projects.image_records import ImageRecord, VideoFrame

VIDEO = "v" * 16
SEGMENTATION = "segmentation"


def with_frames(projects, pid, count):
    """Make the images of a project the frames 1 to ``count`` of one video, 100 x 100 px."""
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
        for n in range(1, count + 1)
    ]
    data = {"format_version": 1, "images": {item.id: item.to_json() for item in records}}
    write_json(projects.path_of(pid) / "images.json", data)
    return [item.id for item in records]


def square(top, left, side=20):
    pixels = np.zeros((100, 100), dtype=bool)
    pixels[top : top + side, left : left + side] = True
    return pixels


def test_the_frames_of_a_follow_stop_before_the_next_keyframe_of_the_track():
    order = ["a", "b", "c", "d", "e"]
    key = {"kind": "box", "class": "c1", "bbox": [0, 0, 0.1, 0.1], "track": 1}
    objects = {"a": [key], "d": [key], "c": [{**key, "interpolated": True}]}
    assert follow_frames(order, objects, 1, frozenset({"box"}), 0, FORWARD, 10) == ("a", "b", "c")
    assert follow_frames(order, objects, 1, frozenset({"box"}), 3, BACKWARD, 1) == ("d", "c")
    assert follow_frames(order, objects, 1, frozenset({"box"}), 3, FORWARD, 5) == ("d", "e")


def test_a_followed_box_is_held_with_the_track_and_leaves_a_person_and_a_measure_alone(
    labels, projects, boxes_project
):
    pid, _ids = boxes_project
    ids = with_frames(projects, pid, 5)
    kept = ObjectImport(ids[2], (BoxInput(None, "c003", [0.1, 0.1, 0.5, 0.5]),), False)
    labels.import_box_reference_batch(pid, [kept], "measure_some")
    labels.set_boxes(pid, ids[0], [BoxInput(None, "c002", [0.1, 0.1, 0.2, 0.2], track=3)], 0)
    labels.set_boxes(pid, ids[3], [BoxInput(None, "c002", [0.5, 0.5, 0.2, 0.2], track=3)], 0)
    plan = labels.follow_plan(pid, VIDEO, 3, ids[0], annotation_type="detection")
    assert (plan.class_id, plan.frames) == ("c002", tuple(ids[:3]))
    report = labels.write_follow(
        pid, plan, {ids[1]: square(10, 30), ids[2]: square(10, 40)}, annotation_type="detection"
    )
    assert (report.written, report.frames, report.skipped, report.failed) == (1, 1, 1, 0)
    held = labels.get(pid, ids[1], annotation_type="detection")
    assert held.objects[0]["bbox"] == [0.3, 0.1, 0.2, 0.2] and held.objects[0]["interpolated"] is True
    assert (held.objects[0]["track"], held.updated["via"]) == (3, "follow")
    again = labels.write_follow(pid, plan, {ids[1]: square(50, 50)}, annotation_type="detection")
    assert again.written == 1 and len(labels.get(pid, ids[1], annotation_type="detection").objects) == 1
    backward = labels.follow_plan(
        pid, VIDEO, 3, ids[3], annotation_type="detection", direction=BACKWARD, count=2
    )
    assert backward.frames == (ids[3], ids[2], ids[1])


def test_a_followed_mask_is_written_held_and_a_plan_needs_a_keyframe(labels, projects, shapes_project):
    pid, _ids = shapes_project
    ids = with_frames(projects, pid, 3)
    cell = projects.get(pid).classes_of(SEGMENTATION)[0].id
    ring = [[0.1, 0.1], [0.5, 0.1], [0.3, 0.6]]
    labels.set_shapes(
        pid, ids[0], [ShapeInput(None, cell, POLYGON, points=ring, track=1)], 0, annotation_type=SEGMENTATION
    )
    plan = labels.follow_plan(pid, VIDEO, 1, ids[0], annotation_type=SEGMENTATION)
    assert plan.keyframe["kind"] == POLYGON and plan.frames == tuple(ids)
    report = labels.write_follow(
        pid, plan, {ids[1]: square(0, 0), ids[2]: square(0, 0) & False}, annotation_type=SEGMENTATION
    )
    assert report.written == 1
    mask = labels.get(pid, ids[1], annotation_type=SEGMENTATION).objects[0]
    assert (mask["kind"], mask["track"], mask["interpolated"], mask["area"]) == ("mask", 1, True, 0.04)
    assert all(line["image_id"] != ids[1] for line in labels.shape_dataset(pid))
    with pytest.raises(InvalidRequest):
        labels.follow_plan(
            pid, VIDEO, 1, ids[1], annotation_type=SEGMENTATION
        )  # a held object is no keyframe
    with pytest.raises(InvalidRequest):
        labels.follow_plan(pid, VIDEO, 1, ids[0], annotation_type=SEGMENTATION, direction="up")
    with pytest.raises(TypeNotAvailable):
        labels.follow_plan(pid, VIDEO, 1, ids[0], annotation_type="classification")


def test_following_again_takes_the_old_held_objects_away_where_the_object_is_now_lost(
    labels, projects, boxes_project
):
    pid, _ids = boxes_project
    ids = with_frames(projects, pid, 5)
    labels.set_boxes(pid, ids[0], [BoxInput(None, "c002", [0.1, 0.1, 0.2, 0.2], track=3)], 0)
    plan = labels.follow_plan(pid, VIDEO, 3, ids[0], annotation_type="detection")
    first = labels.write_follow(
        pid, plan, {key: square(10, 30) for key in ids[1:]}, annotation_type="detection"
    )
    assert (first.written, first.frames) == (4, 4)
    again = labels.write_follow(pid, plan, {ids[1]: square(50, 50)}, annotation_type="detection")
    assert (again.written, again.frames, again.skipped) == (1, 4, 0)
    assert [len(labels.get(pid, key, annotation_type="detection").objects) for key in ids] == [1, 1, 0, 0, 0]
    assert labels.video_tracks(pid, VIDEO).tracks[0].filled == 1


def test_a_mask_file_is_written_only_for_a_frame_that_takes_it(labels, projects, shapes_project):
    pid, _ids = shapes_project
    ids = with_frames(projects, pid, 3)
    cell = projects.get(pid).classes_of(SEGMENTATION)[0].id
    ring = [[0.1, 0.1], [0.5, 0.1], [0.3, 0.6]]
    labels.set_shapes(
        pid, ids[0], [ShapeInput(None, cell, POLYGON, points=ring, track=1)], 0, annotation_type=SEGMENTATION
    )
    plan = labels.follow_plan(pid, VIDEO, 1, ids[0], annotation_type=SEGMENTATION)
    labels.set_shapes(  # a person draws the track on the last frame while the follow runs
        pid, ids[2], [ShapeInput(None, cell, POLYGON, points=ring, track=1)], 0, annotation_type=SEGMENTATION
    )
    report = labels.write_follow(
        pid, plan, {ids[1]: square(0, 0), ids[2]: square(10, 10)}, annotation_type=SEGMENTATION
    )
    assert (report.written, report.frames, report.skipped) == (1, 1, 1)
    masks = projects.path_of(pid) / "masks"
    assert [path.parent.name for path in masks.rglob("*.png")] == [ids[1]]
