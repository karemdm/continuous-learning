"""Tests of the ``ml_video_propagate`` job, with the fake follower of the worker."""

import sys
from dataclasses import replace
from functools import partial
from pathlib import Path

import pytest
from tests.continuous_learning.ml.segmentation.conftest import FAST, WAIT
from tests.continuous_learning.ml.segmentation.test_sam import write_catalogue

from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.core.errors_ml import WeightsConsentRequired
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.storage import write_json
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.boxes.boxes import BoxInput
from continuous_learning.labeling.labels import Labels
from continuous_learning.labeling.shapes.shapes import POLYGON, ShapeInput
from continuous_learning.ml.envs.devices import DeviceProbe
from continuous_learning.ml.video import propagate
from continuous_learning.ml.video.propagate import (
    RESUME_PROPAGATE,
    FollowRequest,
    pixel_box,
    resume_propagate,
    submit_propagate,
)
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.image_records import Candidate, VideoFrame
from continuous_learning.projects.projects import Projects

VIDEO = "v" * 16


@pytest.fixture
def stack(tmp_path, make_image):
    """A project of detection and segmentation whose four images are the frames of one video."""
    with Workspace.open(tmp_path / "ws") as workspace:
        projects = Projects(workspace)
        images = Images(projects)
        labels = Labels(projects, images)
        scheduler = Scheduler(workspace)
        scheduler.start()
        pid = projects.create("Street", types=["detection", "segmentation"]).id
        Classes(projects).add(pid, "Car", annotation_type="detection")
        Classes(projects).add(pid, "Road", annotation_type="segmentation")
        paths = [make_image(tmp_path / "src" / f"{n}.jpg", seed=n, size=(60, 40)) for n in range(4)]
        images.ingest(
            pid,
            [Candidate(path, path.name, str(path.parent)) for path in paths],
            lambda *_: None,
            lambda: False,
        )
        records = sorted(images.load(pid).values(), key=lambda item: item.name)
        framed = {
            item.id: replace(item, video=VideoFrame(VIDEO, number, number / 10), group=f"video:{VIDEO}")
            for number, item in enumerate(records)
        }
        data = {"format_version": 1, "images": {key: item.to_json() for key, item in framed.items()}}
        write_json(projects.path_of(pid) / "images.json", data)
        devices = DeviceProbe(Path(sys.executable), [])
        yield scheduler, labels, images, write_catalogue(tmp_path / "c"), devices, pid, list(framed)
        scheduler.shutdown()


def follow(stack, request, lost_at=0):
    scheduler, labels, images, components, devices, _pid, _ids = stack
    test = {"fake": True, "lost_at": lost_at}
    job = submit_propagate(scheduler, labels, images, components, devices, request, limits=FAST, test=test)
    return scheduler.wait(job.id, WAIT)


def test_a_box_is_followed_forward_into_held_boxes_of_its_track(stack):
    _scheduler, labels, *_rest, pid, ids = stack
    car = labels.projects.get(pid).classes_of("detection")[0].id
    labels.set_boxes(
        pid, ids[0], [BoxInput(None, car, [0.1, 0.25, 0.5, 0.5], track=2)], 0, annotation_type="detection"
    )
    done = follow(stack, FollowRequest(pid, "detection", VIDEO, 2, ids[0], consent=True), lost_at=3)
    assert done.state == "done", (done.error_code, done.error_params)
    assert (done.kind, done.params["frames"], done.params["direction"]) == (
        "ml_video_propagate",
        3,
        "forward",
    )
    result = done.result
    assert (result["frames"], result["written"], result["lost"], result["cancelled"]) == (3, 2, True, False)
    held = labels.get(pid, ids[1], annotation_type="detection").objects[0]
    assert (held["track"], held["interpolated"], held["bbox"]) == (2, True, [0.1, 0.25, 0.5, 0.5])
    assert labels.get(pid, ids[3], annotation_type="detection").objects == ()


def test_a_polygon_is_followed_backward_as_held_masks(stack):
    _scheduler, labels, *_rest, pid, ids = stack
    road = labels.projects.get(pid).classes_of("segmentation")[0].id
    ring = [[0.0, 0.5], [1.0, 0.5], [1.0, 1.0], [0.0, 1.0]]
    labels.set_shapes(
        pid,
        ids[2],
        [ShapeInput(None, road, POLYGON, points=ring, track=1)],
        0,
        annotation_type="segmentation",
    )
    request = FollowRequest(
        pid, "segmentation", VIDEO, 1, ids[2], direction="backward", count=1, consent=True
    )
    done = follow(stack, request)
    assert done.state == "done" and done.result["written"] == 1
    held = labels.get(pid, ids[1], annotation_type="segmentation").objects[0]
    assert (held["kind"], held["track"], held["interpolated"]) == ("mask", 1, True)
    assert abs(held["area"] - 0.5) < 0.05
    assert labels.get(pid, ids[0], annotation_type="segmentation").objects == ()


def test_a_follow_needs_a_frame_to_go_to_and_consent_to_download_the_weights(stack, tmp_path):
    scheduler, labels, images, _components, devices, pid, ids = stack
    labels.set_boxes(
        pid, ids[0], [BoxInput(None, "c001", [0.1, 0.1, 0.2, 0.2], track=1)], 0, annotation_type="detection"
    )
    with pytest.raises(InvalidRequest):
        submit_propagate(
            scheduler,
            labels,
            images,
            write_catalogue(tmp_path / "c"),
            devices,
            FollowRequest(pid, "detection", VIDEO, 1, ids[0], direction="backward"),
        )
    weights = {
        "file": "w.pt",
        "repo": "facebook/x",
        "revision": "b" * 40,
        "sha256": "0" * 64,
        "bytes": 10,
        "licence": "Apache-2.0",
    }
    pinned = write_catalogue(tmp_path / "w", weights=weights)
    with pytest.raises(WeightsConsentRequired):
        submit_propagate(
            scheduler, labels, images, pinned, devices, FollowRequest(pid, "detection", VIDEO, 1, ids[0])
        )
    assert pixel_box([0.1, 0.2, 0.5, 0.5], 60, 40) == [6.0, 8.0, 36.0, 28.0]


def fake_spec(build, *args):
    return build(*args[:-1], {"fake": True})


def test_a_follow_stopped_before_its_end_is_made_again_at_the_next_start_and_writes_its_frames(
    stack, monkeypatch
):
    scheduler, labels, images, components, devices, pid, ids = stack
    car = labels.projects.get(pid).classes_of("detection")[0].id
    labels.set_boxes(
        pid, ids[0], [BoxInput(None, car, [0.1, 0.25, 0.5, 0.5], track=2)], 0, annotation_type="detection"
    )
    request = FollowRequest(pid, "detection", VIDEO, 2, ids[0], count=2, consent=True)
    with scheduler.hold():
        job = submit_propagate(scheduler, labels, images, components, devices, request, device="cpu")
        scheduler.shutdown()
    monkeypatch.setattr(propagate, "build_spec", partial(fake_spec, propagate.build_spec))
    again = Scheduler(scheduler.workspace)
    again.remakes.add(RESUME_PROPAGATE, partial(resume_propagate, again, labels, images, components, devices))
    again.start()
    try:
        done = again.wait(job.id, WAIT)
    finally:
        again.shutdown()
    assert (done.state, done.params["frames"], done.result["written"]) == ("done", 2, 2), done.error_code
    held = labels.get(pid, ids[2], annotation_type="detection").objects[0]
    assert (held["track"], held["interpolated"]) == (2, True)
