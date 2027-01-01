"""Tests of tracks_api."""

import sys
from pathlib import Path

import pytest
from tests.continuous_learning.web.api.images.test_images_exclusions_api import FakeVideoWorker

from continuous_learning.ml.envs.devices import Probe, core_cpu
from continuous_learning.ml.video import video_job
from continuous_learning.ml.video.video_cache import CACHE

WAIT = 10


@pytest.fixture
def frames(client, pid, tmp_path, make_image, monkeypatch):
    """Import ten frames of a video into ``pid``, add detection with the class c003; give video and ids."""
    probe = Probe(python=str(Path(sys.executable)), ok=True, devices=(core_cpu(),), modules={"cv2": "4.10"})
    monkeypatch.setattr(client.app.state.devices, "get", lambda refresh=False: probe)
    monkeypatch.setattr(video_job, "run_worker", FakeVideoWorker(make_image))
    CACHE.clear()
    clip = tmp_path / "walk.mp4"
    clip.write_bytes(b"frames")
    body = {"path": str(clip), "every_frames": 10, "task_name": "Walk"}
    queued = client.post(f"/api/projects/{pid}/images/import-video", json=body).json()
    client.app.state.scheduler.wait(queued["id"], WAIT)
    assert client.post(f"/api/projects/{pid}/types", json={"type": "detection"}).status_code == 201
    client.post(f"/api/projects/{pid}/types/detection/classes", json={"name": "Walker"})
    items = client.get(f"/api/projects/{pid}/images").json()["items"]
    yield (
        items[0]["video"]["id"],
        [item["id"] for item in sorted(items, key=lambda item: item["video"]["frame"])],
    )
    CACHE.clear()


def save(client, pid, image_id, boxes, rev=0):
    url = f"/api/projects/{pid}/types/detection/labels/{image_id}/boxes"
    return client.put(url, json={"rev": rev, "boxes": boxes})


def test_a_track_is_saved_interpolated_confirmed_and_summed_up(client, pid, frames):
    video, ids = frames
    assert (
        save(
            client, pid, ids[0], [{"class_id": "c003", "bbox": [0.0, 0.2, 0.2, 0.2], "track": 1}]
        ).status_code
        == 200
    )
    assert (
        save(
            client, pid, ids[4], [{"class_id": "c003", "bbox": [0.4, 0.2, 0.2, 0.2], "track": 1}]
        ).status_code
        == 200
    )
    base = f"/api/projects/{pid}/types/detection/videos/{video}/tracks"
    assert client.post(f"{base}/1/interpolate").json() == {
        "filled": 3,
        "frames": 3,
        "skipped": 0,
        "failed": 0,
    }
    filled = client.get(f"/api/projects/{pid}/types/detection/labels/{ids[2]}").json()
    box = filled["objects"][0]
    assert (box["bbox"], box["track"], box["interpolated"]) == ([0.2, 0.2, 0.2, 0.2], 1, True)
    confirmed = save(
        client,
        pid,
        ids[2],
        [{"id": box["id"], "class_id": "c003", "bbox": box["bbox"], "interpolated": False}],
        filled["rev"],
    )
    assert (
        "interpolated" not in confirmed.json()["objects"][0] and confirmed.json()["objects"][0]["track"] == 1
    )
    summary = client.get(base).json()
    assert summary == {
        "tracks": [{"track": 1, "class_id": "c003", "keyframes": [0, 20, 40], "filled": 2}],
        "next_track": 2,
    }


def test_tracks_refuse_a_bad_track_and_another_type(client, pid, frames):
    video, ids = frames
    bad = save(client, pid, ids[0], [{"class_id": "c003", "bbox": [0.0, 0.2, 0.2, 0.2], "track": -1}])
    assert bad.status_code == 422
    assert (
        client.post(f"/api/projects/{pid}/types/detection/videos/{video}/tracks/0/interpolate").status_code
        == 422
    )
    other = client.get(f"/api/projects/{pid}/types/classification/videos/{video}/tracks")
    assert (other.status_code, other.json()["code"]) == (422, "type_not_available")


def test_following_a_track_needs_a_keyframe_a_frame_to_go_to_and_sam_installed(client, pid, frames):
    video, ids = frames
    save(client, pid, ids[0], [{"class_id": "c003", "bbox": [0.0, 0.2, 0.2, 0.2], "track": 1}])
    url = f"/api/projects/{pid}/types/detection/videos/{video}/tracks/1/propagate"
    backward = client.post(url, json={"image_id": ids[0], "direction": "backward"})
    assert (backward.status_code, backward.json()["code"]) == (422, "invalid_request")
    assert client.post(url, json={"image_id": ids[1]}).status_code == 422  # no object of the track there
    assert client.post(url, json={"image_id": ids[0], "frames": 101}).status_code == 422
    forward = client.post(url, json={"image_id": ids[0], "frames": 3})
    assert (forward.status_code, forward.json()["code"]) == (409, "component_not_installed")
