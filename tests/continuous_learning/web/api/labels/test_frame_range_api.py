"""Tests of frame_range_api."""

import sys
from pathlib import Path

import pytest
from tests.continuous_learning.web.api.images.test_images_exclusions_api import FakeVideoWorker

from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.labeling.classes.summaries import ClassImport
from continuous_learning.ml.envs.devices import Probe, core_cpu
from continuous_learning.ml.video import video_job
from continuous_learning.ml.video.video_cache import CACHE
from continuous_learning.web.api.labels.frame_range_api import frames_between

WAIT = 10


@pytest.fixture
def frames(client, pid, tmp_path, make_image, monkeypatch):
    """Import ten frames of one video into ``pid``; give the video and the frames in order."""
    probe = Probe(python=str(Path(sys.executable)), ok=True, devices=(core_cpu(),), modules={"cv2": "4.10"})
    monkeypatch.setattr(client.app.state.devices, "get", lambda refresh=False: probe)
    monkeypatch.setattr(video_job, "run_worker", FakeVideoWorker(make_image))
    CACHE.clear()
    clip = tmp_path / "walk.mp4"
    clip.write_bytes(b"frames")
    body = {"path": str(clip), "every_frames": 10, "task_name": "Walk"}
    queued = client.post(f"/api/projects/{pid}/images/import-video", json=body).json()
    client.app.state.scheduler.wait(queued["id"], WAIT)
    items = client.get(f"/api/projects/{pid}/images").json()["items"]
    yield (
        items[0]["video"]["id"],
        [item["id"] for item in sorted(items, key=lambda item: item["video"]["frame"])],
    )
    CACHE.clear()


def test_the_frames_between_two_ends_come_in_order_whatever_end_is_first():
    frames = ["a", "b", "c", "d"]
    assert frames_between(frames, "c", "b") == ["b", "c"]
    assert frames_between(frames, "a", "a") == ["a"]
    with pytest.raises(InvalidRequest):
        frames_between(frames, "a", "z")


def test_a_range_labels_its_free_frames_and_leaves_those_kept_to_measure_or_labeled(client, pid, frames):
    video, ids = frames
    client.app.state.labels.import_references(pid, [ClassImport(ids[3], "c002")], "measure_some")
    labels_url = f"/api/projects/{pid}/types/classification/labels"
    client.put(f"{labels_url}/{ids[4]}", json={"class_id": "c002", "rev": 0})
    body = {"video": video, "first": ids[5], "last": ids[1], "class_id": "c001"}
    done = client.post(f"{labels_url}/frame-range", json=body).json()
    assert (sorted(done["updated"]), done["failed"], done["measure"], done["labeled"]) == (
        sorted([ids[1], ids[2], ids[5]]),
        [],
        1,
        1,
    )
    label = client.get(f"{labels_url}/{ids[2]}").json()
    assert (label["class_id"], label["image_classes"][0]["via"]) == ("c001", "batch")
    assert client.get(f"{labels_url}/{ids[4]}").json()["class_id"] == "c002"
    assert client.get(f"{labels_url}/{ids[6]}").json()["state"] == "unlabeled"
    wrong = client.post(f"{labels_url}/frame-range", json={**body, "last": "f" * 16})
    assert (wrong.status_code, wrong.json()["code"]) == (422, "invalid_request")
