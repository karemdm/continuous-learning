"""Tests of images_video_api."""

import json
import sys
from pathlib import Path

import pytest
from tests.continuous_learning.web.api.images.conftest import create
from tests.continuous_learning.web.conftest import wait_for_job

from continuous_learning.data.importing.video_ingest import frame_file, spread
from continuous_learning.ml.core.runner import Outcome
from continuous_learning.ml.envs.devices import Probe, core_cpu
from continuous_learning.ml.video import video_job
from continuous_learning.ml.video.video_cache import CACHE

PROBED = {"fps": 25.0, "frames": 100, "width": 64, "height": 48}


def probe_with(modules):
    return Probe(python=str(Path(sys.executable)), ok=True, devices=(core_cpu(),), modules=modules)


@pytest.fixture
def pid(client, monkeypatch):
    monkeypatch.setattr(client.app.state.devices, "get", lambda refresh=False: probe_with({"cv2": "4.10"}))
    return create(client)


@pytest.fixture
def video(tmp_path):
    clip = tmp_path / "walk.mp4"
    clip.write_bytes(b"frames")
    return clip


@pytest.fixture
def worker(monkeypatch, make_image):
    CACHE.clear()
    ops = []

    def fake(python, spec, folder, context, phase="load"):
        ops.append(spec["op"])
        if spec["op"] == "probe":
            return Outcome(dict(PROBED), cancelled=False)
        frames = spec["params"]["frames"]
        if spec["op"] == "preview":
            frames = spread(range(PROBED["frames"]), spec["params"]["count"])
        for frame in frames:
            make_image(Path(spec["inputs"]["folder"]) / frame_file(frame), seed=frame)
        return Outcome({**PROBED, "written": frames}, cancelled=False)

    monkeypatch.setattr(video_job, "run_worker", fake)
    yield ops
    CACHE.clear()


def test_the_plan_says_what_the_video_is_and_which_frames_are_taken(client, pid, video, worker):
    url = f"/api/projects/{pid}/images/import-video/plan"
    response = client.post(url, json={"path": f'"{video}"', "every_frames": 30, "start": 1})
    assert response.status_code == 200, response.text
    assert response.json()["video"] == {
        "name": "walk.mp4",
        "fps": 25.0,
        "frames": 100,
        "duration": 4.0,
        "width": 64,
        "height": 48,
    }
    plan = response.json()["plan"]
    assert (plan["count"], plan["first"], plan["last"], plan["capped"]) == (3, 25, 85, False)
    assert plan["skip_similar"] is True
    body = {"path": str(video), "every_frames": 30, "skip_similar": False}
    assert client.post(url, json=body).json()["plan"]["skip_similar"] is False


def test_the_plan_route_declares_its_answer_in_the_api_schema(client):
    paths = client.get("/api/openapi.json").json()["paths"]
    answer = paths["/api/projects/{project_id}/images/import-video/plan"]["post"]["responses"]["200"]
    assert answer["content"]["application/json"]["schema"] == {"$ref": "#/components/schemas/VideoPlanOut"}


def test_the_import_queues_a_job_whose_frames_become_a_task(client, pid, video, worker):
    body = {"path": str(video), "every_seconds": 2, "task_name": "Walk"}
    response = client.post(f"/api/projects/{pid}/images/import-video", json=body)
    assert response.status_code == 202, response.text
    job = wait_for_job(client, response.json()["id"])
    assert job["state"] == "done" and job["result"]["counts"]["added"] == 2
    assert job["result"]["task"]["name"] == "Walk" and job["result"]["video"]["taken"] == 2
    items = client.get(f"/api/projects/{pid}/images").json()["items"]
    assert [item["name"] for item in items] == ["walk_f0000000.jpg", "walk_f0000050.jpg"]
    video_id = job["result"]["video"]["id"]
    assert [item["video"] for item in items] == [
        {"id": video_id, "frame": 0, "time": 0.0},
        {"id": video_id, "frame": 50, "time": 2.0},
    ]


def test_the_plan_gives_thumbnails_of_the_part_taken_only_when_asked(client, pid, video, worker):
    url = f"/api/projects/{pid}/images/import-video/plan"
    assert client.post(url, json={"path": str(video)}).json()["thumbs"] == []
    thumbs = client.post(url, json={"path": str(video), "thumbs": 3}).json()["thumbs"]
    assert len(thumbs) == 3 and thumbs[0]["frame"] == 0 and all(item["frame"] <= 75 for item in thumbs)
    assert all(item["time"] == item["frame"] / 25 for item in thumbs)
    assert all(item["image"].startswith("data:image/jpeg;base64,") for item in thumbs)
    assert client.post(url, json={"path": str(video), "thumbs": 13}).status_code == 422


def test_a_change_of_a_choice_reads_the_video_no_more(client, pid, video, worker):
    url = f"/api/projects/{pid}/images/import-video/plan"
    for step in (None, 5, 10):
        body = {"path": str(video), "thumbs": 6, "every_frames": step}
        assert len(client.post(url, json=body).json()["thumbs"]) == 6
    response = client.post(f"/api/projects/{pid}/images/import-video", json={"path": str(video)})
    wait_for_job(client, response.json()["id"])
    assert worker == ["preview", "extract"]


@pytest.mark.parametrize(
    ("body", "status", "code"),
    [
        ({"every_frames": 2, "every_seconds": 1}, 422, "invalid_request"),
        ({"every_frames": 0}, 422, "invalid_request"),
        ({"every_seconds": 1e-7}, 422, "invalid_request"),
        ({"start": 9}, 422, "video_range_empty"),
        ({"start": 1e308}, 422, "video_range_empty"),
        ({"start": 5, "end": 2}, 422, "video_range_reversed"),
        (
            {"path": "C:/missing/clip.mp4" if sys.platform == "win32" else "/missing/clip.mp4"},
            422,
            "file_not_found",
        ),
    ],
)
def test_a_plan_that_cannot_be_made_is_refused(client, pid, video, worker, body, status, code):
    response = client.post(f"/api/projects/{pid}/images/import-video/plan", json={"path": str(video), **body})
    assert (response.status_code, response.json()["code"]) == (status, code)


def test_an_import_whose_start_is_past_the_video_is_refused_before_a_job_is_queued(
    client, pid, video, worker
):
    response = client.post(
        f"/api/projects/{pid}/images/import-video", json={"path": str(video), "start": 1e308}
    )
    assert (response.status_code, response.json()["code"]) == (422, "video_range_empty")
    assert client.get("/api/jobs").json()["jobs"] == []


def test_a_start_or_an_end_that_is_not_finite_is_refused(client, pid, video, worker):
    for field in ("start", "end"):
        body = f'{{"path": {json.dumps(str(video))}, "{field}": Infinity}}'
        response = client.post(
            f"/api/projects/{pid}/images/import-video/plan",
            content=body,
            headers={"content-type": "application/json"},
        )
        assert (response.status_code, response.json()["code"]) == (422, "invalid_request")


def test_a_file_that_is_not_a_video_is_refused(client, pid, tmp_path):
    notes = tmp_path / "notes.txt"
    notes.write_text("x", encoding="utf-8")
    response = client.post(f"/api/projects/{pid}/images/import-video", json={"path": str(notes)})
    assert (response.status_code, response.json()["code"]) == (422, "video_type_unsupported")


def test_without_the_video_extra_the_answer_points_to_the_install_in_the_app(client, pid, video, monkeypatch):
    monkeypatch.setattr(client.app.state.devices, "get", lambda refresh=False: probe_with({"cv2": None}))
    for route in ("import-video/plan", "import-video"):
        response = client.post(f"/api/projects/{pid}/images/{route}", json={"path": str(video)})
        assert (response.status_code, response.json()["code"]) == (409, "video_extra_missing")
        detail = response.json()["detail"]
        assert "Import a video" in detail and "pip" not in detail


def test_the_videos_of_a_project_are_listed_with_their_frames(client, pid, video, worker):
    assert client.get(f"/api/projects/{pid}/videos").json() == {"videos": []}
    body = {"path": str(video), "every_seconds": 2}
    job = wait_for_job(
        client, client.post(f"/api/projects/{pid}/images/import-video", json=body).json()["id"]
    )
    video_id = job["result"]["video"]["id"]
    assert client.get(f"/api/projects/{pid}/videos").json() == {
        "videos": [{"id": video_id, "name": "walk.mp4", "frames": 2, "fps": 25.0}]
    }
    assert client.get("/api/projects/nope/videos").status_code == 404
