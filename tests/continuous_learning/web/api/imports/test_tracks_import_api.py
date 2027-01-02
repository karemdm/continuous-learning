import json

import pytest
from tests.continuous_learning.web.conftest import wait_for_job

from continuous_learning.core.storage import write_json

VIDEO = "cd" * 8
SIZE = (96, 48)


@pytest.fixture
def clip(client, settings, tmp_path, make_image):
    """A detection project whose three images are the frames of ``clip.mp4``, with the class car."""
    created = client.post("/api/projects", json={"name": "Clip", "types": ["detection"]})
    pid = created.json()["id"]
    added = client.post(f"/api/projects/{pid}/types/detection/classes", json={"name": "car"})
    assert added.status_code == 201, added.text
    for number in range(3):
        make_image(tmp_path / "frames" / f"f{number}.jpg", seed=number + 1, size=SIZE)
    queued = client.post(f"/api/projects/{pid}/images/import-folder", json={"path": str(tmp_path / "frames")})
    assert wait_for_job(client, queued.json()["id"])["state"] == "done"
    (path,) = settings.workspace.rglob(f"{pid}/images.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    for number, key in enumerate(sorted(data["images"], key=lambda key: data["images"][key]["name"])):
        data["images"][key].update({"video": VIDEO, "frame": number, "time": number / 25})
    write_json(path, data)
    write_json(
        path.parent / "videos" / f"{VIDEO}.json", {"format_version": 1, "id": VIDEO, "name": "clip.mp4"}
    )
    return pid


def sequence(root, name="clip", frames=3):
    """Write a MOT sequence of two boxes of track 4, the second held."""
    (root / "gt").mkdir(parents=True)
    (root / "seqinfo.ini").write_text(f"[Sequence]\nname={name}\nseqLength={frames}\n", encoding="utf-8")
    (root / "gt" / "gt.txt").write_text("1,4,0,0,48,24,1,1,1\n2,4,10,0,48,24,0,1,1\n", encoding="utf-8")
    (root / "gt" / "labels.txt").write_text("car\n", encoding="utf-8")
    return root


def test_the_preview_then_the_import_set_the_tracks_on_the_frames(client, clip, tmp_path):
    body = {"path": str(sequence(tmp_path / "seq"))}
    preview = client.post(f"/api/projects/{clip}/labeled-import/tracks/preview", json=body)
    assert preview.status_code == 200, preview.text
    found = preview.json()
    assert found["video"] == {"id": VIDEO, "name": "clip.mp4", "frames": 3}
    assert (found["tracks"], found["boxes"], found["held"]) == (1, 2, 1)
    class_id = found["names"][0]["suggestion"]["class_id"]
    choices = [{"name": "car", "action": "existing", "class_id": class_id}]
    done = client.post(f"/api/projects/{clip}/labeled-import/tracks", json={**body, "choices": choices})
    assert done.status_code == 202, done.text
    job = done.json()
    assert (job["kind"], job["params"]["video"], job["params"]["frames"]) == ("import_tracks", VIDEO, 2)
    ended = wait_for_job(client, job["id"])
    assert ended["state"] == "done", ended
    result = ended["result"]
    assert result["video"] == found["video"]  # the frames too, as in the preview
    assert (result["boxes"], result["held"], result["tracks"]) == (2, 1, 1)
    assert result["frames"] == {"set": 2, "replaced": 0, "same": 0}
    activity = client.get("/api/jobs").json()
    assert any(item["id"] == job["id"] for item in activity["jobs"])


def test_a_file_of_another_video_or_length_is_refused(client, clip, tmp_path):
    url = f"/api/projects/{clip}/labeled-import/tracks/preview"
    other = client.post(url, json={"path": str(sequence(tmp_path / "a", name="other"))})
    assert (other.status_code, other.json()["code"]) == (422, "track_video_not_found")
    longer = client.post(url, json={"path": str(sequence(tmp_path / "b", frames=9))})
    assert (longer.status_code, longer.json()["code"]) == (422, "track_video_frames")
    missing = client.post(url, json={"path": str(tmp_path / "gone")})
    assert missing.json()["code"] == "file_not_found"
