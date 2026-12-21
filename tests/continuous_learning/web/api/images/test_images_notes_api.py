"""Tests of the routes of the annotator notes."""

import pytest

from continuous_learning.data.media.image_notes import TEXT_MAX

WAIT = 10


@pytest.fixture
def pid(client):
    return client.post("/api/projects", json={"name": "Cars", "types": ["detection"]}).json()["id"]


@pytest.fixture
def ids(client, pid, tmp_path, make_image):
    folder = tmp_path / "photos"
    for number in range(3):
        make_image(folder / f"{number}.jpg", seed=number, size=(80, 60))
    body = {"path": str(folder), "task_name": "Street", "job_size": 2}
    queued = client.post(f"/api/projects/{pid}/images/import-folder", json=body).json()
    client.app.state.scheduler.wait(queued["id"], WAIT)
    return [item["id"] for item in client.get(f"/api/projects/{pid}/images?type=detection").json()["items"]]


def test_a_note_is_written_listed_and_resolved(client, pid, ids):
    url = f"/api/projects/{pid}/types/detection/notes"
    made = client.post(url, json={"image": ids[0], "text": " box  too wide ", "shape": "b1"})
    assert made.status_code == 201
    note = made.json()
    assert (note["text"], note["shape"], note["author"], note["resolved"]) == (
        "box too wide",
        "b1",
        "you",
        None,
    )
    assert note["name"].endswith(".jpg")
    client.post(url, json={"image": ids[2], "text": "blurry"})
    assert client.get(url).json()["open"] == 2
    assert [item["image"] for item in client.get(url, params={"image": ids[0]}).json()["notes"]] == [ids[0]]
    resolved = client.post(f"{url}/{note['id']}/resolve", json={}).json()
    assert resolved["resolved"] is not None
    assert [item["id"] for item in client.get(url, params={"state": "open"}).json()["notes"]] == [2]
    assert client.post(f"{url}/{note['id']}/resolve", json={"resolved": False}).json()["resolved"] is None


def test_the_notes_of_a_job_are_those_of_its_images(client, pid, ids):
    url = f"/api/projects/{pid}/types/detection/notes"
    for image in ids:
        client.post(url, json={"image": image, "text": "look"})
    task = client.get(f"/api/projects/{pid}/tasks?type=detection").json()["tasks"][0]["id"]
    assert len(client.get(url, params={"task": task, "job": 1}).json()["notes"]) == 2
    assert len(client.get(url, params={"task": task, "job": 2}).json()["notes"]) == 1
    assert client.get(url, params={"task": task, "job": 9}).json()["code"] == "task_job_not_found"


def test_bad_notes_are_refused(client, pid, ids):
    url = f"/api/projects/{pid}/types/detection/notes"
    alone = client.get(url, params={"job": 1})
    assert (alone.status_code, alone.json()["code"]) == (422, "invalid_request")  # a job needs its task
    assert client.post(url, json={"image": ids[0], "text": "  "}).json()["code"] == "note_empty"
    long = client.post(url, json={"image": ids[0], "text": "x" * (TEXT_MAX + 1)})
    assert long.status_code == 422 and long.json()["code"] == "note_too_long"
    assert client.post(url, json={"image": "nope", "text": "a"}).json()["code"] == "image_not_found"
    assert client.post(f"{url}/9/resolve", json={}).json()["code"] == "note_not_found"
    other = client.get(f"/api/projects/{pid}/types/segmentation/notes")
    assert other.json()["code"] == "type_not_found"
