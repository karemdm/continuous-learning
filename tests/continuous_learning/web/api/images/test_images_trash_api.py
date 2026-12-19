"""Tests of the trash routes of the images."""

import threading

import pytest

WAIT = 10


@pytest.fixture
def pid(client):
    project = client.post("/api/projects", json={"name": "Flowers"}).json()["id"]
    client.post(f"/api/projects/{project}/types/classification/classes", json={"name": "Rose"})
    return project


@pytest.fixture
def ids(client, pid, tmp_path, make_image):
    folder = tmp_path / "photos"
    for number in range(4):
        make_image(folder / f"{number}.jpg", seed=number, size=(80, 60))
    queued = client.post(f"/api/projects/{pid}/images/import-folder", json={"path": str(folder)}).json()
    client.app.state.scheduler.wait(queued["id"], WAIT)
    return [item["id"] for item in client.get(f"/api/projects/{pid}/images").json()["items"]]


def listed(client, pid):
    return [item["id"] for item in client.get(f"/api/projects/{pid}/images").json()["items"]]


def label(client, pid, image_id):
    url = f"/api/projects/{pid}/types/classification/labels/{image_id}"
    return client.put(url, json={"class_id": "c001", "rev": 0})


def test_a_trashed_image_keeps_its_label_and_comes_back_with_it(client, pid, ids):
    assert label(client, pid, ids[0]).status_code == 200
    moved = client.post(f"/api/projects/{pid}/images/trash", json={"ids": ids[:2]})
    assert moved.json() == {"ids": ids[:2]}
    assert listed(client, pid) == ids[2:]
    trash = client.get(f"/api/projects/{pid}/images/trash").json()
    assert trash["total"] == 2 and {item["id"] for item in trash["items"]} == set(ids[:2])
    assert {item["image_state"] for item in trash["items"]} == {"trashed"}
    assert {item["image_state"] for item in client.get(f"/api/projects/{pid}/images").json()["items"]} == {
        "active"
    }
    assert client.get(f"/api/images/{ids[0]}/thumb").status_code == 200  # the Trash view shows thumbnails
    restored = client.post(f"/api/projects/{pid}/images/trash/restore", json={"ids": [ids[0]]})
    assert restored.json() == {"ids": [ids[0]]}
    assert ids[0] in listed(client, pid)
    every = client.post(f"/api/projects/{pid}/images/trash/restore", json={})
    assert every.json() == {"ids": [ids[1]]}  # no ids: the whole trash
    assert client.get(f"/api/projects/{pid}/images/trash").json()["total"] == 0
    back = client.get(f"/api/projects/{pid}/types/classification/labels/{ids[0]}").json()
    assert back["class_id"] == "c001"


def test_emptying_the_trash_deletes_for_good(client, pid, ids):
    client.post(f"/api/projects/{pid}/images/trash", json={"ids": ids[:3]})
    one = client.post(f"/api/projects/{pid}/images/trash/empty", json={"ids": [ids[0]]})
    assert one.json() == {"ids": [ids[0]]}
    assert client.get(f"/api/images/{ids[0]}/thumb").status_code == 404
    everything = client.post(f"/api/projects/{pid}/images/trash/empty", json={})
    assert set(everything.json()["ids"]) == set(ids[1:3])
    assert client.get(f"/api/projects/{pid}/images/trash").json() == {"total": 0, "items": []}
    assert listed(client, pid) == [ids[3]]


def test_delete_for_good_with_purge_frees_the_file(client, pid, ids):
    store = client.app.state.images
    path = store.original_of(ids[0])[1]
    assert client.request("DELETE", f"/api/projects/{pid}/images", json={"ids": [ids[0]]}).status_code == 200
    assert path.is_file()  # without purge the file stays, as before
    assert client.request(
        "DELETE", f"/api/projects/{pid}/images?purge=true", json={"ids": [ids[1]]}
    ).json() == {"removed": [ids[1]]}
    assert client.get(f"/api/images/{ids[1]}/file").status_code == 404


def test_every_change_is_refused_while_a_job_uses_the_project(client, pid, ids):
    release = threading.Event()
    job = client.app.state.scheduler.submit("ml_embed", lambda _c: release.wait(WAIT) and {}, pid, {})
    try:
        for path, body in (
            ("trash", {"ids": [ids[0]]}),
            ("trash/restore", {"ids": [ids[0]]}),
            ("trash/empty", {}),
        ):
            refused = client.post(f"/api/projects/{pid}/images/{path}", json=body)
            assert refused.status_code == 409 and refused.json()["code"] == "project_busy"
    finally:
        release.set()
        client.app.state.scheduler.wait(job.id, WAIT)
    assert listed(client, pid) == ids
