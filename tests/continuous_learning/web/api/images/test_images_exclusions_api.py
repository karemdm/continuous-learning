"""Tests of the exclusion routes of the images."""

import threading

import pytest

WAIT = 10


@pytest.fixture
def pid(client):
    project = client.post("/api/projects", json={"name": "Flowers"}).json()["id"]
    for name in ("Rose", "Tulip"):
        client.post(f"/api/projects/{project}/types/classification/classes", json={"name": name})
    return project


@pytest.fixture
def ids(client, pid, tmp_path, make_image):
    folder = tmp_path / "photos"
    for number in range(4):
        make_image(folder / f"{number}.jpg", seed=number, size=(80, 60))
    queued = client.post(f"/api/projects/{pid}/images/import-folder", json={"path": str(folder)}).json()
    client.app.state.scheduler.wait(queued["id"], WAIT)
    return [item["id"] for item in client.get(f"/api/projects/{pid}/images").json()["items"]]


def listed(client, pid, **params):
    return client.get(f"/api/projects/{pid}/images", params=params).json()


def label(client, pid, image_id):
    url = f"/api/projects/{pid}/types/classification/labels/{image_id}"
    return client.put(url, json={"class_id": "c001", "rev": 0})


def test_an_excluded_image_leaves_every_list_and_count_and_keeps_its_label(client, pid, ids):
    label(client, pid, ids[0])
    label(client, pid, ids[1])
    summary = f"/api/projects/{pid}/types/classification/labels/summary"
    before = client.get(summary).json()
    assert client.post(f"/api/projects/{pid}/images/exclude", json={"ids": [ids[0], "f" * 16]}).json() == {
        "ids": [ids[0]]
    }
    assert [item["id"] for item in listed(client, pid)["items"]] == ids[1:]
    assert listed(client, pid)["total"] == 3
    after = client.get(summary).json()
    assert after["total_images"] == before["total_images"] - 1 and after["labeled"] == before["labeled"] - 1
    only = listed(client, pid, image_state="excluded")
    assert [item["id"] for item in only["items"]] == [ids[0]]
    assert only["items"][0]["image_state"] == "excluded"
    assert listed(client, pid)["items"][0]["image_state"] == "active"
    assert (
        client.get(f"/api/projects/{pid}/types/classification/labels/{ids[0]}").json()["class_id"] == "c001"
    )


def test_restore_brings_the_image_back_with_its_label_and_counts(client, pid, ids):
    label(client, pid, ids[0])
    summary = f"/api/projects/{pid}/types/classification/labels/summary"
    before = client.get(summary).json()
    client.post(f"/api/projects/{pid}/images/exclude", json={"ids": [ids[0]], "reason": "duplicate"})
    restored = client.post(f"/api/projects/{pid}/images/restore", json={"ids": [ids[0], ids[1]]})
    assert restored.json() == {"ids": [ids[0]]}
    assert [item["id"] for item in listed(client, pid)["items"]] == ids
    assert client.get(summary).json() == before
    assert listed(client, pid, image_state="excluded")["total"] == 0


def test_restore_without_ids_brings_back_every_excluded_image_of_the_scope(client, pid, ids):
    tasks = client.get(f"/api/projects/{pid}/tasks").json()["tasks"]
    client.post(f"/api/projects/{pid}/images/exclude", json={"ids": ids})
    client.post(f"/api/projects/{pid}/images/trash", json={"ids": [ids[3]]})
    restore = f"/api/projects/{pid}/images/restore"
    assert client.post(restore, json={"task": 99}).json()["code"] == "task_not_found"
    assert client.post(restore, json={"task": tasks[0]["id"]}).json() == {"ids": ids[:3]}
    client.post(f"/api/projects/{pid}/images/exclude", json={"ids": ids[:2]})
    assert client.post(restore, json={}).json() == {"ids": ids[:2]}
    # the image in the trash keeps its exclusion
    assert client.app.state.images.exclusions.excluded_ids(pid) == {ids[3]}


def test_an_excluded_image_in_the_trash_keeps_its_exclusion_and_delete_for_good_forgets_it(client, pid, ids):
    client.post(f"/api/projects/{pid}/images/exclude", json={"ids": ids[:2]})
    client.post(f"/api/projects/{pid}/images/trash", json={"ids": ids[:2]})
    store = client.app.state.images
    assert store.exclusions.excluded_ids(pid) == set(ids[:2])
    client.post(f"/api/projects/{pid}/images/trash/restore", json={"ids": [ids[0]]})
    assert [item["id"] for item in listed(client, pid, image_state="excluded")["items"]] == [ids[0]]
    client.post(f"/api/projects/{pid}/images/trash/empty", json={})
    assert store.exclusions.excluded_ids(pid) == {ids[0]}
    client.request("DELETE", f"/api/projects/{pid}/images", json={"ids": [ids[0]]})
    assert store.exclusions.excluded_ids(pid) == frozenset()


def test_both_routes_are_refused_while_a_job_uses_the_project(client, pid, ids):
    release = threading.Event()
    job = client.app.state.scheduler.submit("ml_embed", lambda _c: release.wait(WAIT) and {}, pid, {})
    try:
        for path in ("exclude", "restore"):
            refused = client.post(f"/api/projects/{pid}/images/{path}", json={"ids": [ids[0]]})
            assert refused.status_code == 409 and refused.json()["code"] == "project_busy"
    finally:
        release.set()
        client.app.state.scheduler.wait(job.id, WAIT)
    assert listed(client, pid)["total"] == 4
