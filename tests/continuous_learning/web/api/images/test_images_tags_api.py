"""Tests of the routes of the image tags."""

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
    for number in range(3):
        make_image(folder / f"{number}.jpg", seed=number, size=(80, 60))
    queued = client.post(f"/api/projects/{pid}/images/import-folder", json={"path": str(folder)}).json()
    client.app.state.scheduler.wait(queued["id"], WAIT)
    return [item["id"] for item in client.get(f"/api/projects/{pid}/images").json()["items"]]


def tags_of(client, pid):
    return client.get(f"/api/projects/{pid}/tags").json()["tags"]


def test_tags_are_added_removed_and_renamed(client, pid, ids):
    url = f"/api/projects/{pid}/tags"
    added = client.post(f"{url}/add", json={"ids": [*ids[:2], "f" * 16], "tag": " Bad  lighting "})
    assert added.json() == {"ids": ids[:2]}
    assert tags_of(client, pid) == [{"name": "Bad lighting", "images": 2}]
    assert client.post(f"{url}/remove", json={"ids": [ids[0]], "tag": "BAD LIGHTING"}).json() == {
        "ids": [ids[0]]
    }
    renamed = client.post(f"{url}/rename", json={"tag": "bad lighting", "to": "Dim"})
    assert renamed.json() == {"name": "Dim", "images": 1}
    assert tags_of(client, pid) == [{"name": "Dim", "images": 1}]


def test_a_wrong_tag_is_refused(client, pid, ids):
    url = f"/api/projects/{pid}/tags"
    empty = client.post(f"{url}/add", json={"ids": ids, "tag": "  "})
    assert (empty.status_code, empty.json()["code"]) == (422, "tag_name_empty")
    long = client.post(f"{url}/add", json={"ids": ids, "tag": "x" * 41})
    assert (long.status_code, long.json()["params"]) == (422, {"length": 41, "max": 40})
    semicolon = client.post(f"{url}/add", json={"ids": ids, "tag": "a;b"})
    assert (semicolon.status_code, semicolon.json()["code"]) == (422, "tag_name_separator")
    missing = client.post(f"{url}/rename", json={"tag": "nope", "to": "x"})
    assert (missing.status_code, missing.json()["code"]) == (404, "tag_not_found")
    extra = client.post(f"{url}/add", json={"ids": ids, "tag": "a", "other": 1})
    assert extra.json()["code"] == "invalid_request"
    assert client.get("/api/projects/p9999/tags").status_code == 404


def test_tags_survive_the_trash_and_leave_with_the_image_deleted_for_good(client, pid, ids):
    client.post(f"/api/projects/{pid}/tags/add", json={"ids": ids[:2], "tag": "Night"})
    client.post(f"/api/projects/{pid}/images/trash", json={"ids": ids[:2]})
    client.post(f"/api/projects/{pid}/images/trash/restore", json={"ids": [ids[0]]})
    assert tags_of(client, pid) == [{"name": "Night", "images": 2}]
    client.post(f"/api/projects/{pid}/images/trash/empty", json={"ids": [ids[1]]})
    assert tags_of(client, pid) == [{"name": "Night", "images": 1}]
