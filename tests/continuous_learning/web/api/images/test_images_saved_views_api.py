"""Tests of the routes of the views."""

import pytest

FILTER = {"kind": "review", "level": "uncertain", "tags": ["night"], "tag_mode": "all", "search": "img"}
MARKS = {"flagged": True, "checked": False, "issues": False, "notes": True}


@pytest.fixture
def url(client):
    project = client.post("/api/projects", json={"name": "Flowers"}).json()["id"]
    return f"/api/projects/{project}/views"


def test_views_are_saved_listed_renamed_and_deleted(client, url):
    saved = client.post(url, json={"name": " Night ", "filter": {**FILTER, "marks": MARKS}})
    assert saved.status_code == 201
    view = saved.json()
    assert (view["id"], view["name"]) == ("v001", "Night")
    assert view["filter"] == {**FILTER, "class_ids": [], "include_reference": False, "marks": MARKS}
    renamed = client.patch(f"{url}/v001", json={"name": "Night, to review"}).json()
    assert renamed["name"] == "Night, to review"
    assert [item["name"] for item in client.get(url).json()["views"]] == ["Night, to review"]
    assert client.delete(f"{url}/v001").json()["id"] == "v001"
    assert client.get(url).json() == {"views": []}


def test_a_wrong_view_is_refused(client, url):
    client.post(url, json={"name": "Night", "filter": {}})
    taken = client.post(url, json={"name": "NIGHT", "filter": {}})
    assert (taken.status_code, taken.json()["code"]) == (409, "view_name_taken")
    empty = client.post(url, json={"name": " ", "filter": {}})
    assert (empty.status_code, empty.json()["code"]) == (422, "view_name_empty")
    long = client.post(url, json={"name": "x" * 61, "filter": {}})
    assert (long.status_code, long.json()["params"]) == (422, {"length": 61, "max": 60})
    missing = client.patch(f"{url}/v009", json={"name": "x"})
    assert (missing.status_code, missing.json()["code"]) == (404, "view_not_found")
    assert client.delete(f"{url}/v009").status_code == 404
    odd = client.post(url, json={"name": "x", "filter": {"kind": "everything"}})
    assert odd.json()["code"] == "invalid_request"
    no_marks = client.post(url, json={"name": "y", "filter": {}}).json()["filter"]["marks"]
    assert no_marks == {"flagged": False, "checked": None, "issues": False, "notes": False}
    extra = client.post(url, json={"name": "x", "filter": {"marks": {"other": 1}}})
    assert extra.json()["code"] == "invalid_request"
    assert client.get("/api/projects/p9999/views").status_code == 404
