"""Tests of images_order: the order a person chose for the list of images."""

import pytest
from tests.continuous_learning.web.conftest import wait_for_job

SIZES = {"b10.jpg": (40, 30), "a2.jpg": (200, 100), "C1.jpg": (80, 60)}


@pytest.fixture
def pid(client, tmp_path, make_image):
    project = client.post("/api/projects", json={"name": "Order"}).json()["id"]
    for seed, (name, size) in enumerate(SIZES.items()):
        folder = tmp_path / str(seed)
        make_image(folder / name, seed=seed, size=size)
        response = client.post(f"/api/projects/{project}/images/import-folder", json={"path": str(folder)})
        wait_for_job(client, response.json()["id"])
    return project


def names(client, pid, **params):
    body = client.get(f"/api/projects/{pid}/images", params=params).json()
    return [item["name"] for item in body["items"]]


@pytest.mark.parametrize(
    ("params", "expected"),
    [
        ({}, ["b10.jpg", "a2.jpg", "C1.jpg"]),
        ({"order_by": "added"}, ["b10.jpg", "a2.jpg", "C1.jpg"]),
        ({"order_by": "added", "descending": True}, ["C1.jpg", "a2.jpg", "b10.jpg"]),
        ({"order_by": "name"}, ["a2.jpg", "b10.jpg", "C1.jpg"]),
        ({"order_by": "pixels", "descending": True}, ["a2.jpg", "C1.jpg", "b10.jpg"]),
        ({"order_by": "pixels"}, ["b10.jpg", "C1.jpg", "a2.jpg"]),
    ],
)
def test_the_list_follows_the_order_chosen(client, pid, params, expected):
    assert names(client, pid, **params) == expected


def test_the_order_is_the_same_across_pages_and_around_an_image(client, pid):
    whole = names(client, pid, order_by="name", descending=True)
    paged = [*names(client, pid, order_by="name", descending=True, limit=2)]
    paged += names(client, pid, order_by="name", descending=True, limit=2, offset=2)
    assert paged == whole == ["C1.jpg", "b10.jpg", "a2.jpg"]
    url = f"/api/projects/{pid}/images"
    last = client.get(url, params={"order_by": "name", "limit": 1, "offset": 0}).json()["items"][0]
    around = client.get(
        url, params={"order_by": "name", "descending": True, "around": last["id"], "limit": 1}
    )
    assert around.json()["offset"] == 2


def test_the_order_composes_with_the_filters(client, pid):
    assert names(client, pid, order_by="name", descending=True, q="1") == ["C1.jpg", "b10.jpg"]
    assert names(client, pid, order_by="name", state="labeled") == []


def test_a_review_order_wins_over_a_chosen_order(client, pid):
    order = names(client, pid, order_by="name", suggested=False, sort="useful")  # no version: import order
    assert order == ["b10.jpg", "a2.jpg", "C1.jpg"]


def test_an_unknown_order_names_the_allowed_values(client, pid):
    response = client.get(f"/api/projects/{pid}/images", params={"order_by": "class"})
    assert response.status_code == 422
    assert response.json()["params"] == {"fields": "order_by (added, name, pixels, bytes)"}
