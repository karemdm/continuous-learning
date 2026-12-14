"""Tests of the routes of the thresholds of the geometry checks."""

import pytest

DEFAULTS = {
    "min_area": 0.0005,
    "duplicate_iou": 0.9,
    "edge_margin_px": 0.0,
    "island_pixels": 16,
    "island_count": 5,
}


@pytest.fixture
def pid(client):
    return client.post("/api/projects", json={"name": "Parts"}).json()["id"]


def test_a_new_project_has_the_defaults_next_to_its_thresholds(client, pid):
    answer = client.get(f"/api/projects/{pid}/geometry-checks")
    assert answer.status_code == 200
    assert answer.json() == {"limits": DEFAULTS, "defaults": DEFAULTS}


def test_saved_thresholds_are_kept_and_a_wrong_one_is_refused(client, pid):
    chosen = {**DEFAULTS, "min_area": 0.01, "island_count": 2}
    saved = client.put(f"/api/projects/{pid}/geometry-checks", json=chosen)
    assert saved.status_code == 200 and saved.json()["limits"] == chosen
    assert client.get(f"/api/projects/{pid}/geometry-checks").json()["limits"] == chosen
    assert (
        client.put(f"/api/projects/{pid}/geometry-checks", json={**chosen, "duplicate_iou": 2}).status_code
        == 422
    )
    assert client.put(f"/api/projects/{pid}/geometry-checks", json={"min_area": 0.1}).status_code == 422
    assert client.get(f"/api/projects/{pid}/geometry-checks").json()["limits"] == chosen


def test_an_unknown_project_is_not_found(client):
    assert client.get("/api/projects/p9999/geometry-checks").status_code == 404
    assert client.put("/api/projects/p9999/geometry-checks", json=DEFAULTS).status_code == 404
