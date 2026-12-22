"""Tests of own_checks: a label the person made on the Label screen counts as checked."""

import pytest

WAIT = 10


@pytest.fixture
def pid(client):
    project = client.post("/api/projects", json={"name": "Flowers"}).json()["id"]
    for name in ("Rose", "Tulip"):
        client.post(f"/api/projects/{project}/types/classification/classes", json={"name": name})
    assert client.post(f"/api/projects/{project}/types", json={"type": "detection"}).status_code == 201
    client.post(f"/api/projects/{project}/types/detection/classes", json={"name": "Bud"})
    return project


@pytest.fixture
def ids(client, pid, tmp_path, make_image):
    folder = tmp_path / "photos"
    for number in range(3):
        make_image(folder / f"{number}.jpg", seed=number, size=(80, 60))
    queued = client.post(f"/api/projects/{pid}/images/import-folder", json={"path": str(folder)}).json()
    client.app.state.scheduler.wait(queued["id"], WAIT)
    return [item["id"] for item in client.get(f"/api/projects/{pid}/images").json()["items"]]


def not_checked(client, pid, annotation_type):
    return client.get(f"/api/projects/{pid}/types/{annotation_type}/marks").json()["not_checked"]


def test_a_class_picked_on_the_label_screen_is_checked_but_a_plain_write_is_not(client, pid, ids):
    url = f"/api/projects/{pid}/types/classification/labels"
    assert client.put(f"{url}/{ids[0]}", json={"class_id": "c001", "rev": 0}).status_code == 200
    assert not_checked(client, pid, "classification") == 1
    assert (
        client.put(f"{url}/{ids[1]}", json={"class_id": "c001", "rev": 0, "via": "click"}).status_code == 200
    )
    assert not_checked(client, pid, "classification") == 1
    assert client.put(f"{url}/{ids[0]}", json={"class_id": "c002", "rev": 1, "via": "key"}).status_code == 200
    assert not_checked(client, pid, "classification") == 0


def test_a_change_after_the_check_makes_the_label_unchecked_again(client, pid, ids):
    url = f"/api/projects/{pid}/types/classification/labels/{ids[0]}"
    client.put(url, json={"class_id": "c001", "rev": 0, "via": "click"})
    assert not_checked(client, pid, "classification") == 0
    client.put(url, json={"class_id": "c002", "rev": 1})
    assert not_checked(client, pid, "classification") == 1


def test_marking_boxes_complete_checks_the_label(client, pid, ids):
    url = f"/api/projects/{pid}/types/detection/labels/{ids[0]}/boxes"
    marks = f"/api/projects/{pid}/types/detection/marks"
    box = {"class_id": "c003", "bbox": [0.1, 0.1, 0.5, 0.5]}
    assert client.put(url, json={"rev": 0, "boxes": [box]}).status_code == 200
    assert client.get(marks).json()["labeled"] == 0  # in progress: nothing to check yet
    assert client.put(url, json={"rev": 1, "boxes": [box], "complete": True}).status_code == 200
    counts = client.get(marks).json()
    assert (counts["labeled"], counts["checked"], counts["not_checked"]) == (1, 1, 0)
