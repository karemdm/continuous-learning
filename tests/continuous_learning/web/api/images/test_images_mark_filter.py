"""Tests of the flag and check filters of the images list."""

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


def listed(client, pid, query):
    answer = client.get(f"/api/projects/{pid}/images?{query}").json()
    return [item["id"] for item in answer["items"]], answer["total"]


def test_the_list_filters_by_flag_and_carries_it(client, pid, ids):
    client.post(f"/api/projects/{pid}/flags/add", json={"ids": [ids[1]], "note": "blurry"})
    assert listed(client, pid, "flagged=true") == ([ids[1]], 1)
    assert listed(client, pid, "flagged=false") == ([ids[0], ids[2]], 2)
    items = client.get(f"/api/projects/{pid}/images").json()["items"]
    assert [item["flag"] and item["flag"]["note"] for item in items] == [None, "blurry", None]
    assert items[1]["flag"]["at"]


def test_the_list_filters_by_check_and_carries_its_time(client, pid, ids):
    for image_id in ids[:2]:
        url = f"/api/projects/{pid}/types/classification/labels/{image_id}"
        client.put(url, json={"class_id": "c001", "rev": 0})
    client.post(f"/api/projects/{pid}/types/classification/checked/add", json={"ids": [ids[0]]})
    assert listed(client, pid, "checked=true") == ([ids[0]], 1)
    assert listed(client, pid, "checked=false&state=labeled") == ([ids[1]], 1)
    items = client.get(f"/api/projects/{pid}/images").json()["items"]
    assert items[0]["checked_at"] and items[1]["checked_at"] is None


def test_not_checked_lists_the_labeled_images_its_chip_counts(client, pid, ids):
    url = f"/api/projects/{pid}/types/classification/labels/{ids[0]}"
    client.put(url, json={"class_id": "c001", "rev": 0})
    counts = client.get(f"/api/projects/{pid}/types/classification/marks").json()
    assert counts["not_checked"] == 1
    assert listed(client, pid, "checked=false") == ([ids[0]], 1)
    assert listed(client, pid, "checked=false&state=all") == ([ids[0]], 1)


def test_the_marks_compose_with_the_other_filters(client, pid, ids):
    client.post(f"/api/projects/{pid}/flags/add", json={"ids": ids[:2]})
    client.post(f"/api/projects/{pid}/tags/add", json={"ids": ids[1:], "tag": "night"})
    assert listed(client, pid, "flagged=true&tag=night") == ([ids[1]], 1)
    assert listed(client, pid, f"flagged=true&ids={ids[2]},{ids[0]}") == ([ids[0]], 1)
    assert client.get(f"/api/projects/{pid}/images?flagged=maybe").status_code == 422


def test_the_list_filters_by_geometry_issues_without_the_ignored_ones(client, pid, ids):
    client.post(f"/api/projects/{pid}/types", json={"type": "detection"})
    bolt = client.post(f"/api/projects/{pid}/types/detection/classes", json={"name": "Bolt"}).json()["id"]
    url = f"/api/projects/{pid}/types/detection"
    for image_id, bbox in zip(
        ids, ([0.1, 0.2, 0.02, 0.02], [0.2, 0.2, 0.3, 0.3], [0.5, 0.5, 0.02, 0.02]), strict=True
    ):
        client.put(
            f"{url}/labels/{image_id}/boxes", json={"rev": 0, "boxes": [{"class_id": bolt, "bbox": bbox}]}
        )
    assert listed(client, pid, "type=detection&geometry_issues=true") == ([ids[0], ids[2]], 2)
    assert listed(client, pid, "type=detection&geometry_issues=false") == ([ids[1]], 1)
    client.post(f"{url}/geometry-issues/ignore", json={"image_id": ids[2], "object_id": "o1"})
    assert listed(client, pid, "type=detection&geometry_issues=true") == ([ids[0]], 1)
    client.post(f"/api/projects/{pid}/flags/add", json={"ids": [ids[1]]})
    assert listed(client, pid, "type=detection&geometry_issues=true&flagged=true") == ([], 0)


def test_the_list_filters_by_open_notes_of_its_type(client, pid, ids):
    url = f"/api/projects/{pid}/types/classification/notes"
    client.post(url, json={"image": ids[0], "text": "look again"})
    client.post(url, json={"image": ids[2], "text": "blurry"})
    client.post(f"{url}/2/resolve", json={})
    assert listed(client, pid, "open_notes=true") == ([ids[0]], 1)
    assert listed(client, pid, "open_notes=false") == ([ids[1], ids[2]], 2)
    marks = client.get(f"/api/projects/{pid}/types/classification/marks").json()
    assert marks["open_notes"] == 1
