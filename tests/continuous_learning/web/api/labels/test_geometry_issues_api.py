"""Tests of the routes of the geometry checks."""

import base64
from functools import partial

import numpy as np
import pytest

from continuous_learning.labeling.shapes.mask_pixels import encode_png
from continuous_learning.web.api.labels import geometry_issues_api

WAIT = 10


@pytest.fixture
def pid(client):
    project = client.post("/api/projects", json={"name": "Parts"}).json()["id"]
    client.post(f"/api/projects/{project}/types/classification/classes", json={"name": "Rose"})
    client.post(f"/api/projects/{project}/types", json={"type": "detection"})
    client.post(f"/api/projects/{project}/types", json={"type": "segmentation"})
    for name in ("Bolt", "Nut"):
        client.post(f"/api/projects/{project}/types/detection/classes", json={"name": name})
    client.post(f"/api/projects/{project}/types/segmentation/classes", json={"name": "Cell"})
    return project


@pytest.fixture
def ids(client, pid, tmp_path, make_image):
    folder = tmp_path / "photos"
    for number in range(3):
        make_image(folder / f"{number}.jpg", seed=number, size=(80, 60))
    queued = client.post(f"/api/projects/{pid}/images/import-folder", json={"path": str(folder)}).json()
    client.app.state.scheduler.wait(queued["id"], WAIT)
    items = client.get(f"/api/projects/{pid}/images").json()["items"]
    return [item["id"] for item in items]


def boxes_url(pid):
    return f"/api/projects/{pid}/types/detection"


def put_boxes(client, pid, image_id, boxes):
    saved = client.put(f"{boxes_url(pid)}/labels/{image_id}/boxes", json={"rev": 0, "boxes": boxes})
    assert saved.status_code == 200, saved.json()
    return saved.json()


def issues(client, pid, annotation_type="detection", **params):
    answer = client.get(f"/api/projects/{pid}/types/{annotation_type}/geometry-issues", params=params)
    assert answer.status_code == 200
    return answer.json()


def test_the_boxes_of_an_image_give_their_issues_with_the_numbers(client, pid, ids):
    put_boxes(
        client,
        pid,
        ids[0],
        [
            {"class_id": "c002", "bbox": [0.1, 0.1, 0.4, 0.4]},
            {"class_id": "c002", "bbox": [0.1, 0.1, 0.4, 0.4]},
            {"class_id": "c002", "bbox": [0.0, 0.7, 0.02, 0.02]},
        ],
    )
    put_boxes(client, pid, ids[1], [{"class_id": "c002", "bbox": [0.2, 0.2, 0.3, 0.3]}])
    answer = issues(client, pid)
    assert answer["image_count"] == 1 and answer["issue_count"] == 2
    assert answer["limits"] == {
        "min_area": 0.0005,
        "duplicate_iou": 0.9,
        "island_pixels": 16,
        "island_count": 5,
    }
    [image] = answer["images"]
    assert image["image_id"] == ids[0]
    found = [(item["object_id"], item["kind"], item["ignored"]) for item in image["issues"]]
    assert found == [("o3", "tiny", False), ("o2", "duplicate", False)]  # o3 on the edge is no finding
    assert image["issues"][1]["values"] == {"other": "o1", "iou": 1.0}


def test_the_thresholds_are_parameters_and_a_wrong_one_is_refused(client, pid, ids):
    put_boxes(client, pid, ids[0], [{"class_id": "c002", "bbox": [0.2, 0.2, 0.05, 0.05]}])
    assert issues(client, pid)["issue_count"] == 0
    answer = issues(client, pid, min_area=0.01)
    assert answer["limits"]["min_area"] == 0.01 and answer["images"][0]["issues"][0]["kind"] == "tiny"
    url = f"/api/projects/{pid}/types/detection/geometry-issues"
    assert client.get(url, params={"min_area": 2}).status_code == 422
    assert client.get(url, params={"island_count": 0}).status_code == 422


def test_ignoring_an_object_hides_its_issues_and_it_can_be_taken_back(client, pid, ids):
    put_boxes(client, pid, ids[0], [{"class_id": "c002", "bbox": [0.0, 0.7, 0.02, 0.02]}])
    base = f"{boxes_url(pid)}/geometry-issues"
    body = {"image_id": ids[0], "object_id": "o1"}
    assert client.post(base + "/ignore", json=body).json() == {"changed": True}
    assert client.post(base + "/ignore", json=body).json() == {"changed": False}
    assert issues(client, pid)["images"] == []
    shown = issues(client, pid, include_ignored="true")
    assert shown["issue_count"] == 1 and {item["ignored"] for item in shown["images"][0]["issues"]} == {True}
    assert client.post(base + "/unignore", json=body).json() == {"changed": True}
    assert client.post(base + "/unignore", json=body).json() == {"changed": False}
    assert issues(client, pid)["issue_count"] == 1


def test_ignoring_never_changes_the_label(client, pid, ids):
    before = put_boxes(client, pid, ids[0], [{"class_id": "c002", "bbox": [0.0, 0.7, 0.02, 0.02]}])
    base = f"{boxes_url(pid)}/geometry-issues"
    client.post(base + "/ignore", json={"image_id": ids[0], "object_id": "o1"})
    assert client.get(f"{boxes_url(pid)}/labels/{ids[0]}").json() == before


def test_ignore_refuses_an_unknown_image_type_or_object(client, pid, ids):
    put_boxes(client, pid, ids[0], [{"class_id": "c002", "bbox": [0.1, 0.1, 0.3, 0.3]}])
    base = f"{boxes_url(pid)}/geometry-issues"
    assert client.post(base + "/ignore", json={"image_id": ids[0], "object_id": "o9"}).status_code == 422
    assert client.post(base + "/ignore", json={"image_id": "nope", "object_id": "o1"}).status_code == 404
    assert client.post(base + "/unignore", json={"image_id": "nope", "object_id": "o1"}).status_code == 404
    assert client.post(base + "/ignore", json={"image_id": ids[0]}).status_code == 422
    other = f"/api/projects/{pid}/types/nothing/geometry-issues"
    assert client.get(other).status_code == 404
    assert client.get("/api/projects/p9999/types/detection/geometry-issues").status_code == 404


def test_an_ignore_belongs_to_its_type_and_goes_with_the_image(client, pid, ids):
    put_boxes(client, pid, ids[0], [{"class_id": "c002", "bbox": [0.0, 0.7, 0.02, 0.02]}])
    body = {"image_id": ids[0], "object_id": "o1"}
    client.post(f"{boxes_url(pid)}/geometry-issues/ignore", json=body)
    assert {
        key: set(objects)
        for key, objects in client.app.state.geometry_ignores.ignored(pid, "detection").items()
    } == {ids[0]: {"o1"}}
    assert client.request("DELETE", f"/api/projects/{pid}/images", json={"ids": [ids[0]]}).status_code == 200
    assert client.app.state.geometry_ignores.ignored(pid, "detection") == {}


def test_polygons_and_masks_of_a_segmentation_label_are_checked(client, pid, ids):
    bits = np.zeros((60, 80), dtype=bool)
    bits[5:30, 5:40] = True
    for number in range(6):
        bits[45, 2 + 3 * number] = True
    png = base64.b64encode(encode_png(bits)).decode()
    bow = [[0.1, 0.1], [0.9, 0.9], [0.9, 0.1], [0.1, 0.9]]
    shapes = [
        {"class_id": "c004", "kind": "polygon", "points": bow},
        {"class_id": "c004", "kind": "mask", "png": png},
    ]
    url = f"/api/projects/{pid}/types/segmentation/labels/{ids[0]}/shapes"
    saved = client.put(url, json={"rev": 0, "shapes": shapes})
    assert saved.status_code == 200, saved.json()
    [image] = issues(client, pid, "segmentation")["images"]
    assert [(item["object_id"], item["kind"]) for item in image["issues"]] == [
        ("o1", "self_intersection"),
        ("o2", "islands"),
    ]
    assert image["issues"][1]["values"]["tiny"] == 6
    assert issues(client, pid, "segmentation", island_count=7)["issue_count"] == 1


def test_the_thresholds_of_the_settings_are_used_unless_a_query_gives_one(client, pid, ids):
    put_boxes(client, pid, ids[0], [{"class_id": "c002", "bbox": [0.2, 0.2, 0.1, 0.1]}])
    assert issues(client, pid)["issue_count"] == 0
    limits = {
        "min_area": 0.05,
        "duplicate_iou": 0.9,
        "island_pixels": 16,
        "island_count": 5,
    }
    client.put(f"/api/projects/{pid}/geometry-checks", json=limits)
    answer = issues(client, pid)
    assert answer["issue_count"] == 1 and answer["limits"]["min_area"] == 0.05
    assert issues(client, pid, min_area=0.001)["issue_count"] == 0


def test_one_image_lists_its_issues_with_the_ignored_ones_marked(client, pid, ids):
    put_boxes(
        client,
        pid,
        ids[0],
        [
            {"class_id": "c002", "bbox": [0.1, 0.1, 0.4, 0.4]},
            {"class_id": "c002", "bbox": [0.1, 0.1, 0.4, 0.4]},
        ],
    )
    url = f"{boxes_url(pid)}/geometry-issues"
    client.post(f"{url}/ignore", json={"image_id": ids[0], "object_id": "o2"})
    answer = client.get(f"{url}/{ids[0]}").json()
    assert answer["image_id"] == ids[0]
    assert [(item["object_id"], item["kind"], item["ignored"]) for item in answer["issues"]] == [
        ("o2", "duplicate", True)
    ]
    assert client.get(f"{url}/{ids[1]}").json() == {"image_id": ids[1], "issues": []}
    assert client.get(f"{url}/i9999").status_code == 404


def test_the_issues_follow_the_task_and_job_asked_for(client, pid, ids):
    twins = [{"class_id": "c002", "bbox": [0.1, 0.1, 0.4, 0.4]}] * 2
    put_boxes(client, pid, ids[0], twins)
    put_boxes(client, pid, ids[2], twins)
    base = f"/api/projects/{pid}"
    task = client.post(f"{base}/tasks/from-images", json={"image_ids": ids, "job_size": 2}).json()["id"]
    assert issues(client, pid)["image_count"] == 2
    assert issues(client, pid, task=task)["image_count"] == 2
    second = issues(client, pid, task=task, job=2)
    assert second["image_count"] == 1 and second["images"][0]["image_id"] == ids[2]
    url = f"{base}/types/detection/geometry-issues"
    assert client.get(url, params={"job": 1}).status_code == 422


def test_the_issues_come_by_page_with_the_counts_of_all(client, pid, ids):
    twins = [{"class_id": "c002", "bbox": [0.1, 0.1, 0.4, 0.4]}] * 2
    for image_id in ids:
        put_boxes(client, pid, image_id, twins)
    page = issues(client, pid, offset=1, limit=1)
    assert [item["image_id"] for item in page["images"]] == [ids[1]]
    assert page["image_count"] == 3 and page["issue_count"] == 3
    counts = issues(client, pid, limit=0)
    assert counts["images"] == [] and counts["image_count"] == 3


def record_only(real, asked, *args):
    asked.append(args[-1])  # the images to look at
    return real(*args)


def test_a_task_limits_the_images_read_not_only_the_answer(client, pid, ids, monkeypatch):
    base = f"/api/projects/{pid}"
    task = client.post(f"{base}/tasks/from-images", json={"image_ids": ids[:1]}).json()["id"]
    asked = []
    spy = partial(record_only, geometry_issues_api.shown_issues, asked)
    monkeypatch.setattr(geometry_issues_api, "shown_issues", spy)
    issues(client, pid, task=task)
    assert asked == [{ids[0]}]
