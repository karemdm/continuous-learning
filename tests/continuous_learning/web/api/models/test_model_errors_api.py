"""Tests of model_errors_api."""

from tests.continuous_learning.web.api.models.conftest import BOXES, boxes_project
from tests.continuous_learning.web.conftest import wait_for_job


def test_the_errors_layer_of_label_compares_the_answer_with_the_boxes_drawn(client, tmp_path, make_image):
    pid, ids = boxes_project(client, tmp_path, make_image)
    base = f"/api/projects/{pid}{BOXES}"
    response = client.post(f"{base}/train", json={"family": "fake-detect", "device": "cpu"})
    assert wait_for_job(client, response.json()["id"])["state"] == "done"
    blind = client.get(f"{base}/models/1/image-errors/{ids[8]}").json()
    assert blind["available"] is False and blind["image"] is None and blind["saved_threshold"] == 0.3
    alone = ids[20]
    assert client.get(f"{base}/models/1/image-errors/{alone}").json()["available"] is False  # drew no box
    classes = client.get(f"{base}/models/1").json()["classes"]
    drawn = [{"class_id": classes[0], "bbox": [0.7, 0.7, 0.2, 0.2]}]
    body = {"rev": 0, "boxes": drawn, "complete": True}
    assert client.put(f"{base}/labels/{alone}/boxes", json=body).status_code == 200
    row = client.get(f"{base}/models/1/image-errors/{alone}").json()["image"]
    assert row["reference"][0]["bbox"] == [0.7, 0.7, 0.2, 0.2] and "score" not in str(row)
    assert {error["kind"] for error in row["errors"]} <= {
        "extra",
        "duplicate",
        "wrong_class",
        "poor_fit",
        "missed",
    }
    assert client.get(f"{base}/models/9/image-errors/{alone}").status_code == 404
