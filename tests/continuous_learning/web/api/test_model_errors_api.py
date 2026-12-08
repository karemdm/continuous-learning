"""Tests of model_errors_api."""

import time

from continuous_learning.data.media.image_records import Candidate
from continuous_learning.labeling.boxes.boxes import BoxInput

WAIT = 60


def poll(client, job_id):
    deadline = time.monotonic() + WAIT
    while time.monotonic() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["state"] in ("done", "failed", "cancelled"):
            return job
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} did not end")


BOXES = "/types/detection"


SHAPES = ([0.1, 0.1, 0.3, 0.3], [0.55, 0.5, 0.35, 0.4])


def boxes_project(client, tmp_path, make_image):
    """A detection project: 8 images with a box of each class (complete), 12 with reference boxes, 2 alone."""
    state = client.app.state
    pid = client.post("/api/projects", json={"name": "Boxes", "types": ["detection"]}).json()["id"]
    classes = [state.classes.add(pid, name, annotation_type="detection").id for name in ("Scratch", "Dent")]
    paths = [make_image(tmp_path / "src" / f"{n}.jpg", seed=n, size=(80, 60)) for n in range(22)]
    state.images.ingest(
        pid, [Candidate(path, path.name, "src") for path in paths], lambda *_: None, lambda: False
    )
    names = {record.name: image_id for image_id, record in state.images.load(pid).items()}
    ids = [names[f"{n}.jpg"] for n in range(22)]
    boxes = [{"class_id": class_id, "bbox": bbox} for class_id, bbox in zip(classes, SHAPES, strict=True)]
    for image_id in ids[:8]:
        body = {"rev": 0, "boxes": boxes, "complete": True}
        assert client.put(f"/api/projects/{pid}{BOXES}/labels/{image_id}/boxes", json=body).status_code == 200
    for image_id in ids[8:20]:
        inputs = [BoxInput(None, item["class_id"], item["bbox"]) for item in boxes]
        state.labels.import_box_reference(pid, image_id, inputs, True, "measure_all")
    return pid, ids


def test_the_errors_layer_of_label_compares_the_answer_with_the_boxes_drawn(client, tmp_path, make_image):
    pid, ids = boxes_project(client, tmp_path, make_image)
    base = f"/api/projects/{pid}{BOXES}"
    response = client.post(f"{base}/train", json={"family": "fake-detect", "device": "cpu"})
    assert poll(client, response.json()["id"])["state"] == "done"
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
