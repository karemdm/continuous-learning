"""Tests of model_compare_api."""

from dataclasses import replace

import pytest
from tests.conftest import answer_of
from tests.continuous_learning.web.conftest import wait_for_job

from continuous_learning.labeling.boxes.boxes import BoxInput
from continuous_learning.labeling.classes.summaries import ClassImport, ObjectImport
from continuous_learning.ml.anomaly.compare_anomaly import write_reference_scores
from continuous_learning.ml.anomaly.learn_state import normal_class
from continuous_learning.ml.measure import compare_boxes_cache
from continuous_learning.ml.versions.models import reserve_number, version_card, write_card
from continuous_learning.projects.image_records import Candidate
from continuous_learning.projects.project_models import ANOMALY

TYPE = "/types/classification"


def project(client, tmp_path, fake_families, fake_components, make_colour):
    """Two classes of coloured images: 6 taught and 10 reference images each, 2 left alone."""
    state = client.app.state
    state.families, state.components = fake_families, fake_components
    pid = client.post("/api/projects", json={"name": "P"}).json()["id"]
    classes = [state.classes.add(pid, name).id for name in ("Red", "Blue")]
    paths = [
        make_colour(tmp_path / "src" / f"{kind}-{n}.png", kind, kind * 100 + n)
        for kind in (0, 1)
        for n in range(18)
    ]
    state.images.ingest(
        pid, [Candidate(path, path.name, "src") for path in paths], lambda *_: None, lambda: False
    )
    names = {record.name: image_id for image_id, record in state.images.load(pid).items()}
    for path in paths:
        kind, number = (int(part) for part in path.stem.split("-"))
        image_id = names[path.name]
        if number < 6:
            state.labels.set_class(pid, image_id, classes[kind], 0)
        elif number < 16:
            state.labels.import_references(pid, [ClassImport(image_id, classes[kind])], "measure_some")
    return pid


def train(client, pid, **body):
    response = client.post(f"/api/projects/{pid}{TYPE}/train", json={"device": "cpu", **body})
    assert response.status_code == 202, response.json()
    return wait_for_job(client, response.json()["id"])


def test_train_follow_make_current_predict_compare_and_export(
    client, tmp_path, fake_families, fake_components, colour_image, monkeypatch
):
    pid = project(client, tmp_path, fake_families, fake_components, colour_image)
    base = f"/api/projects/{pid}{TYPE}"
    first = train(client, pid, params={"epochs": 2})
    assert first["state"] == "done" and first["result"]["model"] == 1
    second = train(client, pid, variant="other", params={"epochs": 3, "seed": 1})
    assert second["result"]["model"] == 2
    runs = client.get(f"{base}/runs").json()["runs"]
    assert [run["model"] for run in runs] == [2, 1] and [len(run["history"]) for run in runs] == [3, 2]
    card = client.get(f"{base}/models/2").json()
    assert card["variant"] == "other" and card["params"]["seed"] == 1 and len(card["history"]) == 3
    assert client.get(f"{base}/models/current").json() == {"current": None, "job": None}
    assert client.post(f"{base}/predict", json={}).json()["code"] == "no_current_version"
    made = client.post(f"{base}/models/1/current").json()
    assert made["current"] == 1 and wait_for_job(client, made["job"]["id"])["result"]["suggested"] == 24
    assert client.get(f"{base}/models/current").json()["current"] == 1
    predicted = client.post(f"{base}/predict", json={"model": 1, "device": "cpu"})
    assert (
        predicted.status_code == 202
        and wait_for_job(client, predicted.json()["id"])["result"]["suggested"] == 24
    )
    compared = client.get(f"{base}/models/compare?a=1&b=2").json()
    assert compared["n"] == 20 and compared["verdict"] == "no_clear_difference"
    assert compared["a"]["model"] == 1 and compared["b"]["variant"] == "other"
    devices = client.app.state.devices
    probe = devices.get()
    lacking = replace(probe, modules={**probe.modules, "onnx": None})
    monkeypatch.setattr(devices, "get", lambda refresh=False: lacking)
    refused = client.post(f"{base}/models/1/export", json={"folder": str(tmp_path / "onnx")})
    assert refused.status_code == 409 and refused.json()["code"] == "export_not_installed"
    assert "install" in refused.json()["detail"] and "pip" not in refused.json()["detail"]


def test_refusals(client, tmp_path, fake_families, fake_components, colour_image):
    pid = project(client, tmp_path, fake_families, fake_components, colour_image)
    base = f"/api/projects/{pid}{TYPE}"
    assert (
        client.post(f"{base}/train", json={"family": "cls-memory-dinov2"}).json()["code"]
        == "family_not_trainable"
    )
    assert (
        client.post(f"{base}/train", json={"params": {"epochs": -1}}).json()["code"]
        == "family_param_out_of_range"
    )
    assert client.post(f"{base}/train", json={"family": "nothing"}).status_code == 404
    assert client.post(f"{base}/train", json={"colour": "red"}).status_code == 422
    assert client.get(f"{base}/models/3").json()["code"] == "model_not_found"
    assert client.post(f"{base}/models/3/current").status_code == 404
    assert client.get(f"{base}/models/compare?a=1&b=2").status_code == 404
    assert client.post(f"{base}/models/3/export", json={"folder": str(tmp_path / "x")}).status_code == 404
    assert client.get(f"/api/projects/{pid}/types/detection/runs").status_code == 404
    assert client.get(f"{base}/runs").json() == {"runs": [], "total": 0, "next": None}


def test_a_version_that_is_not_current_can_be_deleted_and_its_number_is_never_used_again(
    client, tmp_path, fake_families, fake_components, colour_image
):
    pid = project(client, tmp_path, fake_families, fake_components, colour_image)
    base = f"/api/projects/{pid}{TYPE}"
    for seed in range(3):
        assert train(client, pid, params={"epochs": 1, "seed": seed})["result"]["model"] == seed + 1
    made = client.post(f"{base}/models/1/current").json()
    wait_for_job(client, made["job"]["id"])
    impact = client.get(f"{base}/models/2/impact").json()
    assert impact["number"] == 2 and impact["current"] is False and impact["busy"] is None
    assert impact["examples"] == 12 and impact["answers"] == 24
    assert client.get(f"{base}/models/1/impact").json()["current"] is True
    refused = client.delete(f"{base}/models/1")
    assert refused.status_code == 409 and refused.json()["code"] == "model_is_current"
    assert client.delete(f"{base}/models/2").json()["deleted"] == 2
    assert [card["number"] for card in client.get(f"{base}/models").json()["models"]] == [3, 1]
    assert client.get(f"{base}/models/2").json()["code"] == "model_not_found"
    assert client.delete(f"{base}/models/2").status_code == 404
    assert client.get(f"{base}/models/compare?a=1&b=2").status_code == 404
    assert client.get(f"{base}/models/compare?a=1&b=3").status_code == 200
    assert client.get(f"{base}/models/compare?a=3&b=3").json()["code"] == "invalid_request"  # not with itself
    # the newest version goes too, and the next learning still gets a new number
    assert client.delete(f"{base}/models/3").status_code == 200
    assert train(client, pid, params={"epochs": 1})["result"]["model"] == 4
    assert [run["model"] for run in client.get(f"{base}/runs").json()["runs"]] == [4, 3, 2, 1]
    assert client.get(f"{base}/models/current").json()["current"] == 1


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
        answer_of(
            state.labels.import_box_reference_batch(
                pid, [ObjectImport(image_id, tuple(inputs), True)], "measure_all"
            )
        )
    return pid, ids


def test_detection_versions_are_compared_on_map50_from_a_job_then_from_the_cache(
    client, tmp_path, make_image, monkeypatch
):
    pid, _ = boxes_project(client, tmp_path, make_image)
    base = f"/api/projects/{pid}{BOXES}"
    for _ in range(2):
        response = client.post(f"{base}/train", json={"family": "fake-detect", "device": "cpu"})
        assert wait_for_job(client, response.json()["id"])["state"] == "done"
    monkeypatch.setattr(compare_boxes_cache, "BUDGET_SECONDS", 0.0)
    queued = client.get(f"{base}/models/compare", params={"a": 1, "b": 2})
    if queued.status_code == 202:  # over the budget: the client follows the job and asks again
        job = queued.json()["job"]
        assert job["kind"] == "ml_compare" and job["params"]["a"] == 1 and job["params"]["b"] == 2
        assert wait_for_job(client, job["id"])["state"] == "done"
    monkeypatch.setattr(compare_boxes_cache, "BUDGET_SECONDS", 2.0)
    answered = client.get(f"{base}/models/compare", params={"a": 1, "b": 2})
    assert answered.status_code == 200
    result = answered.json()
    assert result["primary"] == "map50" and result["verdict"] in (
        "better",
        "worse",
        "no_clear_difference",
        "not_enough_data",
    )
    assert result["a"]["model"] == 1 and result["b"]["model"] == 2 and result["n"]["images"] > 0
    assert {"groups", "subset", "recall", "discordant", "only_in"} <= set(result)
    measure = version_card(client.app.state.projects.path_of(pid), "detection", 1)["measure"]
    assert result["a"]["recall"] == pytest.approx(measure["recall"]["value"], abs=1e-3)  # as Measure
    if result["verdict"] != "not_enough_data":
        assert result["a"]["map50"] == pytest.approx(measure["map50"]["value"], abs=1e-3)
    again = client.get(f"{base}/models/compare", params={"a": 1, "b": 2})
    assert again.json() == result  # from the cache, no new job
    jobs = [job for job in client.get("/api/jobs").json()["jobs"] if job["kind"] == "ml_compare"]
    assert len(jobs) <= 1
    current = client.get(f"{base}/models/current").json()
    assert current["current"] is None or current["current"] in (1, 2)  # comparing never makes one current
    missing = client.get(f"{base}/models/compare", params={"a": 1, "b": 9})
    assert missing.status_code == 404 and missing.json()["code"] == "model_not_found"


def test_anomaly_versions_are_compared_on_the_image_auroc(client, tmp_path, colour_image):
    state = client.app.state
    pid = client.post("/api/projects", json={"name": "Parts"}).json()["id"]
    state.projects.add_type(pid, ANOMALY)
    classes = state.projects.get(pid).classes_of(ANOMALY)
    normal = normal_class(state.projects.get(pid))
    defect = next(item.id for item in classes if not item.reserved)
    paths = [colour_image(tmp_path / "src" / f"{n}.png", n % 2, n) for n in range(24)]
    state.images.ingest(
        pid, [Candidate(path, path.name, "src") for path in paths], lambda *_: None, lambda: False
    )
    ids = sorted(state.images.load(pid))
    for index, image_id in enumerate(ids):
        state.labels.import_references(
            pid,
            [ClassImport(image_id, defect if index % 2 else normal)],
            "measure_some",
            annotation_type=ANOMALY,
        )
    project_dir = state.projects.path_of(pid)
    for scale in (0.0, 1.0):
        number = reserve_number(project_dir)
        write_card(project_dir, number, {"type": ANOMALY, "family": "ano-anomalydino"})
        scores = {image_id: (index % 2) * scale + 0.01 * index for index, image_id in enumerate(ids)}
        write_reference_scores(project_dir, number, scores)
    answer = client.get(f"/api/projects/{pid}/types/{ANOMALY}/models/compare", params={"a": 1, "b": 2})
    assert answer.status_code == 200, answer.json()
    result = answer.json()
    assert result["primary"] == "auroc" and result["verdict"] == "better" and result["n"] == 24
    assert result["b"]["auroc"] == 1.0 and [side["n"] for side in result["sides"]] == [12, 12]


def test_a_multi_label_version_is_never_compared_with_one_of_one_class_per_image(
    client, tmp_path, fake_families, fake_components, colour_image
):
    pid = project(client, tmp_path, fake_families, fake_components, colour_image)
    project_dir = client.app.state.projects.path_of(pid)
    for multi in (False, True):
        number = reserve_number(project_dir)
        write_card(
            project_dir,
            number,
            {"type": "classification", "family": "cls-memory-dinov2", "multi_label": multi},
        )
    answer = client.get(f"/api/projects/{pid}{TYPE}/models/compare", params={"a": 1, "b": 2})
    assert answer.status_code == 409
    assert answer.json()["params"]["reason"] == "different_labels"
