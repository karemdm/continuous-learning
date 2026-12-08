import threading
import time
from dataclasses import replace

from continuous_learning.data.media.image_records import Candidate
from continuous_learning.labeling.boxes.boxes import BoxInput
from continuous_learning.labeling.shapes.shapes import POLYGON, ShapeInput
from continuous_learning.ml.anomaly_learn import normal_class
from continuous_learning.ml.compare_anomaly import write_reference_scores
from continuous_learning.ml.models import reserve_number, write_card
from continuous_learning.projects.project_models import ANOMALY
from continuous_learning.web.api import models_api

WAIT = 60
TYPE = "/types/classification"
COLOURS = ((200, 40, 40), (40, 40, 200))


def poll(client, job_id):
    deadline = time.monotonic() + WAIT
    while time.monotonic() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["state"] in ("done", "failed", "cancelled"):
            return job
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} did not end")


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
            state.labels.import_reference(pid, image_id, classes[kind], "measure_some")
    return pid


def train(client, pid, **body):
    response = client.post(f"/api/projects/{pid}{TYPE}/train", json={"device": "cpu", **body})
    assert response.status_code == 202, response.json()
    return poll(client, response.json()["id"])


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
    assert client.post(f"{base}/predict", json={}).json()["code"] == "model_not_current"
    made = client.post(f"{base}/models/1/current").json()
    assert made["current"] == 1 and poll(client, made["job"]["id"])["result"]["suggested"] == 24
    assert client.get(f"{base}/models/current").json()["current"] == 1
    predicted = client.post(f"{base}/predict", json={"model": 1, "device": "cpu"})
    assert predicted.status_code == 202 and poll(client, predicted.json()["id"])["result"]["suggested"] == 24
    compared = client.get(f"{base}/models/compare?a=1&b=2").json()
    assert compared["n"] == 20 and compared["verdict"] == "no_clear_difference"
    assert compared["a"]["model"] == 1 and compared["b"]["variant"] == "other"
    devices = client.app.state.devices
    probe = devices.get()
    lacking = replace(probe, modules={**probe.modules, "onnx": None})
    monkeypatch.setattr(devices, "get", lambda refresh=False: lacking)
    refused = client.post(f"{base}/models/1/export", json={"folder": str(tmp_path / "onnx")})
    assert refused.status_code == 409 and refused.json()["code"] == "export_not_installed"
    assert "README" in refused.json()["detail"] and "pip" not in refused.json()["detail"]


def test_refusals(client, tmp_path, fake_families, fake_components, colour_image):
    pid = project(client, tmp_path, fake_families, fake_components, colour_image)
    base = f"/api/projects/{pid}{TYPE}"
    assert (
        client.post(f"{base}/train", json={"family": "cls-memory-dinov2"}).json()["code"]
        == "family_not_trainable"
    )
    assert (
        client.post(f"{base}/train", json={"params": {"epochs": -1}}).json()["code"]
        == "family_params_invalid"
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
    poll(client, made["job"]["id"])
    impact = client.get(f"{base}/models/2/impact").json()
    assert impact["number"] == 2 and impact["current"] is False and impact["busy"] is None
    assert impact["examples"] == 12 and impact["answers"] == 24 and impact["bytes"] > 0
    assert client.get(f"{base}/models/1/impact").json()["current"] is True
    refused = client.delete(f"{base}/models/1")
    assert refused.status_code == 409 and refused.json()["code"] == "model_is_current"
    assert client.delete(f"{base}/models/2").json()["deleted"] == 2
    assert [card["number"] for card in client.get(f"{base}/models").json()["models"]] == [3, 1]
    assert client.get(f"{base}/models/2").json()["code"] == "model_not_found"
    assert client.delete(f"{base}/models/2").status_code == 404
    assert client.get(f"{base}/models/compare?a=1&b=2").status_code == 404
    assert client.get(f"{base}/models/compare?a=1&b=3").status_code == 200
    # the newest version goes too, and the next learning still gets a new number
    assert client.delete(f"{base}/models/3").status_code == 200
    assert train(client, pid, params={"epochs": 1})["result"]["model"] == 4
    assert [run["model"] for run in client.get(f"{base}/runs").json()["runs"]] == [4, 3, 2, 1]
    assert client.get(f"{base}/models/current").json()["current"] == 1


def test_a_version_that_a_job_uses_is_refused_with_the_reason(
    client, tmp_path, fake_families, fake_components, colour_image
):
    pid = project(client, tmp_path, fake_families, fake_components, colour_image)
    base = f"/api/projects/{pid}{TYPE}"
    train(client, pid, params={"epochs": 1})
    train(client, pid, params={"epochs": 1})
    release = threading.Event()
    job = client.app.state.scheduler.submit(
        "ml_predict",
        lambda _context: release.wait(WAIT) and {},
        pid,
        {"type": "classification", "model": 2},
    )
    try:
        assert client.get(f"{base}/models/2/impact").json()["busy"] == "ml_predict"
        refused = client.delete(f"{base}/models/2")
        assert refused.status_code == 409 and refused.json()["code"] == "model_in_use"
        assert refused.json()["params"]["reason"] == "ml_predict"
        assert client.get(f"{base}/models/1/impact").json()["busy"] is None
    finally:
        release.set()
        poll(client, job.id)
    assert client.delete(f"{base}/models/2").status_code == 200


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


def test_detection_learns_suggests_and_is_reviewed_box_by_box(client, tmp_path, make_image):
    pid, ids = boxes_project(client, tmp_path, make_image)
    base = f"/api/projects/{pid}{BOXES}"
    refused = client.post(f"{base}/train", json={"device": "cpu"})
    assert refused.status_code == 422 and refused.json()["code"] == "family_not_trainable"
    response = client.post(f"{base}/train", json={"family": "fake-detect", "device": "cpu"})
    assert response.status_code == 202, response.json()
    job = poll(client, response.json()["id"])
    assert job["state"] == "done", job
    card = client.get(f"{base}/models/1").json()
    assert card["type"] == "detection" and card["counts"]["instances"] == 16
    listed = client.get(f"{base}/models").json()
    assert [item["number"] for item in listed["models"]] == [1]
    assert listed["state"]["unit"] == "boxes" and listed["state"]["per_class"] == dict.fromkeys(
        listed["models"][0]["classes"], 8
    )
    assert card["measure"]["status"] == "measured" and card["measure"]["n"]["instances"] == 24
    made = client.post(f"{base}/models/1/current").json()
    assert card["suggested"]["n"] == 2  # the training wrote them: no version was current
    assert poll(client, made["job"]["id"])["result"]["suggested"] == 0
    alone = ids[20]
    label = client.get(f"{base}/labels/{alone}").json()
    assert label["suggestions"] and {item["kind"] for item in label["suggestions"]} == {"box"}
    assert all(item["level"] in ("likely", "uncertain") for item in label["suggestions"])
    held_image = client.get(f"{base}/labels/{ids[8]}").json()
    assert held_image["has_reference"] and held_image["suggestions"] == []  # kept to measure: still blind
    shown = client.get(f"{base}/suggestions/{ids[8]}", params={"include_reference": True}).json()
    assert shown["has_suggestion"]  # "Show suggestion" is the way to see it
    first = label["suggestions"][0]
    review = {"rev": label["rev"], "ops": [{"id": first["id"], "action": "accept"}]}
    accepted = client.post(f"{base}/suggestions/{alone}/review", json=review).json()
    assert accepted["objects"][0]["source"] == "confirmed" and accepted["objects"][0]["from"]["model"] == 1
    undone = client.post(f"{base}/suggestions/{alone}/undo", json={"rev": accepted["rev"]}).json()
    assert undone["objects"] == [] and undone["suggestions"][0]["id"] == first["id"]
    held = client.get(f"{base}/labels/summary").json()["suggestions"]
    assert held["held_back"] == 12  # the reference images stay blind
    predicted = client.post(f"{base}/predict", json={"device": "cpu"})
    assert predicted.status_code == 202 and poll(client, predicted.json()["id"])["state"] == "done"


MASKS = "/types/segmentation"
TRIANGLE = ((0.1, 0.1), (0.5, 0.1), (0.3, 0.5))


def masks_project(client, tmp_path, make_image):
    """A segmentation project: 6 images with a polygon of each class (complete), 2 alone."""
    state = client.app.state
    pid = client.post("/api/projects", json={"name": "Masks", "types": ["segmentation"]}).json()["id"]
    classes = [
        state.classes.add(pid, name, annotation_type="segmentation").id for name in ("Scratch", "Dent")
    ]
    paths = [make_image(tmp_path / "src" / f"{n}.jpg", seed=n, size=(80, 60)) for n in range(8)]
    state.images.ingest(
        pid, [Candidate(path, path.name, "src") for path in paths], lambda *_: None, lambda: False
    )
    names = {record.name: image_id for image_id, record in state.images.load(pid).items()}
    ids = [names[f"{n}.jpg"] for n in range(8)]
    shapes = [ShapeInput(None, class_id, POLYGON, points=TRIANGLE) for class_id in classes]
    for image_id in ids[:6]:
        state.labels.set_shapes(pid, image_id, shapes, 0, annotation_type="segmentation", complete=True)
    return pid, ids


def test_segmentation_learns_is_made_current_and_predicts_through_the_routes(client, tmp_path, make_image):
    pid, ids = masks_project(client, tmp_path, make_image)
    base = f"/api/projects/{pid}{MASKS}"
    before = client.get(f"{base}/models").json()
    assert before["models"] == [] and before["state"]["unit"] == "objects" and before["state"]["can_learn"]
    refused = client.post(f"{base}/train", json={"family": "fake-detect", "device": "cpu"})
    assert refused.status_code == 422 and refused.json()["code"] == "family_not_trainable"
    response = client.post(f"{base}/train", json={"family": "fake-instance", "device": "cpu"})
    assert response.status_code == 202, response.json()
    assert poll(client, response.json()["id"])["state"] == "done"
    listed = client.get(f"{base}/models").json()
    card = listed["models"][0]
    assert (card["output"], card["provides_scores"], card["type"]) == (
        "instance_masks",
        False,
        "segmentation",
    )
    assert listed["state"]["latest"] == 1 and listed["state"]["per_class"] == dict.fromkeys(
        card["classes"], 6
    )
    made = client.post(f"{base}/models/1/current").json()
    assert made["current"] == 1 and made["job"]["kind"] == "ml_predict"
    assert poll(client, made["job"]["id"])["result"]["suggested"] == 2
    label = client.get(f"{base}/labels/{ids[7]}").json()
    assert label["suggestions"] and {item["kind"] for item in label["suggestions"]} == {"mask"}
    predicted = client.post(f"{base}/predict", json={"device": "cpu"})
    assert predicted.status_code == 202 and poll(client, predicted.json()["id"])["state"] == "done"
    assert client.get(f"{base}/models/current").json()["current"] == 1


def test_measuring_a_segmentation_version_again_is_a_job_that_replaces_its_measure(
    client, tmp_path, make_image
):
    pid, ids = masks_project(client, tmp_path, make_image)
    base = f"/api/projects/{pid}{MASKS}"
    response = client.post(f"{base}/train", json={"family": "fake-instance", "device": "cpu"})
    assert poll(client, response.json()["id"])["state"] == "done"
    assert "measured_again" not in client.get(f"{base}/models/1").json()
    again = client.post(f"{base}/models/1/measure", json={"device": "cpu"})
    assert again.status_code == 202 and again.json()["kind"] == "ml_measure"
    assert poll(client, again.json()["id"])["state"] == "done"
    assert client.get(f"{base}/models/1").json()["measured_again"]
    assert client.post(f"{base}/models/9/measure", json={"device": "cpu"}).status_code == 404


def test_detection_versions_are_compared_on_map50_from_a_job_then_from_the_cache(
    client, tmp_path, make_image, monkeypatch
):
    pid, _ = boxes_project(client, tmp_path, make_image)
    base = f"/api/projects/{pid}{BOXES}"
    for _ in range(2):
        response = client.post(f"{base}/train", json={"family": "fake-detect", "device": "cpu"})
        assert poll(client, response.json()["id"])["state"] == "done"
    monkeypatch.setattr(models_api, "BUDGET_SECONDS", 0.0)
    queued = client.get(f"{base}/models/compare", params={"a": 1, "b": 2})
    if queued.status_code == 202:  # over the budget: the client follows the job and asks again
        job = queued.json()["job"]
        assert job["kind"] == "ml_compare" and job["params"]["a"] == 1 and job["params"]["b"] == 2
        assert poll(client, job["id"])["state"] == "done"
    monkeypatch.setattr(models_api, "BUDGET_SECONDS", 2.0)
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
    again = client.get(f"{base}/models/compare", params={"a": 1, "b": 2})
    assert again.json() == result  # from the cache, no new job
    jobs = [job for job in client.get("/api/jobs").json()["jobs"] if job["kind"] == "ml_compare"]
    assert len(jobs) <= 1
    current = client.get(f"{base}/models/current").json()
    assert current["current"] is None or current["current"] in (1, 2)  # comparing never makes one current
    missing = client.get(f"{base}/models/compare", params={"a": 1, "b": 9})
    assert missing.status_code == 404 and missing.json()["code"] == "model_not_found"


def test_the_errors_of_a_detection_version_are_read_only_and_never_go_under_the_saved_threshold(
    client, tmp_path, make_image
):
    pid, _ = boxes_project(client, tmp_path, make_image)
    base = f"/api/projects/{pid}{BOXES}"
    response = client.post(f"{base}/train", json={"family": "fake-detect", "device": "cpu"})
    assert poll(client, response.json()["id"])["state"] == "done"
    page = client.get(f"{base}/models/1/errors").json()
    assert page["saved_threshold"] == page["threshold"] == 0.3
    assert set(page["counts_by_kind"]) == {"extra", "duplicate", "wrong_class", "poor_fit", "missed"}
    assert page["total"] == len(page["images"]) <= 12 and "score" not in str(page)
    assert client.get(f"{base}/models/1/errors").json()["looked"] == page["looked"]  # recorded once
    looking = client.get(f"{base}/models/1/errors", params={"threshold": 0.1, "kind": "missed", "limit": 2})
    assert looking.json()["threshold"] == 0.3 and len(looking.json()["images"]) <= 2
    assert client.get(f"{base}/models/1/errors", params={"sort": "best"}).status_code == 422
    (client.app.state.projects.path_of(pid) / "models" / "m1" / "answers.json").unlink()
    gone = client.get(f"{base}/models/1/errors")
    assert gone.status_code == 409 and gone.json()["code"] == "errors_not_available"
    other = client.post("/api/projects", json={"name": "Classes", "types": ["classification"]}).json()["id"]
    assert client.get(f"/api/projects/{other}/types/classification/models/1/errors").status_code == 422


def test_runs_are_paged_by_number_and_a_version_links_back_to_its_run(client, tmp_path, make_image):
    pid, _ = boxes_project(client, tmp_path, make_image)
    base = f"/api/projects/{pid}{BOXES}"
    for _ in range(3):
        response = client.post(f"{base}/train", json={"family": "fake-detect", "device": "cpu"})
        assert poll(client, response.json()["id"])["state"] == "done"
    page = client.get(f"{base}/runs", params={"limit": 2}).json()
    assert page["total"] == 3 and [run["seq"] for run in page["runs"]] == [3, 2] and page["next"] == 2
    assert page["runs"][0]["kind"] == "finetune" and page["runs"][0]["measure"]["status"] == "measured"
    rest = client.get(f"{base}/runs", params={"limit": 2, "before": page["next"]}).json()
    assert [run["seq"] for run in rest["runs"]] == [1] and rest["next"] is None
    job = page["runs"][0]["job"]
    one = client.get(f"{base}/runs/{job}").json()
    assert one["seq"] == 3 and "history" in one and one["model_exists"] is True
    assert client.get(f"{base}/runs/j9999").status_code == 404
    card = client.get(f"{base}/models/{one['model']}").json()
    assert card["run"] == {"job": job, "seq": 3}
    listed = client.get(f"{base}/models").json()["models"]
    assert {item["number"]: item["run"]["seq"] for item in listed} == {3: 3, 2: 2, 1: 1}


def test_measuring_a_detection_version_again_is_a_job_that_shows_the_new_numbers(
    client, tmp_path, make_image
):
    pid, ids = boxes_project(client, tmp_path, make_image)
    base = f"/api/projects/{pid}{BOXES}"
    response = client.post(f"{base}/train", json={"family": "fake-detect", "device": "cpu"})
    assert poll(client, response.json()["id"])["state"] == "done"
    assert client.get(f"{base}/models/1").json()["measure"]["n"]["images"] == 12
    again = client.post(f"{base}/models/1/measure", json={"device": "cpu"})
    assert again.status_code == 202 and again.json()["kind"] == "ml_measure"
    assert poll(client, again.json()["id"])["state"] == "done"
    card = client.get(f"{base}/models/1").json()
    assert card["measure"]["n"]["images"] == 12 and card["measured_again"]
    assert client.post(f"{base}/models/9/measure", json={"device": "cpu"}).status_code == 404
    other = client.post("/api/projects", json={"name": "Classes", "types": ["classification"]}).json()["id"]
    assert (
        client.post(f"/api/projects/{other}/types/classification/models/1/measure", json={}).status_code
        == 422
    )


def test_the_errors_are_cached_until_the_reference_or_the_answers_change(
    client, tmp_path, make_image, monkeypatch
):
    pid, ids = boxes_project(client, tmp_path, make_image)
    base = f"/api/projects/{pid}{BOXES}"
    response = client.post(f"{base}/train", json={"family": "fake-detect", "device": "cpu"})
    assert poll(client, response.json()["id"])["state"] == "done"
    reads = []
    original = models_api.detect.reference_boxes
    monkeypatch.setattr(models_api.detect, "reference_boxes", lambda *a: reads.append(1) or original(*a))
    first = client.get(f"{base}/models/1/errors").json()
    client.get(f"{base}/models/1/errors", params={"sort": "missed", "threshold": 0.9})
    assert len(reads) == 1  # filters and sort reuse the view
    inputs = [
        BoxInput(None, cid, bbox)
        for cid, bbox in zip(client.get(f"{base}/models/1").json()["classes"], SHAPES, strict=True)
    ]
    client.app.state.labels.import_box_reference(pid, ids[8], inputs[:1], True, "measure_all")
    assert client.get(f"{base}/models/1/errors").json()["total"] >= 0 and len(reads) == 2
    assert first["looked"]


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


def test_the_review_rounds_start_empty(client, tmp_path, fake_families, fake_components, colour_image):
    pid = project(client, tmp_path, fake_families, fake_components, colour_image)
    assert client.get(f"/api/projects/{pid}{TYPE}/review/rounds").json() == {"rounds": []}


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
        state.labels.import_reference(
            pid, image_id, defect if index % 2 else normal, "measure_some", annotation_type=ANOMALY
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


def test_the_anomaly_state_asks_the_normal_images_of_the_chosen_family(client):
    pid = client.post("/api/projects", json={"name": "N", "types": [ANOMALY]}).json()["id"]
    url = f"/api/projects/{pid}/types/{ANOMALY}/models"
    default = client.get(url).json()["state"]
    assert default["can_learn"] is False and default["reason"] == "need_normal" and default["needed"] == 1
    dino = client.get(url, params={"family": "ano-anomalydino"}).json()["state"]
    assert dino["can_learn"] is False and dino["min_classes"] == 1
    prompts = client.get(url, params={"family": "ano-winclip"}).json()["state"]
    assert prompts["can_learn"] is True and prompts["reason"] is None and prompts["min_classes"] == 0
    unknown = client.get(url, params={"family": "ano-nothing"}).json()["state"]
    assert unknown["can_learn"] is False and unknown["needed"] == 1


def test_the_state_of_boxes_says_whether_boxes_can_be_derived_and_a_derived_card_can_be_stale(client):
    state = client.app.state
    pid = client.post("/api/projects", json={"name": "D", "types": ["detection", "segmentation"]}).json()[
        "id"
    ]
    boxes = state.classes.add(pid, "Scratch", annotation_type="detection").id
    url = f"/api/projects/{pid}{BOXES}/models"
    assert client.get(url).json()["state"]["derived"] == {
        "available": False,
        "reason": "no_version",
        "model": None,
    }
    regions = state.classes.add(pid, "Stain", annotation_type="segmentation").id
    region_card = {
        "type": "segmentation",
        "family": "sem-memory-dense",
        "variant": "vits14",
        "params": {},
        "classes": [regions],
        "artefact": {"kind": "head", "files": ["weights/head.npz"]},
        "support": {"n": 0, "per_class": {}},
    }
    write_card(state.projects.path_of(pid), 1, region_card)
    assert client.get(url).json()["state"]["derived"]["reason"] == "no_common_class"
    renamed = state.classes.add(pid, "Scratch", annotation_type="segmentation").id
    assert renamed
    found = client.get(url).json()["state"]["derived"]
    assert found == {"available": True, "reason": None, "model": 1}
    card = {
        "type": "detection",
        "family": "det-derived-regions",
        "variant": "components",
        "params": {},
        "classes": [boxes],
        "artefact": {"kind": "none", "files": []},
        "support": {"n": 0, "per_class": {}},
        "source": {"type": "segmentation", "model": 1, "family": "sem-memory-dense"},
    }
    write_card(state.projects.path_of(pid), 2, card)
    listed = client.get(url).json()["models"]
    assert listed[0]["stale"] is False and listed[0]["source"]["model"] == 1
    write_card(state.projects.path_of(pid), 3, region_card)
    assert client.get(url).json()["models"][0]["stale"] is True
