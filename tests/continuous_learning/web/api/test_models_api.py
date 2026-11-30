import time

from continuous_learning.data.images import Candidate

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
    client, tmp_path, fake_families, fake_components, colour_image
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
    refused = client.post(f"{base}/models/1/export", json={"folder": str(tmp_path / "onnx")})
    assert refused.status_code == 409 and refused.json()["code"] == "export_not_installed"
    assert '-m pip install ".[onnx]"' in refused.json()["detail"]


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
    assert client.get(f"{base}/runs").json() == {"runs": []}
