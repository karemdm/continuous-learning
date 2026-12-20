import time
from concurrent.futures import ThreadPoolExecutor

from continuous_learning.ml.embeddings.unknown_report import ignored_ids
from continuous_learning.projects.image_records import Candidate

WAIT = 60
PARALLEL = 16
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


def test_the_unknown_report_counts_dont_know_per_batch_and_ignore_leaves_images_out(
    client, tmp_path, fake_families, fake_components, colour_image
):
    pid = project(client, tmp_path, fake_families, fake_components, colour_image)
    base = f"/api/projects/{pid}{TYPE}"
    assert client.get(f"{base}/unknown").json()["model"] is None
    train(client, pid)
    state = client.app.state
    alone = [
        image_id
        for image_id in state.images.load(pid)
        if state.labels.get(pid, image_id).class_label is None
        and image_id not in state.labels.reference_ids(pid, "classification")
    ]
    guesses = [
        (
            image_id,
            {"class": "c001", "score": 0.1, "level": "dont_know", "margin": 0.0, "model": 1, "run": "j1"},
        )
        for image_id in alone
    ]
    state.labels.suggest_many(pid, guesses)
    report = client.get(f"{base}/unknown").json()
    assert report["model"] == 1 and report["unknown"] == len(alone) > 0 and report["ignored"] == 0
    assert report["clusters"] == []  # fewer than 5 images are alike: none is offered
    assert [item["batch"] for item in report["batches"]] == ["src"]
    assert report["batches"][0]["others"] is None and report["batches"][0]["different"] is False
    hidden = client.post(f"{base}/unknown/ignore", json={"image_ids": [alone[0], "nope"]})
    assert hidden.json() == {"image_ids": [alone[0]]}
    assert client.get(f"{base}/unknown").json()["ignored"] == 1
    client.post(f"{base}/unknown/ignore", json={"image_ids": [alone[0]], "undo": True})
    assert client.get(f"{base}/unknown").json()["ignored"] == 0
    assert client.post(f"{base}/unknown/ignore", json={"image_ids": []}).status_code == 422


def test_images_ignored_in_parallel_are_all_kept(
    client, tmp_path, fake_families, fake_components, colour_image
):
    pid = project(client, tmp_path, fake_families, fake_components, colour_image)
    chosen = sorted(client.app.state.images.load(pid))[:PARALLEL]
    url = f"/api/projects/{pid}{TYPE}/unknown/ignore"
    with ThreadPoolExecutor(max_workers=PARALLEL) as pool:
        answers = list(pool.map(lambda item: client.post(url, json={"image_ids": [item]}), chosen))
    assert all(answer.status_code == 200 for answer in answers)
    assert ignored_ids(client.app.state.images.projects.path_of(pid)) == set(chosen)
