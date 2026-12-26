"""Rejections change a suggestion, never a label, the support or the measure.

A rejection says "not this class here" about one image. The next suggestion of that image skips the class,
but the examples the model learns from and the numbers measured on the images kept to measure are the same
with and without rejections: the measure reads the answers of the model, never the masked suggestions, and a
rejection is never an example.
"""

import time

import pytest
from fastapi.testclient import TestClient

from continuous_learning.core.config import Settings
from continuous_learning.labeling.classes.review import ReviewOp
from continuous_learning.labeling.classes.summaries import ClassImport
from continuous_learning.web.app import create_app

TYPE = "types/classification"
WAIT = 60


def poll(client, job_id):
    deadline = time.monotonic() + WAIT
    while time.monotonic() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["state"] in ("done", "failed", "cancelled"):
            return job
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} did not end")


def learn(client, pid):
    queued = client.post(
        f"/api/projects/{pid}/{TYPE}/learn", json={"component": "fakenet", "again": True}
    ).json()
    job = poll(client, queued["id"])
    if job["kind"] == "ml_embed":
        job = poll(client, job["result"]["next_job"])
    assert job["state"] == "done", job
    return job["result"]


@pytest.fixture
def setup(tmp_path, make_image, fake_components):
    app = create_app(Settings(workspace=tmp_path / "ws", port=8096, language="en"))
    with TestClient(app, base_url="http://127.0.0.1:8096") as client:
        app.state.components = fake_components
        pid = client.post("/api/projects", json={"name": "P"}).json()["id"]
        for name in ("A", "B", "C"):
            client.post(f"/api/projects/{pid}/{TYPE}/classes", json={"name": name})
        for number in range(16):
            make_image(tmp_path / "src" / f"{number}.jpg", seed=number, size=(60, 40))
        job = client.post(f"/api/projects/{pid}/images/import-folder", json={"path": str(tmp_path / "src")})
        assert poll(client, job.json()["id"])["state"] == "done"
        ids = [item["id"] for item in client.get(f"/api/projects/{pid}/images").json()["items"]]
        for number, class_id in enumerate(("c001", "c002", "c003")):
            client.post(
                f"/api/projects/{pid}/{TYPE}/labels/bulk",
                json={"image_ids": ids[number * 2 : number * 2 + 2], "class_id": class_id},
            )
        labels = client.app.state.labels
        for image_id, class_id in zip(ids[12:], ("c001", "c002", "c003", "c001"), strict=True):
            labels.import_references(pid, [ClassImport(image_id, class_id)], "measure_all")
        yield client, pid, ids


def test_rejections_change_neither_the_support_nor_the_measure(setup):
    client, pid, ids = setup
    before = learn(client, pid)
    labels = client.app.state.labels
    for image_id in ids[6:12]:
        record = labels.get(pid, image_id)
        labels.review(pid, image_id, record.rev, [ReviewOp("s1", "reject")])
    after = learn(client, pid)
    assert after["support"] == before["support"] and after["per_class"] == before["per_class"]
    assert after["measure"] == before["measure"]
    cards = client.get(f"/api/projects/{pid}/{TYPE}/models").json()["models"]
    assert cards[0]["support"]["fingerprint"] == cards[1]["support"]["fingerprint"]
    assert cards[0]["rejections"] == 6 and cards[1]["rejections"] == 0
    for image_id in ids[6:12]:  # never a label: the images stay without one
        assert labels.get(pid, image_id).class_label is None


def test_the_card_and_the_label_list_count_the_same_levels_after_rejections(setup):
    client, pid, ids = setup
    learn(client, pid)
    labels = client.app.state.labels
    for image_id in ids[6:12]:
        record = labels.get(pid, image_id)
        labels.review(pid, image_id, record.rev, [ReviewOp("s1", "reject")])
    result = learn(client, pid)
    card = client.get(f"/api/projects/{pid}/{TYPE}/models").json()["models"][0]
    _, page = labels.list_images(pid, "all", 0, 1000)
    shown = {"likely": 0, "uncertain": 0, "dont_know": 0}
    for _, entry in page:
        # the card counts only what a person can review: images kept to measure are left out
        if entry is not None and entry.class_id is None and entry.reference is None and entry.level in shown:
            shown[entry.level] += 1
    assert {level: card["suggested"][level] for level in shown} == shown
    assert result["levels"] == shown
    assert card["rejections"] == 6
