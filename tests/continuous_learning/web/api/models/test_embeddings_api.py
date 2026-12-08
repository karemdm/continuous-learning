import sys
import time
from pathlib import Path

from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.envs.devices import Probe, core_cpu

WAIT = 60


def poll(client, job_id):
    deadline = time.monotonic() + WAIT
    while time.monotonic() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["state"] in ("done", "failed", "cancelled"):
            return job
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} did not end")


def project_with_images(client, tmp_path, make_image, count=4):
    project = client.post("/api/projects", json={"name": "P"}).json()["id"]
    for n in range(count):
        make_image(tmp_path / "src" / f"{n}.jpg", seed=n)
    job = client.post(
        f"/api/projects/{project}/images/import-folder", json={"path": str(tmp_path / "src")}
    ).json()
    assert poll(client, job["id"])["state"] == "done"
    return project


def test_embed_then_read_counts_and_groups(client, tmp_path, make_image, fake_components):
    client.app.state.components = fake_components
    project = project_with_images(client, tmp_path, make_image)
    assert client.get(f"/api/projects/{project}/ml/groups").json() == {
        "computed": False,
        "summary": {},
        "by_image": {},
    }
    before = client.get(f"/api/projects/{project}/ml/embeddings?component=fakenet").json()
    assert (before["images"], before["embedded"], before["missing"], before["bytes_on_disk"]) == (4, 0, 4, 0)
    assert before["weights"]["cached"] is True and before["weights"]["bytes"] is None
    assert before["groups"] is None and before["variant"] == "tiny" and before["size"] == 56
    response = client.post(f"/api/projects/{project}/ml/embed", json={"component": "fakenet"})
    assert response.status_code == 202 and response.json()["kind"] == "ml_embed"
    job = poll(client, response.json()["id"])
    assert job["state"] == "done", job
    after = client.get(f"/api/projects/{project}/ml/embeddings?component=fakenet").json()
    assert (after["embedded"], after["missing"]) == (4, 0) and after["bytes_on_disk"] > 0
    assert after["groups"]["images"] == 4
    groups = client.get(f"/api/projects/{project}/ml/groups").json()
    assert groups["computed"] is True and len(groups["by_image"]) == 4
    other_size = client.get(f"/api/projects/{project}/ml/embeddings?component=fakenet&size=112").json()
    assert other_size["missing"] == 4 and other_size["extractor_fp"] != after["extractor_fp"]


def test_without_consent_the_size_and_licence_come_back(client, tmp_path, component_kit):
    weights = {
        "file": "m.bin",
        "repo": "o/n",
        "revision": "a" * 40,
        "sha256": "b" * 64,
        "bytes": 2_000_000,
        "licence": "Apache-2.0",
    }
    client.app.state.components = Components((component_kit.write(tmp_path / "c", weights),))
    project = client.post("/api/projects", json={"name": "P"}).json()["id"]
    status = client.get(f"/api/projects/{project}/ml/embeddings?component=fakenet").json()
    assert status["weights"] == {
        **status["weights"],
        "cached": False,
        "bytes": 2_000_000,
        "revision": "a" * 40,
    }
    response = client.post(f"/api/projects/{project}/ml/embed", json={"component": "fakenet"})
    assert response.status_code == 409
    body = response.json()
    assert body["code"] == "weights_consent_required" and body["params"]["mb"] == 2


def test_refusals(client, monkeypatch):
    # an ML Python without the modules of the backbone, whatever is installed where the tests run
    bare = Probe(python=str(Path(sys.executable)), ok=True, devices=(core_cpu(),), modules={})
    monkeypatch.setattr(client.app.state.devices, "get", lambda refresh=False: bare)
    project = client.post("/api/projects", json={"name": "P"}).json()["id"]
    assert client.post("/api/projects/p9999/ml/embed", json={}).status_code == 404
    assert client.post(f"/api/projects/{project}/ml/embed", json={"component": "x"}).json()["code"] == (
        "component_not_found"
    )
    assert (
        client.post(f"/api/projects/{project}/ml/embed", json={"size": 225}).json()["code"]
        == "invalid_request"
    )
    assert client.post(f"/api/projects/{project}/ml/embed", json={"threshold": 0.1}).json()["code"] == (
        "invalid_request"
    )
    # the real backbone is refused before anything is queued
    refused = client.post(f"/api/projects/{project}/ml/embed", json={"consent": True})
    assert refused.status_code == 409 and refused.json()["code"] == "component_not_installed"
    assert client.get("/api/projects/p9999/ml/groups").status_code == 404
    status = client.get(f"/api/projects/{project}/ml/embeddings").json()
    assert status["component"] == "dinov2" and status["weights"]["licence"] == "Apache-2.0"
