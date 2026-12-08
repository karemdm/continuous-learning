import threading
import time

import numpy as np

from continuous_learning.ml.embeddings.embeddings import EmbeddingStore

WAIT = 60


def poll(client, job_id):
    deadline = time.monotonic() + WAIT
    while time.monotonic() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["state"] in ("done", "failed", "cancelled"):
            return job
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} did not end")


def project_with_vectors(client, tmp_path, make_image):
    project = client.post("/api/projects", json={"name": "P"}).json()["id"]
    for n in range(3):
        make_image(tmp_path / "src" / f"{n}.jpg", seed=n)
    job = client.post(
        f"/api/projects/{project}/images/import-folder", json={"path": str(tmp_path / "src")}
    ).json()
    assert poll(client, job["id"])["state"] == "done"
    ids = list(client.app.state.images.load(project))
    vectors = np.eye(len(ids), 8, dtype=np.float32)
    EmbeddingStore(client.app.state.workspace.root, "fp1").add(ids, vectors)
    return project, ids


def test_the_report_then_clearing_one_project_and_all(client, tmp_path, make_image):
    project, ids = project_with_vectors(client, tmp_path, make_image)
    data = client.get("/api/cache").json()
    assert data["busy"] is None and data["embeddings"]["vectors"] == 3
    assert data["embeddings"]["projects"] == [{"id": project, "name": "P", "vectors": 3, "bytes": 3 * 8 * 4}]
    assert data["weights"] == {"files": [], "used_bytes": 0, "unused_bytes": 0}
    cleared = client.post("/api/cache/embeddings/clear", json={"project": project})
    assert cleared.status_code == 200 and cleared.json()["bytes"] > 0
    assert client.get("/api/cache").json()["embeddings"]["vectors"] == 0
    assert list(client.app.state.images.load(project)) == ids  # the images stay
    EmbeddingStore(client.app.state.workspace.root, "fp1").add(ids, np.eye(3, 8, dtype=np.float32))
    assert client.post("/api/cache/embeddings/clear", json={}).json()["bytes"] > 0
    assert client.get("/api/cache").json()["embeddings"] == {
        "bytes": 0,
        "vectors": 0,
        "projects": [{"id": project, "name": "P", "vectors": 0, "bytes": 0}],
    }


def test_an_unknown_project_or_field_is_refused(client):
    missing = client.post("/api/cache/embeddings/clear", json={"project": "p9"})
    assert missing.status_code == 404 and missing.json()["code"] == "project_not_found"
    assert client.post("/api/cache/embeddings/clear", json={"all": True}).status_code == 422


def test_unused_weights_go_and_the_answer_says_how_much(client):
    folder = client.app.state.workspace.root / "cache" / "weights"
    folder.mkdir(parents=True)
    (folder / "net-big-12345678.bin").write_bytes(b"x" * 1000)
    data = client.get("/api/cache").json()["weights"]
    assert data["unused_bytes"] == 1000 and data["files"][0]["used"] is False
    assert client.post("/api/cache/weights/clear").json() == {"bytes": 1000, "files": 1}
    assert list(folder.iterdir()) == []


def test_nothing_is_cleared_while_a_job_runs(client, tmp_path, make_image):
    project, _ = project_with_vectors(client, tmp_path, make_image)
    release = threading.Event()
    job = client.app.state.scheduler.submit(
        "ml_embed", lambda _context: release.wait(WAIT) and {}, project, {}
    )
    try:
        assert client.get("/api/cache").json()["busy"] == "ml_embed"
        for path, body in (("embeddings", {}), ("weights", None)):
            refused = client.post(f"/api/cache/{path}/clear", json=body)
            assert refused.status_code == 409 and refused.json()["code"] == "cache_busy"
            assert refused.json()["params"]["reason"] == "ml_embed"
        assert client.get("/api/cache").json()["embeddings"]["vectors"] == 3
    finally:
        release.set()
        poll(client, job.id)
    assert client.post("/api/cache/embeddings/clear", json={}).status_code == 200


def test_the_storage_report_has_no_size_and_no_path(client):
    data = client.get("/api/storage").json()
    assert set(data) == {"busy", "weights", "caches"}
    assert set(data["caches"]) == {"pip", "hub", "embeddings", "thumbs"}
    assert "bytes" not in str(data) and str(client.app.state.workspace.root) not in str(data)


def test_a_kind_clears_only_its_own_cache(client):
    root = client.app.state.workspace.root
    for name in ("pip", "thumbs"):
        (root / "cache" / name).mkdir(parents=True)
        (root / "cache" / name / "f.bin").write_bytes(b"x")
    assert client.get("/api/storage").json()["caches"]["pip"] is True
    answer = client.post("/api/storage/pip/clear")
    assert answer.status_code == 200 and answer.json() == {"kind": "pip"}
    assert client.get("/api/storage").json()["caches"] == {
        "pip": False,
        "hub": False,
        "embeddings": False,
        "thumbs": True,
    }


def test_a_kind_outside_the_allowlist_is_refused(client):
    assert client.post("/api/storage/projects/clear").status_code == 422
    assert client.post("/api/storage/..%2Fprojects/clear").status_code in (404, 422)


def test_clearing_a_cache_waits_for_the_jobs(client):
    gate = threading.Event()
    job = client.app.state.scheduler.submit("ml_embed", lambda _context: gate.wait(WAIT) and {}, None, {})
    try:
        refused = client.post("/api/storage/thumbs/clear")
        assert refused.status_code == 409 and refused.json()["code"] == "cache_busy"
    finally:
        gate.set()
        poll(client, job.id)
