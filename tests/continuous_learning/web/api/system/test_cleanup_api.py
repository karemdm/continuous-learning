import threading

import numpy as np
from tests.continuous_learning.web.conftest import wait_for_job

from continuous_learning.core import threads
from continuous_learning.ml.catalog.weights import model_name, weights_path
from continuous_learning.ml.embeddings.embeddings import EmbeddingStore

WAIT = 60


def project_with_vectors(client, tmp_path, make_image):
    project = client.post("/api/projects", json={"name": "P"}).json()["id"]
    for n in range(3):
        make_image(tmp_path / "src" / f"{n}.jpg", seed=n)
    job = client.post(
        f"/api/projects/{project}/images/import-folder", json={"path": str(tmp_path / "src")}
    ).json()
    assert wait_for_job(client, job["id"])["state"] == "done"
    ids = list(client.app.state.images.load(project))
    vectors = np.eye(len(ids), 8, dtype=np.float32)
    EmbeddingStore(client.app.state.workspace.root, "fp1").add(ids, vectors)
    return project, ids


def test_the_weights_of_the_catalogue_come_with_the_model_name_in_both_languages(client):
    root = client.app.state.workspace.root
    components = client.app.state.components
    component = next(
        item for item in components.components.values() if weights_path(root, item, item.variants[0])
    )
    variant = component.variants[0]
    path = weights_path(root, component, variant)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    (path.parent / "other-net-12345678.bin").write_bytes(b"x")
    files = {item["name"]: item for item in client.get("/api/storage").json()["weights"]["files"]}
    assert files[path.name]["label"] == {
        language: model_name(component, variant, language) for language in ("pt", "en")
    }
    assert files["other-net-12345678.bin"]["label"] is None


def test_the_report_then_clearing_one_project_and_all(client, tmp_path, make_image):
    project, ids = project_with_vectors(client, tmp_path, make_image)
    data = client.get("/api/storage").json()
    assert data["busy"] is None and data["embeddings"]["vectors"] == 3
    assert data["embeddings"]["projects"] == [{"id": project, "name": "P", "vectors": 3, "bytes": 3 * 8 * 4}]
    assert data["weights"] == {"used": 0, "unused": 0, "files": [], "used_bytes": 0, "unused_bytes": 0}
    cleared = client.post("/api/storage/embeddings/clear", params={"project": project})
    assert (
        cleared.status_code == 200 and cleared.json()["kind"] == "embeddings" and cleared.json()["bytes"] > 0
    )
    assert client.get("/api/storage").json()["embeddings"]["vectors"] == 0
    assert list(client.app.state.images.load(project)) == ids  # the images stay
    EmbeddingStore(client.app.state.workspace.root, "fp1").add(ids, np.eye(3, 8, dtype=np.float32))
    assert client.post("/api/storage/embeddings/clear").json()["bytes"] > 0
    assert client.get("/api/storage").json()["embeddings"] == {
        "bytes": 0,
        "vectors": 0,
        "projects": [{"id": project, "name": "P", "vectors": 0, "bytes": 0}],
    }


def test_an_unknown_project_or_a_project_of_another_kind_is_refused_and_the_old_routes_are_gone(client):
    missing = client.post("/api/storage/embeddings/clear", params={"project": "p9"})
    assert missing.status_code == 404 and missing.json()["code"] == "project_not_found"
    other = client.post("/api/storage/thumbs/clear", params={"project": "p9"})
    assert (other.status_code, other.json()["code"]) == (422, "invalid_request")
    assert client.get("/api/cache").status_code == 404
    assert client.post("/api/cache/weights/clear").status_code == 404


def test_unused_weights_go_and_the_answer_says_how_much(client):
    folder = client.app.state.workspace.root / "cache" / "weights"
    folder.mkdir(parents=True)
    (folder / "net-big-12345678.bin").write_bytes(b"x" * 1000)
    data = client.get("/api/storage").json()["weights"]
    assert data["unused_bytes"] == 1000 and data["files"][0]["used"] is False and data["unused"] == 1
    assert client.get("/api/storage/weights").json() == data
    assert client.post("/api/storage/weights/clear").json() == {"kind": "weights", "bytes": 1000}
    assert list(folder.iterdir()) == []


def test_nothing_is_cleared_while_a_job_runs(client, tmp_path, make_image):
    project, _ = project_with_vectors(client, tmp_path, make_image)
    release = threading.Event()
    job = client.app.state.scheduler.submit(
        "ml_embed", lambda _context: release.wait(WAIT) and {}, project, {}
    )
    try:
        assert client.get("/api/storage").json()["busy"] == "ml_embed"
        for path in ("embeddings", "weights"):
            refused = client.post(f"/api/storage/{path}/clear")
            assert refused.status_code == 409 and refused.json()["code"] == "cache_busy"
            assert refused.json()["params"]["reason"] == "ml_embed"
        assert client.get("/api/storage").json()["embeddings"]["vectors"] == 3
    finally:
        release.set()
        wait_for_job(client, job.id)
    assert client.post("/api/storage/embeddings/clear").status_code == 200


def test_the_storage_report_names_the_folders_and_counts_their_files(client):
    data = client.get("/api/storage").json()
    assert set(data) == {"busy", "weights", "embeddings", "caches", "files", "paths"}
    assert set(data["files"]) == set(data["caches"])
    assert set(data["caches"]) == {"pip", "hub", "embeddings", "thumbs", "runs", "trash"}
    assert set(data["paths"]) == {"home", "weights", "pip", "hub", "embeddings", "thumbs", "runs", "trash"}
    root = str(client.app.state.workspace.root.resolve())
    assert data["paths"]["home"] == [root]
    assert all(path.startswith(root) for paths in data["paths"].values() for path in paths)


def test_a_kind_clears_only_its_own_cache(client):
    root = client.app.state.workspace.root
    for name in ("pip", "thumbs"):
        (root / "cache" / name).mkdir(parents=True)
        (root / "cache" / name / "f.bin").write_bytes(b"x")
    assert client.get("/api/storage").json()["caches"]["pip"] is True
    assert client.get("/api/storage").json()["files"]["thumbs"] == 1  # f.bin
    answer = client.post("/api/storage/pip/clear")
    assert answer.status_code == 200 and answer.json() == {"kind": "pip", "bytes": 1}
    assert client.get("/api/storage").json()["caches"] == {
        "pip": False,
        "hub": False,
        "embeddings": False,
        "thumbs": True,
        "runs": False,
        "trash": False,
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
        wait_for_job(client, job.id)


def test_deleting_a_project_for_good_clears_what_it_needed(client, tmp_path, make_image):
    project, ids = project_with_vectors(client, tmp_path, make_image)
    root = client.app.state.workspace.root
    folder = root / "cache" / "weights"
    folder.mkdir(parents=True)
    (folder / "net-big-12345678.bin").write_bytes(b"x" * 1000)
    thumb = client.app.state.images.thumb_path(ids[0])
    thumb.parent.mkdir(parents=True, exist_ok=True)
    thumb.write_bytes(b"t")
    assert client.delete(f"/api/projects/{project}?purge=true").status_code == 204
    assert list((root / "trash").glob("*")) == []
    assert not thumb.exists() and list(folder.iterdir()) == []
    assert EmbeddingStore(root, "fp1").ids() == set()


def test_a_plain_delete_keeps_the_trash_copy_and_the_caches(client, tmp_path, make_image):
    project, ids = project_with_vectors(client, tmp_path, make_image)
    root = client.app.state.workspace.root
    assert client.delete(f"/api/projects/{project}").status_code == 204
    assert len(list((root / "trash").glob("*"))) == 1
    assert EmbeddingStore(root, "fp1").ids() == set(ids)


def test_a_purge_is_refused_while_a_job_runs_and_deletes_nothing(client, tmp_path, make_image):
    project, _ = project_with_vectors(client, tmp_path, make_image)
    release = threading.Event()
    job = client.app.state.scheduler.submit(
        "ml_embed", lambda _context: release.wait(WAIT) and {}, "other", {}
    )
    try:
        refused = client.delete(f"/api/projects/{project}?purge=true")
        assert refused.status_code == 409 and refused.json()["code"] == "cache_busy"
        assert client.get(f"/api/projects/{project}").status_code == 200
    finally:
        release.set()
        wait_for_job(client, job.id)


def test_the_setting_that_clears_weights_after_learning_is_off_until_changed(client):
    assert client.get("/api/storage/settings").json() == {
        "clear_weights_after_learning": False,
        "learning_pace": "balanced",
        "job_max_minutes": 0,
    }
    changed = client.put("/api/storage/settings", json={"clear_weights_after_learning": True})
    assert changed.json() == {
        "clear_weights_after_learning": True,
        "learning_pace": "balanced",
        "job_max_minutes": 0,
    }
    assert client.get("/api/storage/settings").json() == {
        "clear_weights_after_learning": True,
        "learning_pace": "balanced",
        "job_max_minutes": 0,
    }
    assert client.put("/api/storage/settings", json={"other": 1}).status_code == 422
    assert client.put("/api/storage/settings", json={"job_max_minutes": 30}).json()["job_max_minutes"] == 30
    assert client.put("/api/storage/settings", json={"job_max_minutes": -1}).status_code == 422
    for body in ({"job_max_minutes": True}, {"clear_weights_after_learning": 1}):
        assert client.put("/api/storage/settings", json=body).status_code == 422


def test_verify_answers_what_it_checked(client):
    assert client.post("/api/storage/weights/verify", json={}).json() == {"checked": 0, "damaged": 0}


def test_the_learning_pace_changes_alone_and_refuses_an_unknown_value(client):
    try:
        changed = client.put("/api/storage/settings", json={"learning_pace": "fastest"}).json()
        assert changed == {
            "clear_weights_after_learning": False,
            "learning_pace": "fastest",
            "job_max_minutes": 0,
        }
        assert threads.pace() == "fastest"
        assert client.put("/api/storage/settings", json={"learning_pace": "turbo"}).status_code == 422
    finally:
        threads.set_pace("balanced")


def test_every_storage_route_has_a_response_model_in_the_schema(client):
    schema = client.get("/api/openapi.json").json()
    paths = schema["paths"]
    assert not [name for name in schema["components"]["schemas"] if "cleanup_api" in name]  # no name clashes
    wanted = {
        ("/api/storage", "get"): "StorageOut",
        ("/api/storage/settings", "get"): "StorageSettingsOut",
        ("/api/storage/settings", "put"): "StorageSettingsOut",
        ("/api/storage/weights/verify", "post"): "VerifyOut",
        ("/api/storage/{kind}/clear", "post"): "CacheClearOut",
    }
    for (path, method), model in wanted.items():
        answer = paths[path][method]["responses"]["200"]["content"]["application/json"]["schema"]
        assert answer.get("$ref", "").endswith(f"/{model}"), (path, method)


def test_emptying_the_trash_counts_the_image_files_it_frees(client, tmp_path, make_image):
    project, _ = project_with_vectors(client, tmp_path, make_image)
    store = client.app.state.images.store
    original = sum(item.stat().st_size for item in store.rglob("*") if item.is_file())
    assert original > 0
    assert client.delete(f"/api/projects/{project}").status_code == 204
    freed = client.post("/api/storage/trash/clear").json()["bytes"]
    assert not any(item.is_file() for item in store.rglob("*"))
    assert freed >= original
