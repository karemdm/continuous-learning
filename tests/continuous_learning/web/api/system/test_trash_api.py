"""Routes of the trash of deleted projects."""

import threading

from tests.continuous_learning.web.conftest import wait_for_job


def project_with_images(client, tmp_path, make_image, name, seeds):
    project = client.post("/api/projects", json={"name": name}).json()["id"]
    folder = tmp_path / name
    for seed in seeds:
        make_image(folder / f"{seed}.jpg", seed=seed)
    job = client.post(f"/api/projects/{project}/images/import-folder", json={"path": str(folder)}).json()
    assert wait_for_job(client, job["id"])["state"] == "done"
    return project


WAIT = 60


def store_files(client):
    root = client.app.state.workspace.root
    return sorted(path.name for path in (root / "store").rglob("*") if path.is_file())


def test_list_restore_and_delete_for_good(client, tmp_path, make_image):
    keep = project_with_images(client, tmp_path, make_image, "Keep", [1])
    gone = project_with_images(client, tmp_path, make_image, "Gone", [1, 2])
    assert len(store_files(client)) == 2
    assert client.get("/api/trash").json() == {"projects": [], "busy": None}
    assert client.delete(f"/api/projects/{gone}").status_code == 204
    listed = client.get("/api/trash").json()["projects"]
    assert [(item["project_id"], item["name"]) for item in listed] == [(gone, "Gone")]
    assert set(listed[0]) == {"id", "project_id", "name", "deleted_at"}  # no size
    restored = client.post(f"/api/trash/{listed[0]['id']}/restore")
    assert restored.status_code == 200 and restored.json() == {"id": gone, "name": "Gone"}
    assert client.get(f"/api/projects/{gone}").status_code == 200
    client.delete(f"/api/projects/{gone}")
    copy = client.get("/api/trash").json()["projects"][0]["id"]
    assert client.delete(f"/api/trash/{copy}").status_code == 204
    assert client.get("/api/trash").json() == {"projects": [], "busy": None}
    assert len(store_files(client)) == 1  # the image Keep lists stays
    assert len(client.app.state.images.load(keep)) == 1


def test_empty_the_trash_frees_the_store_and_unknown_copies_are_404(client, tmp_path, make_image):
    for name in ("A", "B"):
        client.delete(f"/api/projects/{project_with_images(client, tmp_path, make_image, name, [3])}")
    assert client.get("/api/storage").json()["caches"]["trash"] is True
    assert client.post("/api/storage/trash/clear").json()["kind"] == "trash"
    assert client.get("/api/trash").json() == {"projects": [], "busy": None} and store_files(client) == []
    assert client.get("/api/storage").json()["caches"]["trash"] is False
    missing = client.post("/api/trash/p0009-20260101T000000000000/restore")
    assert missing.status_code == 404 and missing.json()["code"] == "trash_copy_not_found"
    assert client.delete("/api/trash/nothing").status_code == 404


def test_a_restore_into_a_taken_name_is_a_conflict(client):
    first = client.post("/api/projects", json={"name": "Same"}).json()["id"]
    client.delete(f"/api/projects/{first}")
    client.post("/api/projects", json={"name": "Same"})
    copy = client.get("/api/trash").json()["projects"][0]["id"]
    answer = client.post(f"/api/trash/{copy}/restore")
    assert answer.status_code == 409 and answer.json()["code"] == "name_taken"


def test_a_restore_can_name_the_project_when_its_name_is_taken(client):
    first = client.post("/api/projects", json={"name": "Same"}).json()["id"]
    client.delete(f"/api/projects/{first}")
    client.post("/api/projects", json={"name": "Same"})
    copy = client.get("/api/trash").json()["projects"][0]["id"]
    assert client.post(f"/api/trash/{copy}/restore", json={"name": "same"}).json()["code"] == "name_taken"
    assert client.post(f"/api/trash/{copy}/restore", json={"name": " "}).json()["code"] == "name_empty"
    restored = client.post(f"/api/trash/{copy}/restore", json={"name": "Same (2)"})
    assert restored.status_code == 200 and restored.json() == {"id": first, "name": "Same (2)"}
    assert client.get(f"/api/projects/{first}").json()["name"] == "Same (2)"


def test_the_trash_routes_have_a_response_model(client):
    paths = client.get("/api/openapi.json").json()["paths"]
    for path, method in [("/api/trash", "get"), ("/api/trash/{copy_id}/restore", "post")]:
        answer = paths[path][method]["responses"]["200"]["content"]["application/json"]
        assert "$ref" in answer["schema"]


def test_the_list_names_the_jobs_that_keep_the_trash_from_being_emptied(client):
    project = client.post("/api/projects", json={"name": "Busy"}).json()["id"]
    release = threading.Event()
    scheduler = client.app.state.scheduler
    job = scheduler.submit("ml_embed", lambda _context: release.wait(WAIT) and {}, project, {})
    try:
        assert client.get("/api/trash").json() == {"projects": [], "busy": "ml_embed"}
    finally:
        release.set()
        wait_for_job(client, job.id)
    assert client.get("/api/trash").json()["busy"] is None
