import zipfile

import pytest
from tests.continuous_learning.web.conftest import wait_for_job


@pytest.fixture
def out(tmp_path):
    folder = tmp_path / "out"
    folder.mkdir()
    return folder


def export(client, pid, folder, **body):
    return client.post(f"/api/projects/{pid}/archive", json={"folder": str(folder), **body})


def test_a_project_is_exported_under_its_name_and_imported_as_a_new_project(client, pid, out):
    response = export(client, pid, out, images=True)
    assert response.status_code == 202, response.text
    job = response.json()
    assert job["kind"] == "export_project" and job["project"] == pid
    kept = {"images": True, "weights": False, "videos": False}
    assert job["params"] == {"file": "Flowers.zip", "folder": str(out), **kept}
    assert wait_for_job(client, job["id"])["state"] == "done" and (out / "Flowers.zip").is_file()
    again = export(client, pid, out).json()
    assert again["params"]["file"] == "Flowers (2).zip"  # never over the first one
    wait_for_job(client, again["id"])
    response = client.post("/api/archives/import", json={"path": str(out / "Flowers.zip")})
    assert response.status_code == 202, response.text
    job = response.json()
    assert job["kind"] == "import_project" and job["project"] is None
    done = wait_for_job(client, job["id"])
    assert done["state"] == "done" and done["result"]["name"] == "Flowers (2)"
    assert client.get(f"/api/projects/{done['result']['project']}").status_code == 200


def test_the_weights_of_a_project_without_versions_are_empty(client, pid):
    assert client.get(f"/api/projects/{pid}/archive/weights").json() == {"versions": []}
    assert client.get("/api/projects/nope/archive/weights").status_code == 404


def test_the_videos_of_a_project_without_any_are_none(client, pid):
    assert client.get(f"/api/projects/{pid}/archive/videos").json() == {"count": 0, "bytes": 0}
    assert client.get("/api/projects/nope/archive/videos").status_code == 404


def test_a_wrong_folder_is_refused_before_anything_is_queued(client, pid, out, settings):
    for folder, code in (
        (out / "missing", "archive_folder_not_found"),
        ("relative", "folder_not_absolute"),
        (settings.workspace, "path_inside_workspace"),
    ):
        answer = export(client, pid, folder)
        assert answer.status_code == 422 and answer.json()["code"] == code
    assert export(client, "nope", out).status_code == 404
    assert client.get("/api/jobs").json()["jobs"] == []


def test_a_file_that_is_not_an_archive_is_refused_with_its_reason(client, out):
    (out / "plain.zip").write_bytes(b"not a zip")
    with zipfile.ZipFile(out / "empty.zip", "w") as archive:
        archive.writestr("readme.txt", "hello")
    for path, code in (
        (out / "missing.zip", "file_not_found"),
        ("relative.zip", "folder_not_absolute"),
        (out / "plain.zip", "archive_invalid"),
        (out / "empty.zip", "archive_invalid"),
    ):
        answer = client.post("/api/archives/import", json={"path": str(path)})
        assert answer.status_code == 422 and answer.json()["code"] == code
    assert client.post("/api/archives/import", json={"path": ""}).status_code == 422


def test_the_weights_preview_has_a_response_model(client):
    paths = client.get("/api/openapi.json").json()["paths"]
    answer = paths["/api/projects/{project_id}/archive/weights"]["get"]["responses"]["200"]["content"]
    assert "$ref" in answer["application/json"]["schema"]
