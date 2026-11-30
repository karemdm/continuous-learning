import json

import pytest

WAIT = 20


def wait_for(client, job_id):
    client.app.state.scheduler.wait(job_id, WAIT)
    return client.get(f"/api/jobs/{job_id}").json()


@pytest.fixture
def pid(client, tmp_path, dataset):
    project = client.post("/api/projects", json={"name": "Tiles"}).json()["id"]
    root = dataset.build(tmp_path / "src", {"Crack": 2, "Free": 3})
    choices = [{"name": "Crack", "action": "new"}, {"name": "Free", "action": "new"}]
    queued = client.post(
        f"/api/projects/{project}/labeled-import/folder", json={"path": str(root), "choices": choices}
    )
    assert wait_for(client, queued.json()["id"])["state"] == "done"
    return project


def post(client, pid, folder, **body):
    return client.post(f"/api/projects/{pid}/export", json={"folder": str(folder), **body})


def test_export_queues_a_job_that_writes_the_folder(client, pid, tmp_path):
    out = tmp_path / "out"
    response = post(client, pid, out, layout="folders", masks=False)
    assert response.status_code == 202, response.text
    job = response.json()
    assert job["kind"] == "export_dataset" and job["project"] == pid
    assert job["params"]["folder"] == str(out.resolve()) and job["params"]["images"] == 5
    done = wait_for(client, job["id"])
    assert done["state"] == "done" and done["result"]["counts"]["images"] == 5
    assert done["result"]["folder"] == str(out.resolve())
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert [c["name"] for c in manifest["classes"]] == ["Crack", "Free"]
    assert len(list((out / "images" / "Free").iterdir())) == 3


def test_export_of_a_selection_and_as_csv(client, pid, tmp_path):
    ids = [item["id"] for item in client.get(f"/api/projects/{pid}/images").json()["items"][:2]]
    done = wait_for(client, post(client, pid, tmp_path / "pick", scope="selected", ids=ids).json()["id"])
    assert done["result"]["counts"]["images"] == 2
    flat = wait_for(client, post(client, pid, tmp_path / "flat", layout="csv", scope="labeled").json()["id"])
    assert flat["result"]["counts"]["images"] == 5 and (tmp_path / "flat" / "labels.csv").is_file()


def test_a_folder_with_files_is_refused_and_left_alone(client, pid, tmp_path):
    taken = tmp_path / "taken"
    taken.mkdir()
    (taken / "mine.txt").write_text("keep", encoding="utf-8")
    response = post(client, pid, taken)
    assert response.status_code == 409 and response.json()["code"] == "export_folder_not_empty"
    assert [path.name for path in taken.iterdir()] == ["mine.txt"]


def test_other_refusals(client, pid, tmp_path):
    inside = post(client, pid, client.app.state.workspace.root / "export")
    assert inside.status_code == 422 and inside.json()["code"] == "export_folder_inside_workspace"
    missing = post(client, pid, tmp_path / "no" / "such" / "out")
    assert missing.status_code == 422 and missing.json()["code"] == "export_parent_not_found"
    assert str(tmp_path / "no" / "such" / "out") in missing.json()["detail"]
    nothing = post(client, pid, tmp_path / "x", scope="selected", ids=["f" * 16])
    assert nothing.status_code == 422 and nothing.json()["code"] == "nothing_to_export"
    assert not (tmp_path / "x").exists()
    assert post(client, pid, tmp_path / "y", scope="everything").status_code == 422
    assert post(client, "p9999", tmp_path / "z").status_code == 404
    assert client.post(f"/api/projects/{pid}/export", json={"folder": ""}).status_code == 422


def test_a_system_folder_is_warned_until_the_person_confirms(client, pid, tmp_path, monkeypatch):
    system = tmp_path / "sysroot"
    system.mkdir()
    monkeypatch.setattr("continuous_learning.core.system_folders.system_roots", lambda: [system])
    warned = post(client, pid, system / "out")
    assert warned.status_code == 409 and warned.json()["code"] == "folder_is_system"
    assert not (system / "out").exists()
    done = wait_for(client, post(client, pid, system / "out", confirmed=True).json()["id"])
    assert done["state"] == "done" and (system / "out" / "manifest.json").is_file()


def test_the_export_names_its_type_and_refuses_one_the_project_does_not_have(client, pid, tmp_path):
    done = wait_for(client, post(client, pid, tmp_path / "out", type="classification").json()["id"])
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text(encoding="utf-8"))
    assert done["params"]["type"] == "classification" and manifest["type"] == "classification"
    missing = post(client, pid, tmp_path / "other", type="detection")
    assert (missing.status_code, missing.json()["code"]) == (404, "type_not_found")


def test_export_of_one_task_records_the_tasks_in_the_manifest(client, pid, tmp_path, dataset):
    extra = dataset.build(tmp_path / "extra", {"more": 2})
    queued = client.post(
        f"/api/projects/{pid}/images/import-folder",
        json={"path": str(extra), "task_name": "Extra", "job_size": 1},
    )
    assert wait_for(client, queued.json()["id"])["state"] == "done"
    tasks = client.get(f"/api/projects/{pid}/tasks").json()["tasks"]
    assert [t["name"] for t in tasks] == ["Task 1", "Extra"]
    out = tmp_path / "one_task"
    response = post(client, pid, out, task=tasks[1]["id"])
    assert response.status_code == 202 and response.json()["params"]["task"] == tasks[1]["id"]
    done = wait_for(client, response.json()["id"])
    assert done["result"]["counts"]["images"] == 2
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["tasks"] == [{"id": tasks[1]["id"], "name": "Extra", "job_size": 1, "images": 2}]
    whole = tmp_path / "whole"
    assert wait_for(client, post(client, pid, whole).json()["id"])["state"] == "done"
    names = [t["name"] for t in json.loads((whole / "manifest.json").read_text(encoding="utf-8"))["tasks"]]
    assert names == ["Task 1", "Extra"]


def test_export_of_a_task_that_does_not_exist_is_404(client, pid, tmp_path):
    response = post(client, pid, tmp_path / "x", task=9)
    assert response.status_code == 404 and response.json()["code"] == "task_not_found"
    assert post(client, pid, tmp_path / "y", task=0).status_code == 422
