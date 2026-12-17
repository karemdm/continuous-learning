import csv

import pytest

WAIT = 20


def wait_for(client, job_id):
    client.app.state.scheduler.wait(job_id, WAIT)
    return client.get(f"/api/jobs/{job_id}").json()


@pytest.fixture
def pid(client, tmp_path, dataset):
    project = client.post("/api/projects", json={"name": "Tiles"}).json()["id"]
    root = dataset.build(tmp_path / "src", {"Crack": 2, "Free": 3})
    queued = client.post(f"/api/projects/{project}/images/import-folder", json={"path": str(root)})
    assert wait_for(client, queued.json()["id"])["state"] == "done"
    return project


def post(client, pid, folder, **body):
    return client.post(f"/api/projects/{pid}/export/results", json={"folder": str(folder), **body})


def test_the_answers_are_exported(client, pid, tmp_path):
    labels = client.app.state.labels
    crack = client.post(f"/api/projects/{pid}/types/classification/classes", json={"name": "Crack"}).json()[
        "id"
    ]
    ids = [item["id"] for item in client.get(f"/api/projects/{pid}/images").json()["items"]]
    guess = {"class": crack, "score": 0.8, "level": "likely", "model": 1, "run": "j1"}
    labels.suggest_many(pid, [(ids[0], guess), (ids[1], guess)])
    response = post(client, pid, tmp_path / "out")
    assert response.status_code == 202, response.text
    job = response.json()
    assert job["kind"] == "export_dataset" and job["params"]["layout"] == "results"
    done = wait_for(client, job["id"])
    assert done["state"] == "done" and done["result"]["counts"] == {"images": 2, "without_answer": 3}
    with (tmp_path / "out" / "results.csv").open(encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    assert {row["answer"] for row in rows} == {"Crack"} and {row["level"] for row in rows} == {"Likely"}
    picked = post(client, pid, tmp_path / "one", scope="selected", ids=[ids[1]])
    assert wait_for(client, picked.json()["id"])["result"]["counts"]["images"] == 1


def test_refusals(client, pid, tmp_path):
    nothing = post(client, pid, tmp_path / "x")
    assert nothing.status_code == 422 and nothing.json()["code"] == "no_results_to_export"
    inside = post(client, pid, client.app.state.workspace.root / "export")
    assert inside.status_code == 422 and inside.json()["code"] == "export_folder_inside_workspace"
    missing = post(client, pid, tmp_path / "y", task=99)
    assert missing.status_code in (404, 422)
