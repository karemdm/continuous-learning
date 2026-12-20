import pytest

WAIT = 20


@pytest.fixture
def pid(client, tmp_path, dataset):
    """A project with one task of 7 images in jobs of 2 (four jobs)."""
    project = client.post("/api/projects", json={"name": "Tiles"}).json()["id"]
    folder = dataset.build(tmp_path / "a", {"x": 7})
    response = client.post(
        f"/api/projects/{project}/images/import-folder", json={"path": str(folder), "job_size": 2}
    )
    assert response.status_code == 202, response.text
    client.app.state.scheduler.wait(response.json()["id"], WAIT)
    return project


def states(client, pid, task=1):
    response = client.get(f"/api/projects/{pid}/tasks/{task}/jobs")
    assert response.status_code == 200, response.text
    return [job["state"] for job in response.json()["jobs"]]


def test_every_job_starts_new_and_a_state_set_is_listed(client, pid):
    assert states(client, pid) == ["new"] * 4
    response = client.patch(f"/api/projects/{pid}/tasks/1/jobs/2", json={"state": "in_progress"})
    assert response.status_code == 200, response.text
    assert response.json() == {"task": 1, "n": 2, "state": "in_progress"}
    client.patch(f"/api/projects/{pid}/tasks/1/jobs/4", json={"state": "done"})
    assert states(client, pid) == ["new", "in_progress", "new", "done"]
    client.patch(f"/api/projects/{pid}/tasks/1/jobs/2", json={"state": "new"})
    assert states(client, pid) == ["new", "new", "new", "done"]


@pytest.mark.parametrize(
    ("url", "body", "status", "code"),
    [
        ("tasks/1/jobs/5", {"state": "done"}, 404, "task_job_not_found"),
        ("tasks/9/jobs/1", {"state": "done"}, 404, "task_not_found"),
        ("tasks/1/jobs/1", {"state": "closed"}, 422, None),
        ("tasks/1/jobs/1", {"state": "done", "other": 1}, 422, None),
    ],
)
def test_a_bad_job_or_state_is_refused(client, pid, url, body, status, code):
    response = client.patch(f"/api/projects/{pid}/{url}", json=body)
    assert response.status_code == status, response.text
    if code:
        assert response.json()["code"] == code
    assert states(client, pid) == ["new"] * 4


def test_the_states_move_up_with_the_jobs_when_a_job_is_deleted(client, pid):
    for number, state in ((1, "done"), (2, "done"), (3, "in_progress")):
        client.patch(f"/api/projects/{pid}/tasks/1/jobs/{number}", json={"state": state})
    response = client.delete(f"/api/projects/{pid}/tasks/1/jobs/2", params={"confirm": 2})
    assert response.status_code == 200, response.text
    assert states(client, pid) == ["done", "in_progress", "new"]


def image_ids(client, pid, task=1):
    return [item["id"] for item in client.get(f"/api/projects/{pid}/images?task={task}").json()["items"]]


def test_a_task_is_made_of_images_the_project_has(client, pid):
    ids = image_ids(client, pid)
    url = f"/api/projects/{pid}/tasks/from-images"
    response = client.post(url, json={"image_ids": [ids[6], ids[0]], "name": "Picked", "job_size": 1})
    assert response.status_code == 201, response.text
    task = response.json()
    assert (task["id"], task["name"], task["images"], task["jobs"], task["open"]) == (
        2,
        "Picked",
        2,
        2,
        False,
    )
    assert image_ids(client, pid, 2) == [ids[6], ids[0]]
    assert image_ids(client, pid, 1) == ids[1:6]


@pytest.mark.parametrize(
    ("body", "status", "code"),
    [
        ({"image_ids": ["f" * 16]}, 404, "image_not_found"),
        ({"image_ids": "first", "name": "Task 1"}, 409, "task_name_taken"),
        ({"image_ids": "first", "job_size": 0}, 422, "job_size_invalid"),
        ({"image_ids": []}, 422, "invalid_request"),
        ({"image_ids": ["f" * 16] * 10_001}, 422, "invalid_request"),
    ],
)
def test_a_task_from_images_is_refused_when_wrong(client, pid, body, status, code):
    ids = image_ids(client, pid)
    if body["image_ids"] == "first":
        body = {**body, "image_ids": ids[:1]}
    response = client.post(f"/api/projects/{pid}/tasks/from-images", json=body)
    assert (response.status_code, response.json()["code"]) == (status, code)
    assert image_ids(client, pid) == ids


def test_images_move_to_a_task_that_exists(client, pid):
    ids = image_ids(client, pid)
    client.post(f"/api/projects/{pid}/tasks/from-images", json={"image_ids": ids[:2], "name": "Picked"})
    response = client.post(f"/api/projects/{pid}/tasks/2/images", json={"image_ids": [ids[6], ids[0]]})
    assert response.status_code == 200, response.text
    assert (response.json()["name"], response.json()["images"]) == ("Picked", 3)
    assert image_ids(client, pid, 2) == [ids[0], ids[1], ids[6]]
    assert image_ids(client, pid, 1) == ids[2:6]


@pytest.mark.parametrize(
    ("url", "body", "status", "code"),
    [
        ("tasks/9/images", {"image_ids": ["x"]}, 404, "task_not_found"),
        ("tasks/1/images", {"image_ids": ["f" * 16]}, 404, "image_not_found"),
        ("tasks/1/images", {"image_ids": []}, 422, "invalid_request"),
    ],
)
def test_a_move_is_refused_when_wrong(client, pid, url, body, status, code):
    response = client.post(f"/api/projects/{pid}/{url}", json=body)
    assert (response.status_code, response.json()["code"]) == (status, code)
