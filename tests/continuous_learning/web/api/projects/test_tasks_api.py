import json
import threading
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from tests.continuous_learning.web.conftest import wait_for_job

from continuous_learning.data.media.image_collect import collect
from continuous_learning.labeling.classes.summaries import ClassImport
from continuous_learning.ml.embeddings.embeddings import EmbeddingStore

WAIT = 20


def unit_vectors(count, dim=8):
    vectors = np.random.default_rng(0).standard_normal((count, dim)).astype(np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


@pytest.fixture
def pid(client):
    response = client.post("/api/projects", json={"name": "Tiles"})
    return response.json()["id"]


def make_folder(tmp_path, dataset, name, count):
    return dataset.build(tmp_path / name, {"x": count})


def import_folder(client, pid, folder, **body):
    response = client.post(f"/api/projects/{pid}/images/import-folder", json={"path": str(folder), **body})
    assert response.status_code == 202, response.text
    done = wait_for_job(client, response.json()["id"])
    assert done["state"] == "done", done
    return done


def upload(client, pid, tmp_path, make_image, seeds, url=None, **fields):
    files = [
        ("files", (f"{n}.png", make_image(tmp_path / f"u{n}.png", seed=n).read_bytes(), "image/png"))
        for n in seeds
    ]
    response = client.post(url or f"/api/projects/{pid}/images/upload", files=files, data=fields)
    assert response.status_code == 202, response.text
    done = wait_for_job(client, response.json()["id"])
    assert done["state"] == "done", done
    return done


def tasks_of(client, pid, **query):
    response = client.get(f"/api/projects/{pid}/tasks", params=query)
    assert response.status_code == 200, response.text
    return response.json()["tasks"]


@pytest.fixture
def two(client, pid, tmp_path, dataset):
    """Task 1 with 5 images in jobs of 2, and "Field" with 3 images in one job."""
    import_folder(client, pid, make_folder(tmp_path, dataset, "a", 5), job_size=2)
    import_folder(client, pid, make_folder(tmp_path, dataset, "b", 3), task_name="Field")
    return pid


def test_an_empty_project_has_no_tasks(client, pid):
    assert tasks_of(client, pid) == []


def test_an_import_makes_a_task_and_the_job_result_says_which(client, pid, tmp_path, dataset):
    done = import_folder(client, pid, make_folder(tmp_path, dataset, "a", 5), task_name=" Day 1 ", job_size=2)
    assert done["result"]["task"] == {"id": 1, "name": "Day 1", "images": 5, "open": False}
    assert done["params"]["task_name"] == "Day 1" and done["params"]["job_size"] == 2
    (task,) = tasks_of(client, pid)
    assert task["id"] == 1 and task["name"] == "Day 1" and task["job_size"] == 2
    assert (task["images"], task["jobs"], task["labeled"], task["open"], task["incomplete"]) == (
        5,
        3,
        0,
        False,
        False,
    )


def test_the_default_names_count_up_and_a_repeated_import_makes_no_task(client, pid, tmp_path, dataset):
    folder = make_folder(tmp_path, dataset, "a", 2)
    import_folder(client, pid, folder)
    again = import_folder(client, pid, folder)  # the same files: only duplicates
    assert again["result"]["task"] is None and again["result"]["counts"]["duplicates"] == 2
    import_folder(client, pid, make_folder(tmp_path, dataset, "b", 1))
    assert [t["name"] for t in tasks_of(client, pid)] == ["Task 1", "Task 2"]


def test_a_task_name_in_use_is_refused_before_the_import_is_queued(client, two, tmp_path, dataset):
    folder = make_folder(tmp_path, dataset, "c", 1)
    response = client.post(
        f"/api/projects/{two}/images/import-folder", json={"path": str(folder), "task_name": "field"}
    )
    assert response.status_code == 409 and response.json()["code"] == "task_name_taken"
    assert response.json()["params"] == {"name": "Field"}
    assert "already exists" in response.json()["detail"]
    assert (
        len(tasks_of(client, two)) == 2
        and client.get(f"/api/jobs?project={two}").json()["jobs"][0]["state"] == "done"
    )


@pytest.mark.parametrize(
    ("body", "code", "status"),
    [
        ({"task_name": "x" * 101}, "task_name_too_long", 422),
        ({"task_name": "a\nb"}, "name_invalid", 422),
        ({"job_size": 0}, "job_size_invalid", 422),
        ({"job_size": 100_001}, "job_size_invalid", 422),
        ({"job_size": "ten"}, "invalid_request", 422),
    ],
)
def test_a_bad_task_name_or_job_size_is_refused(client, pid, tmp_path, dataset, body, code, status):
    folder = make_folder(tmp_path, dataset, "a", 1)
    response = client.post(f"/api/projects/{pid}/images/import-folder", json={"path": str(folder), **body})
    assert (response.status_code, response.json()["code"]) == (status, code)


def test_the_messages_come_in_both_languages(client, pid, tmp_path, dataset):
    folder = make_folder(tmp_path, dataset, "a", 1)
    body = {"path": str(folder), "job_size": 0}
    url = f"/api/projects/{pid}/images/import-folder"
    assert "whole number" in client.post(url, json=body, headers={"Accept-Language": "en"}).json()["detail"]
    assert "número inteiro" in client.post(url, json=body, headers={"Accept-Language": "pt"}).json()["detail"]


def test_the_list_counts_the_hidden_reference_images_of_each_task(client, two):
    first, second = tasks_of(client, two)
    assert (first["references"], second["references"]) == (0, 0)
    ids = [
        item["id"] for item in client.get(f"/api/projects/{two}/images?task={first['id']}").json()["items"]
    ]
    client.post(f"/api/projects/{two}/types/classification/classes", json={"name": "Crack"})
    for image_id in ids[:2]:
        client.app.state.labels.import_references(two, [ClassImport(image_id, "c001")], "measure_all")
    first, second = tasks_of(client, two)
    assert (first["references"], second["references"], first["labeled"]) == (2, 0, 0)
    one = client.get(f"/api/projects/{two}/tasks/{first['id']}").json()
    assert one["references"] == 2
    jobs = client.get(f"/api/projects/{two}/tasks/{first['id']}/jobs").json()["jobs"]
    counts = [(job["images"], job["references"], job["labeled"]) for job in jobs]
    assert counts == [(2, 2, 0), (2, 0, 0), (1, 0, 0)]


def test_the_list_counts_labelled_images_per_type(client, two):
    first, second = tasks_of(client, two)
    ids = [
        item["id"] for item in client.get(f"/api/projects/{two}/images?task={first['id']}").json()["items"]
    ]
    client.post(f"/api/projects/{two}/types/classification/classes", json={"name": "Crack"})
    for image_id in ids[:3]:
        assert (
            client.put(
                f"/api/projects/{two}/types/classification/labels/{image_id}",
                json={"class_id": "c001", "rev": 0},
            ).status_code
            == 200
        )
    first, second = tasks_of(client, two)
    assert (first["labeled"], second["labeled"]) == (3, 0)
    assert tasks_of(client, two, type="classification")[0]["labeled"] == 3
    response = client.get(f"/api/projects/{two}/tasks", params={"type": "detection"})
    assert response.status_code == 404 and response.json()["code"] == "type_not_found"


def test_one_task_is_read_by_id(client, two):
    response = client.get(f"/api/projects/{two}/tasks/2")
    assert (
        response.status_code == 200 and response.json()["name"] == "Field" and response.json()["images"] == 3
    )
    missing = client.get(f"/api/projects/{two}/tasks/9")
    assert missing.status_code == 404 and missing.json()["code"] == "task_not_found"
    assert client.get("/api/projects/p0042/tasks").json()["code"] == "project_not_found"


def test_the_jobs_of_a_task_come_with_their_progress(client, two):
    first_images = client.get(f"/api/projects/{two}/images?task=1").json()["items"]
    client.post(f"/api/projects/{two}/types/classification/classes", json={"name": "Crack"})
    for item in (first_images[0], first_images[1], first_images[4]):
        client.put(
            f"/api/projects/{two}/types/classification/labels/{item['id']}",
            json={"class_id": "c001", "rev": 0},
        )
    response = client.get(f"/api/projects/{two}/tasks/1/jobs")
    assert response.status_code == 200
    assert response.json() == {
        "task": 1,
        "job_size": 2,
        "type": "classification",
        "jobs": [
            {
                "n": 1,
                "first": 1,
                "last": 2,
                "images": 2,
                "labeled": 2,
                "references": 0,
                "notes": 0,
                "state": "done",  # every image labeled, nobody marked another state
            },
            {
                "n": 2,
                "first": 3,
                "last": 4,
                "images": 2,
                "labeled": 0,
                "references": 0,
                "notes": 0,
                "state": "new",
            },
            {
                "n": 3,
                "first": 5,
                "last": 5,
                "images": 1,
                "labeled": 1,
                "references": 0,
                "notes": 0,
                "state": "done",
            },
        ],
    }
    single = client.get(f"/api/projects/{two}/tasks/2/jobs").json()
    assert single["job_size"] is None and single["jobs"] == [
        {
            "n": 1,
            "first": 1,
            "last": 3,
            "images": 3,
            "labeled": 0,
            "references": 0,
            "notes": 0,
            "state": "new",
        }
    ]
    assert client.get(f"/api/projects/{two}/tasks/9/jobs").json()["code"] == "task_not_found"
    assert client.get(f"/api/projects/{two}/tasks/1/jobs", params={"type": "x"}).status_code == 404


def test_the_image_list_filters_by_task_and_job_and_tells_each_images_task(client, two):
    everything = client.get(f"/api/projects/{two}/images").json()
    assert everything["total"] == 8 and [i["task"] for i in everything["items"]] == [1] * 5 + [2] * 3
    task = client.get(f"/api/projects/{two}/images?task=1").json()
    assert task["total"] == 5 and {i["task"] for i in task["items"]} == {1}
    job = client.get(f"/api/projects/{two}/images?task=1&job=2").json()
    assert job["total"] == 2 and [i["id"] for i in job["items"]] == [i["id"] for i in task["items"][2:4]]
    last = client.get(f"/api/projects/{two}/images?task=1&job=3").json()
    assert last["total"] == 1 and last["items"][0]["id"] == task["items"][4]["id"]
    page = client.get(f"/api/projects/{two}/images?task=1&offset=3&limit=1").json()
    assert page["total"] == 5 and page["items"][0]["id"] == task["items"][3]["id"]
    unlabeled = client.get(f"/api/projects/{two}/images?task=2&state=unlabeled").json()
    assert unlabeled["total"] == 3


def test_the_image_filters_refuse_what_does_not_exist(client, two):
    base = f"/api/projects/{two}/images"
    assert client.get(base, params={"task": 9}).json()["code"] == "task_not_found"
    missing = client.get(base, params={"task": 1, "job": 4})
    assert missing.status_code == 404 and missing.json()["code"] == "task_job_not_found"
    assert missing.json()["params"] == {"task": 1, "job": 4, "jobs": 3}
    alone = client.get(base, params={"job": 1})
    assert alone.status_code == 422 and alone.json()["code"] == "invalid_request"
    assert client.get(base, params={"task": 0}).status_code == 422


def test_a_task_is_renamed_and_closed_with_patch(client, two):
    renamed = client.patch(f"/api/projects/{two}/tasks/1", json={"name": "  First day "})
    assert renamed.status_code == 200 and renamed.json()["name"] == "First day"
    taken = client.patch(f"/api/projects/{two}/tasks/1", json={"name": "FIELD"})
    assert taken.status_code == 409 and taken.json()["code"] == "task_name_taken"
    assert client.patch(f"/api/projects/{two}/tasks/1", json={"name": "FIRST DAY"}).status_code == 200
    assert (
        client.patch(f"/api/projects/{two}/tasks/1", json={"name": " "}).json()["code"] == "task_name_empty"
    )
    assert client.patch(f"/api/projects/{two}/tasks/9", json={"name": "x"}).json()["code"] == "task_not_found"
    assert client.patch(f"/api/projects/{two}/tasks/1", json={"other": 1}).json()["code"] == "invalid_request"
    assert client.patch(f"/api/projects/{two}/tasks/1", json={"open": False}).json()["open"] is False
    reopened = client.patch(f"/api/projects/{two}/tasks/1", json={"open": True})
    assert reopened.status_code == 409 and reopened.json()["code"] == "task_closed"
    assert [t["name"] for t in tasks_of(client, two)] == ["FIRST DAY", "Field"]


def test_deleting_a_task_needs_the_number_of_images_and_removes_them_with_their_labels(client, two):
    first_images = client.get(f"/api/projects/{two}/images?task=1").json()["items"]
    client.post(f"/api/projects/{two}/types/classification/classes", json={"name": "Crack"})
    client.put(
        f"/api/projects/{two}/types/classification/labels/{first_images[0]['id']}",
        json={"class_id": "c001", "rev": 0},
    )
    url = f"/api/projects/{two}/tasks/1"
    for query in ({}, {"confirm": 4}, {"confirm": 0}):
        refused = client.delete(url, params=query)
        assert refused.status_code == 409 and refused.json()["code"] == "task_not_empty_confirm"
        assert refused.json()["params"] == {"task": 1, "images": 5}
    assert client.delete(url, params={"confirm": -1}).status_code == 422
    assert client.get(f"/api/projects/{two}/images").json()["total"] == 8
    done = client.delete(url, params={"confirm": 5})
    assert done.status_code == 200 and done.json() == {"deleted": 5}
    assert client.get(f"/api/projects/{two}/images").json()["total"] == 3
    assert [t["name"] for t in tasks_of(client, two)] == ["Field"]
    assert client.delete(url, params={"confirm": 5}).json()["code"] == "task_not_found"
    again = client.put(
        f"/api/projects/{two}/types/classification/labels/{first_images[0]['id']}",
        json={"class_id": "c001", "rev": 0},
    )
    assert again.status_code == 404  # the image is gone from the project


def test_the_next_task_after_a_delete_gets_a_new_id(client, two, tmp_path, dataset):
    assert client.delete(f"/api/projects/{two}/tasks/2", params={"confirm": 3}).status_code == 200
    done = import_folder(client, two, make_folder(tmp_path, dataset, "c", 2))
    assert done["result"]["task"]["id"] == 3 and done["result"]["task"]["name"] == "Task 2"


def test_a_task_is_created_by_an_upload_with_a_name_and_a_job_size(client, pid, tmp_path, make_image):
    done = upload(
        client, pid, tmp_path, make_image, [1, 2, 3], f"/api/projects/{pid}/tasks", name="Phone", job_size="2"
    )
    assert done["result"]["task"] == {"id": 1, "name": "Phone", "images": 3, "open": False}
    (task,) = tasks_of(client, pid)
    assert (task["name"], task["job_size"], task["jobs"]) == ("Phone", 2, 2)
    taken = client.post(
        f"/api/projects/{pid}/tasks",
        files=[("files", ("x.png", make_image(tmp_path / "x.png", seed=9).read_bytes(), "image/png"))],
        data={"name": "phone"},
    )
    assert taken.status_code == 409 and taken.json()["code"] == "task_name_taken"
    bad = client.post(
        f"/api/projects/{pid}/tasks",
        files=[("files", ("x.png", make_image(tmp_path / "x.png", seed=9).read_bytes(), "image/png"))],
        data={"job_size": "abc"},
    )
    assert bad.status_code == 422 and bad.json()["code"] == "job_size_invalid"


def test_a_plain_upload_makes_the_next_default_task_and_a_blank_job_size_is_one_job(
    client, pid, tmp_path, make_image
):
    upload(client, pid, tmp_path, make_image, [1, 2], job_size="")
    done = upload(client, pid, tmp_path, make_image, [3], task_name="")
    assert done["result"]["task"]["name"] == "Task 2"
    assert [(t["name"], t["job_size"]) for t in tasks_of(client, pid)] == [("Task 1", None), ("Task 2", None)]


def test_an_upload_in_batches_fills_one_task_that_the_last_batch_closes(client, pid, tmp_path, make_image):
    first = upload(client, pid, tmp_path, make_image, [1, 2], task_name="Big", job_size="3", open="true")
    assert first["result"]["task"] == {"id": 1, "name": "Big", "images": 2, "open": True}
    assert [t["open"] for t in tasks_of(client, pid)] == [True]
    middle = upload(client, pid, tmp_path, make_image, [3, 4], task="1", open="true")
    assert middle["params"]["task"] == 1 and middle["result"]["task"]["open"] is True
    last = upload(client, pid, tmp_path, make_image, [5], task="1")
    assert last["result"]["task"] == {"id": 1, "name": "Big", "images": 1, "open": False}
    (task,) = tasks_of(client, pid)
    assert (task["images"], task["jobs"], task["open"], task["incomplete"]) == (5, 2, False, False)
    late = client.post(
        f"/api/projects/{pid}/images/upload",
        files=[("files", ("z.png", make_image(tmp_path / "z.png", seed=77).read_bytes(), "image/png"))],
        data={"task": "1"},
    )
    assert late.status_code == 409 and late.json()["code"] == "task_closed"
    missing = client.post(
        f"/api/projects/{pid}/images/upload",
        files=[("files", ("z.png", make_image(tmp_path / "z.png", seed=77).read_bytes(), "image/png"))],
        data={"task": "9"},
    )
    assert missing.status_code == 404 and missing.json()["code"] == "task_not_found"


def test_an_open_task_that_was_cut_off_is_closed_as_incomplete_when_the_list_is_read(
    client, pid, tmp_path, make_image
):
    upload(client, pid, tmp_path, make_image, [1, 2], open="true")
    assert tasks_of(client, pid)[0]["open"] is True  # a recent batch: still open
    path = client.app.state.projects.path_of(pid) / "tasks.json"
    state = json.loads(path.read_text(encoding="utf-8"))
    state["tasks"][0]["touched"] = (datetime.now(UTC) - timedelta(minutes=31)).isoformat(timespec="seconds")
    path.write_text(json.dumps(state), encoding="utf-8")
    (task,) = tasks_of(client, pid)
    assert (task["open"], task["incomplete"]) == (False, True)


def test_an_old_workspace_project_reads_as_task_1_through_the_api(client, pid, tmp_path, make_image):
    projects = client.app.state.projects
    # images imported before tasks existed: no registration, no tasks.json
    found = client.app.state.images.ingest(pid, collect([make_image(tmp_path / "a.png", 3)]).candidates)
    assert len(found.added) == 1 and not (projects.path_of(pid) / "tasks.json").exists()
    (task,) = tasks_of(client, pid)
    assert (task["name"], task["images"], task["jobs"], task["job_size"]) == ("Task 1", 1, 1, None)
    assert client.get(f"/api/projects/{pid}/images").json()["items"][0]["task"] == 1


def count_files(root):
    return sum(1 for path in root.rglob("*") if path.is_file())


def test_the_impact_counts_the_images_labels_references_and_suggestions_that_would_go(client, two):
    first = client.get(f"/api/projects/{two}/images?task=1").json()["items"]
    base = f"/api/projects/{two}/types/classification"
    client.post(f"{base}/classes", json={"name": "Crack"})
    client.put(f"{base}/labels/{first[0]['id']}", json={"class_id": "c001", "rev": 0})
    client.put(f"{base}/labels/{first[1]['id']}", json={"class_id": "c001", "rev": 0})
    task = client.get(f"/api/projects/{two}/tasks/1/impact")
    assert task.json() == {
        "images": 5,
        "labels": 2,
        "references": 0,
        "suggestions": 0,
        "busy": None,
        "kept": 0,
        "trashed": 0,
    }
    job = client.get(f"/api/projects/{two}/tasks/1/impact", params={"job": 3})
    assert job.json() == {
        "images": 1,
        "labels": 0,
        "references": 0,
        "suggestions": 0,
        "busy": None,
        "kept": 0,
        "trashed": 0,
    }
    first_job = client.get(f"/api/projects/{two}/tasks/1/impact", params={"job": 1}).json()
    assert first_job["images"] == 2 and first_job["labels"] == 2
    assert client.get(f"/api/projects/{two}/impact").json() == {
        "images": 8,
        "labels": 2,
        "references": 0,
        "suggestions": 0,
        "busy": None,
        "kept": 0,
        "trashed": 0,
    }
    assert (
        client.get(f"/api/projects/{two}/tasks/1/impact", params={"job": 4}).json()["code"]
        == "task_job_not_found"
    )
    assert client.get(f"/api/projects/{two}/tasks/9/impact").json()["code"] == "task_not_found"
    assert client.get("/api/projects/p9999/impact").json()["code"] == "project_not_found"


def test_deleting_a_job_removes_its_images_and_the_later_jobs_move_up(client, two):
    url = f"/api/projects/{two}/tasks/1/jobs/2"
    for query in ({}, {"confirm": 1}, {"confirm": 3}):
        refused = client.delete(url, params=query)
        assert refused.status_code == 409 and refused.json()["code"] == "job_not_empty_confirm"
        assert refused.json()["params"] == {"task": 1, "job": 2, "images": 2}
    assert client.delete(f"/api/projects/{two}/tasks/1/jobs/4", params={"confirm": 1}).status_code == 404
    done = client.delete(url, params={"confirm": 2})
    assert done.status_code == 200 and done.json() == {"deleted": 2}
    (task, _) = tasks_of(client, two)
    assert (task["images"], task["jobs"]) == (3, 2)
    jobs = client.get(f"/api/projects/{two}/tasks/1/jobs").json()["jobs"]
    assert [item["images"] for item in jobs] == [2, 1]
    assert client.get(f"/api/projects/{two}/images").json()["total"] == 6


def test_deleting_the_last_job_of_a_task_removes_the_task(client, pid, tmp_path, dataset):
    import_folder(client, pid, make_folder(tmp_path, dataset, "a", 2))
    assert client.delete(f"/api/projects/{pid}/tasks/1/jobs/1", params={"confirm": 2}).json() == {
        "deleted": 2
    }
    assert tasks_of(client, pid) == []


def test_deleting_a_task_keeps_the_files_in_the_trash_and_the_trash_frees_them(
    client, pid, tmp_path, dataset
):
    root = client.app.state.workspace.root
    import_folder(client, pid, make_folder(tmp_path, dataset, "a", 3))
    images = client.get(f"/api/projects/{pid}/images").json()["items"]
    store = client.app.state.images
    embeddings = EmbeddingStore(root, "fp1")
    embeddings.add([item["id"] for item in images], unit_vectors(3))
    assert count_files(root / "store") == 3 and count_files(root / "cache" / "thumbs") == 3
    assert client.delete(f"/api/projects/{pid}/tasks/1", params={"confirm": 3}).json() == {"deleted": 3}
    assert client.get(f"/api/projects/{pid}/images").json()["total"] == 0
    assert count_files(root / "store") == 3  # in the trash: the files wait for a restore
    client.post(f"/api/projects/{pid}/images/trash/empty", json={})
    assert count_files(root / "store") == 0 and count_files(root / "cache" / "thumbs") == 0
    assert embeddings.ids() == set() and store.find(images[0]["id"]) is None


def test_the_images_of_a_deleted_task_or_job_can_be_restored_from_the_trash_with_their_labels(client, two):
    first = client.get(f"/api/projects/{two}/images?task=1").json()["items"]
    client.post(f"/api/projects/{two}/types/classification/classes", json={"name": "Crack"})
    client.put(
        f"/api/projects/{two}/types/classification/labels/{first[0]['id']}",
        json={"class_id": "c001", "rev": 0},
    )
    assert client.delete(f"/api/projects/{two}/tasks/1/jobs/1", params={"confirm": 2}).json() == {
        "deleted": 2
    }
    trashed = client.get(f"/api/projects/{two}/images/trash").json()
    assert len(trashed["items"]) == 2
    ids = [item["id"] for item in trashed["items"]]
    assert first[0]["id"] in ids
    client.post(f"/api/projects/{two}/images/trash/restore", json={"ids": ids})
    back = client.get(f"/api/projects/{two}/images").json()
    assert back["total"] == 8
    labeled = [item for item in back["items"] if item["id"] == first[0]["id"]]
    assert labeled[0]["label"]["class_id"] == "c001"


def test_the_files_of_an_image_another_project_lists_stay(client, pid, tmp_path, dataset):
    root = client.app.state.workspace.root
    folder = make_folder(tmp_path, dataset, "a", 2)
    import_folder(client, pid, folder)
    other = client.post("/api/projects", json={"name": "Other"}).json()["id"]
    import_folder(client, other, folder)
    ids = [item["id"] for item in client.get(f"/api/projects/{pid}/images").json()["items"]]
    EmbeddingStore(root, "fp1").add(ids, unit_vectors(2))
    assert client.delete(f"/api/projects/{pid}/tasks/1", params={"confirm": 2}).status_code == 200
    client.post(f"/api/projects/{pid}/images/trash/empty", json={})
    assert count_files(root / "store") == 2 and EmbeddingStore(root, "fp1").ids() == set(ids)


def test_the_project_impact_counts_the_image_trash_whose_files_a_delete_for_good_frees(
    client, pid, tmp_path, dataset
):
    root = client.app.state.workspace.root
    shared = make_folder(tmp_path, dataset, "a", 2)
    import_folder(client, pid, shared)
    import_folder(client, pid, make_folder(tmp_path, dataset, "b", 3), task_name="Own")
    other = client.post("/api/projects", json={"name": "Other"}).json()["id"]
    import_folder(client, other, shared)
    assert client.delete(f"/api/projects/{pid}/tasks/2", params={"confirm": 3}).status_code == 200
    impact = client.get(f"/api/projects/{pid}/impact").json()
    assert (impact["images"], impact["trashed"], impact["kept"]) == (5, 3, 2)
    assert count_files(root / "store") == 5
    assert client.delete(f"/api/projects/{pid}", params={"purge": "true"}).status_code == 204
    assert count_files(root / "store") == 5 - (impact["images"] - impact["kept"])


def test_a_delete_is_refused_while_a_job_of_the_queue_uses_the_project(client, two):
    gate, started = threading.Event(), threading.Event()

    def hold(context):
        started.set()
        gate.wait(WAIT)
        return {}

    job = client.app.state.scheduler.submit("ml_train", hold, two)
    assert started.wait(WAIT)
    try:
        for impact in (f"/api/projects/{two}/impact", f"/api/projects/{two}/tasks/1/impact"):
            assert (
                client.get(impact).json()["busy"] == "ml_train"
            )  # the dialog refuses before it asks to confirm
        for url, query in (
            (f"/api/projects/{two}/tasks/1", {"confirm": 5}),
            (f"/api/projects/{two}/tasks/1/jobs/1", {"confirm": 2}),
        ):
            refused = client.delete(url, params=query)
            assert refused.status_code == 409 and refused.json()["code"] == "project_busy"
            assert refused.json()["params"]["reason"] == "ml_train"  # no job id in the text
        assert client.delete(f"/api/projects/{two}").json()["code"] == "project_busy"
        assert client.get(f"/api/projects/{two}/images").json()["total"] == 8
    finally:
        gate.set()
    client.app.state.scheduler.wait(job.id, WAIT)
    assert client.delete(f"/api/projects/{two}/tasks/2", params={"confirm": 3}).status_code == 200


def test_tasks_and_jobs_count_the_open_notes_of_their_images(client, two):
    images = client.get(f"/api/projects/{two}/images?task=1").json()["items"]
    url = f"/api/projects/{two}/types/classification/notes"
    for item in (images[0], images[0], images[4]):
        client.post(url, json={"image": item["id"], "text": "look again"})
    client.post(f"{url}/3/resolve", json={})
    jobs = client.get(f"/api/projects/{two}/tasks/1/jobs").json()["jobs"]
    assert [job["notes"] for job in jobs] == [2, 0, 0]
    assert [task["notes"] for task in tasks_of(client, two)] == [2, 0]


def test_the_tasks_and_jobs_of_a_project_without_classification_count_in_its_own_type(
    client, tmp_path, dataset
):
    boxes = client.post("/api/projects", json={"name": "Boxes", "types": ["detection"]}).json()["id"]
    import_folder(client, boxes, make_folder(tmp_path, dataset, "a", 3))
    listed = client.get(f"/api/projects/{boxes}/tasks")
    assert listed.status_code == 200, listed.text
    assert [task["images"] for task in listed.json()["tasks"]] == [3]
    jobs = client.get(f"/api/projects/{boxes}/tasks/1/jobs")
    assert jobs.status_code == 200 and jobs.json()["type"] == "detection"
    assert client.get(f"/api/projects/{boxes}/tasks/1").status_code == 200
    assert client.get("/api/projects/p9999/tasks").json()["code"] == "project_not_found"
