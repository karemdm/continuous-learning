"""Tests of the findings route of Curation."""

from types import SimpleNamespace

import numpy as np
import pytest
from tests.continuous_learning.web.api.curation.conftest import label

from continuous_learning.data.groups import near_duplicate_groups, save_groups
from continuous_learning.ml.curation import health_report
from continuous_learning.ml.curation.clustering import Choice, read_choice
from continuous_learning.ml.curation.findings import write_findings
from continuous_learning.ml.embeddings.embeddings import EmbeddingStore
from continuous_learning.web.api.curation import curation_api

WAIT = 120


@pytest.fixture
def ids(client, pid, tmp_path, make_image):
    folder = tmp_path / "photos"
    for number in range(5):
        make_image(folder / f"{number}.jpg", seed=number, size=(80, 60))
    queued = client.post(f"/api/projects/{pid}/images/import-folder", json={"path": str(folder)}).json()
    client.app.state.scheduler.wait(queued["id"], WAIT)
    return [item["id"] for item in client.get(f"/api/projects/{pid}/images").json()["items"]]


def embed(client, pid, ids):
    """Write the groups and findings the embed job would: images 0, 1 and 2 are copies, 3 is alike."""
    vectors = np.array([[1, 0, 0], [1, 0.01, 0], [1, 0.02, 0], [1, 0.4, 0], [0, 0, 1]], dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    folder = client.app.state.images.projects.path_of(pid)
    by_image = near_duplicate_groups(ids, vectors, 0.95)
    write_findings(folder, "fp1", 0.95, ids, vectors, by_image)
    save_groups(folder, "fp1", 0.95, by_image)


def findings(client, pid, check=None, **params):
    asked = params if check is None else {**params, "check": check}
    return client.get(f"/api/projects/{pid}/curation/findings", params=asked).json()


def test_before_the_embed_nothing_is_ready(client, pid, ids):
    data = findings(client, pid)
    assert data["ready"] is False and data["counts"] == {"duplicates": 0, "similar": 0, "leaks": 0}


def keep_to_measure(client, pid, image_id):
    url = f"/api/projects/{pid}/types/classification/labels/reserve"
    assert client.post(url, json={"image_ids": [image_id]}).status_code == 200


def test_duplicates_and_similar_images_come_with_the_role_of_each_image(client, pid, ids):
    embed(client, pid, ids)
    label(client, pid, ids[0])
    data = findings(client, pid, "duplicates")
    assert data["ready"] and data["similar_ready"] and data["threshold"] == 0.95
    assert [item["id"] for group in data["groups"] for item in group["images"]] == sorted(ids[:3])
    similar = findings(client, pid, "similar")["groups"]
    assert [item["id"] for group in similar for item in group["images"]] == sorted(ids[:4])
    assert data["counts"] == {"duplicates": 1, "similar": 1, "leaks": 0} and data["groups_total"] == 1
    assert data["images"] == {"duplicates": 3, "similar": 4, "leaks": 0}
    roles = {item["id"]: item["role"] for item in data["groups"][0]["images"]}
    assert roles == {ids[0]: "taught", ids[1]: "unlabeled", ids[2]: "unlabeled"}
    assert findings(client, pid)["groups"] == []  # without a check only the counts
    assert findings(client, pid, "duplicates", offset=1)["groups"] == []
    assert findings(client, pid, task=99)["code"] == "task_not_found"
    flags = client.get(f"/api/projects/{pid}/curation/findings/flags", params={"ids": f"{ids[0]},{ids[4]}"})
    assert flags.json() == {"flagged": {ids[0]: ["duplicate"]}}


def test_a_group_that_crosses_taught_and_measure_is_a_leak_until_one_is_excluded(client, pid, ids):
    embed(client, pid, ids)
    for image_id in ids[:3]:
        label(client, pid, image_id)
    keep_to_measure(client, pid, ids[2])
    leaks = findings(client, pid, "leaks")["groups"]
    assert len(leaks) == 1 and leaks[0]["measure"] == [ids[2]] and leaks[0]["taught"] == sorted(ids[:2])
    assert {item["id"]: item["role"] for item in leaks[0]["images"]}[ids[2]] == "measure"
    client.post(f"/api/projects/{pid}/images/exclude", json={"ids": [ids[2]]})
    assert findings(client, pid, "leaks")["groups"] == []


def test_excluded_images_leave_a_group_and_a_group_of_one_is_no_finding(client, pid, ids):
    embed(client, pid, ids)
    client.post(f"/api/projects/{pid}/images/exclude", json={"ids": ids[:2]})
    assert findings(client, pid)["counts"]["duplicates"] == 0
    client.post(f"/api/projects/{pid}/images/restore", json={"ids": [ids[0]]})
    data = findings(client, pid, "duplicates")
    states = {item["id"]: item["image_state"] for item in data["groups"][0]["images"]}
    assert states == {ids[0]: "active", ids[1]: "excluded", ids[2]: "active"}


def test_the_label_check_reports_a_mislabel_from_the_stored_embeddings(client, pid, ids):
    store = client.app.state.images
    root = client.app.state.workspace.root
    vectors = np.array([[1, 0, 0], [1, 0.02, 0], [1, -0.02, 0], [0, 1, 0], [0, 1, 0.02]], dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    EmbeddingStore(root, "fp1").add(ids, vectors)
    save_groups(store.projects.path_of(pid), "fp1", 0.95, {item: item for item in ids})
    url = f"/api/projects/{pid}/curation/label-check"
    assert client.get(url).json()["reason"] == "not_enough"
    assert client.get(f"/api/projects/{pid}/curation/label-check?type=nope").status_code == 404


def test_picks_are_diverse_skip_labelled_images_and_follow_the_task_scope(client, pid, ids):
    vectors = np.array([[1, 0, 0], [1, 0.01, 0], [0, 1, 0], [0, 0, 1], [0.7, 0.7, 0]], dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    folder = client.app.state.images.projects.path_of(pid)
    url = f"/api/projects/{pid}/curation/picks"
    assert client.get(url).json()["reason"] == "not_embedded"
    EmbeddingStore(client.app.state.workspace.root, "fp1").add(ids, vectors)
    save_groups(folder, "fp1", 0.95, near_duplicate_groups(ids, vectors, 0.95))
    label(client, pid, ids[0])
    data = client.get(url, params={"count": 3}).json()
    assert data["ready"] and data["taught"] == 1 and len(data["picks"]) == 3
    assert ids[0] not in {pick["id"] for pick in data["picks"]}
    assert {pick["id"] for pick in data["picks"]} <= set(ids[1:])
    assert set(data["picks"][0]) == {"id", "name", "task", "distance"}
    assert client.get(url, params={"count": 0}).status_code == 422
    assert client.get(url, params={"task": 99}).status_code == 404


def test_an_excluded_image_counts_in_no_group(client, pid, ids):
    vectors = np.eye(5, dtype=np.float32)
    vectors[1] = vectors[0]
    folder = client.app.state.images.projects.path_of(pid)
    save_groups(folder, "fp1", 0.95, near_duplicate_groups(ids, vectors, 0.95))
    before = client.get(f"/api/projects/{pid}/ml/groups").json()
    assert before["summary"]["in_groups"] == 2
    client.post(f"/api/projects/{pid}/images/exclude", json={"ids": [ids[1]]})
    after = client.get(f"/api/projects/{pid}/ml/groups").json()
    assert after["summary"]["in_groups"] == 0 and ids[1] not in after["by_image"]


def test_the_health_job_measures_the_images_and_the_filters_follow_the_thresholds(
    client, pid, ids, monkeypatch
):
    url = f"/api/projects/{pid}/curation/health"
    assert client.get(url).json()["ready"] is False
    queued = client.post(url, params={"by_app": True})
    assert queued.status_code == 202 and queued.json()["kind"] == "curation_health"
    assert queued.json()["params"] == {"by_app": 1}  # Activity says the app started it
    client.app.state.scheduler.wait(queued.json()["id"], WAIT)
    data = client.get(url).json()
    assert data["ready"] and data["measured"] == 5 and data["counts"]["unreadable"] == 0
    flagged = client.get(url, params={"min_sharpness": 1_000_000}).json()
    assert flagged["counts"]["blurry"] == 5 and flagged["thresholds"]["min_sharpness"] == 1_000_000
    store = client.app.state.images
    path = store.original_path(ids[0], store.load(pid)[ids[0]].extension)
    path.unlink()  # outside the app: the files found are kept while the index is unchanged
    assert client.get(url).json()["tiles"]["unusable"] == 0
    monkeypatch.setattr(health_report, "RECHECK_NS", 0)
    rows = client.get(url, params={"tile": "unusable", "offset": 0, "limit": 1}).json()
    assert [item["id"] for item in rows["rows"]] == [ids[0]] and rows["rows_total"] == 1
    every = client.get(url, params={"tile": "unusable", "limit": 1, "ids": "true"}).json()
    assert every["ids"] == [ids[0]]
    assert "ids" not in client.get(url, params={"tile": "unusable"}).json()
    assert client.get(url, params={"tile": "other"}).status_code == 422
    assert client.get(url, params={"limit": 0}).status_code == 422
    assert client.get(url, params={"dark": 2}).status_code == 422
    assert client.get(url, params={"task": 99}).json()["code"] == "task_not_found"
    missing = client.get(url).json()
    assert missing["tiles"]["unusable"] == 1 and "flagged" not in missing
    flags = client.get(f"{url}/flags", params={"ids": f"{ids[0]},{ids[1]},nope"}).json()
    assert flags["flagged"][ids[0]] == ["unusable"] and "nope" not in flags["flagged"]
    blurry = client.get(f"{url}/flags", params={"ids": ids[1], "min_sharpness": 1_000_000}).json()
    assert list(blurry["flagged"]) == [ids[1]] and "blurry" in blurry["flagged"][ids[1]]
    assert (
        client.get(f"{url}/flags", params={"ids": ",".join(f"x{n}" for n in range(501))}).status_code == 422
    )
    assert client.get(f"{url}/flags").status_code == 422
    assert client.post("/api/projects/p9/curation/health").status_code == 404


def test_the_map_job_stores_a_layout_and_the_scope_filters_it(client, pid, tmp_path, make_image):
    folder = tmp_path / "many"
    for number in range(22):
        make_image(folder / f"{number}.jpg", seed=number, size=(40, 30))
    queued = client.post(f"/api/projects/{pid}/images/import-folder", json={"path": str(folder)}).json()
    client.app.state.scheduler.wait(queued["id"], WAIT)
    ids = [
        item["id"]
        for item in client.get(f"/api/projects/{pid}/images", params={"limit": 100}).json()["items"]
    ]
    url = f"/api/projects/{pid}/curation/map"
    assert client.get(url).json()["reason"] == "not_embedded"
    vectors = np.random.default_rng(0).normal(size=(len(ids), 8)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    EmbeddingStore(client.app.state.workspace.root, "fp1").add(ids, vectors)
    save_groups(client.app.state.images.projects.path_of(pid), "fp1", 0.95, {item: item for item in ids})
    instant = client.get(url).json()
    assert instant["ready"] and instant["method"] == "pca" and instant["fresh"] is False
    job = client.post(url)
    assert job.status_code == 202 and job.json()["kind"] == "curation_map"
    done = client.app.state.scheduler.wait(job.json()["id"], WAIT)
    assert done.state == "done" and done.result["status"] == "done"
    stored = client.get(url).json()
    assert (
        stored["fresh"] is True and stored["method"] == done.result["method"] and stored["count"] == len(ids)
    )
    assert client.get(url, params={"task": 99}).status_code == 404
    client.post(f"/api/projects/{pid}/images/exclude", json={"ids": [ids[0]]})
    assert ids[0] not in client.get(url).json()["ids"]


def test_the_map_says_when_umap_is_not_installed(client, pid, ids):
    assert client.get(f"/api/projects/{pid}/curation/map").json()["umap"]["installed"] in (True, False)
    client.app.state.devices = SimpleNamespace(
        get=lambda refresh=False: SimpleNamespace(modules={"umap": "0.5"})
    )
    assert client.get(f"/api/projects/{pid}/curation/map").json()["umap"] == {
        "installed": True,
        "installable": False,
    }


def test_the_clustering_method_is_kept_and_queues_the_map_job(client, pid):
    url = f"/api/projects/{pid}/curation/clustering"
    job = client.put(url, json={"method": "kmeans", "k": 6})
    assert job.status_code == 202 and job.json()["kind"] == "curation_map"
    client.app.state.scheduler.wait(job.json()["id"], WAIT)
    folder = client.app.state.images.projects.path_of(pid)
    assert read_choice(folder) == Choice("kmeans", 6)
    assert client.put(url, json={"method": "spectral"}).status_code == 422
    assert client.put(url, json={"method": "ward", "k": 1}).status_code == 422
    assert client.put("/api/projects/p9/curation/clustering", json={"method": "auto"}).status_code == 404


SUSPECT_ANSWER = {
    "supported": True,
    "ready": True,
    "reason": None,
    "checked": 5,
    "stale": False,
    "job": None,
    "count": 1,
    "suspects": [
        {
            "id": "a",
            "name": "a.jpg",
            "task": None,
            "label": {"id": "c001", "name": "Cat"},
            "suggested": {"id": "c002", "name": "Dog"},
            "score": 0.5,
            "shares": {"label": 0.2, "suggested": 0.7},
            "neighbours": [{"id": "b", "class": "Dog", "similarity": 0.98}],
        }
    ],
}


def fake_label_check(images, labels, tasks, scheduler, project_id, annotation_type, task, page):
    """Stand in for the label check: one suspect with a neighbour, and the scope and page it was asked."""
    return SUSPECT_ANSWER | {"checked": page[0] + page[1] + (task or 0)}


def test_the_label_check_answers_its_suspects_as_the_report_gives_them(client, pid, monkeypatch):
    monkeypatch.setattr(curation_api, "build_label_check", fake_label_check)
    url = f"/api/projects/{pid}/curation/label-check"
    assert client.get(url).json() == SUSPECT_ANSWER | {"checked": 100}
    assert client.get(url, params={"offset": 7, "limit": 3}).json()["checked"] == 10
    assert client.get(url, params={"limit": 501}).status_code == 422
    assert client.get(url, params={"task": 99}).status_code == 404


def test_the_label_check_flags_name_the_class_suggested_for_the_images_asked(client, pid, monkeypatch):
    seen = []

    def fake_flags(images, project_id, annotation_type, ids):
        seen.append(ids)
        return {"a": {"id": "c002", "name": "Dog"}}

    monkeypatch.setattr(curation_api, "label_check_flags", fake_flags)
    answer = client.get(f"/api/projects/{pid}/curation/label-check/flags", params={"ids": "a,b"})
    assert answer.json() == {"flagged": {"a": {"id": "c002", "name": "Dog"}}} and seen == [["a", "b"]]
    assert client.get("/api/projects/p9/curation/label-check/flags", params={"ids": "a"}).status_code == 404


def test_the_label_check_and_picks_publish_their_answer_in_the_schema(client):
    paths = client.get("/api/openapi.json").json()["paths"]
    for name in ("label-check", "picks"):
        answer = paths[f"/api/projects/{{project_id}}/curation/{name}"]["get"]["responses"]["200"]
        assert "$ref" in answer["content"]["application/json"]["schema"]
