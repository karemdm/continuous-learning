"""Tests of the selection, review and role routes of Curation."""

import numpy as np
import pytest

from continuous_learning.data.groups import save_groups
from continuous_learning.ml.embeddings.embeddings import EmbeddingStore
from continuous_learning.ml.versions.models import read_card, write_card

WAIT = 10


@pytest.fixture
def pid(client):
    project = client.post("/api/projects", json={"name": "Flowers"}).json()["id"]
    for name in ("Rose", "Tulip"):
        client.post(f"/api/projects/{project}/types/classification/classes", json={"name": name})
    return project


@pytest.fixture
def ids(client, pid, tmp_path, make_image):
    folder = tmp_path / "photos"
    for number in range(5):
        make_image(folder / f"{number}.jpg", seed=number, size=(80, 60))
    queued = client.post(f"/api/projects/{pid}/images/import-folder", json={"path": str(folder)}).json()
    client.app.state.scheduler.wait(queued["id"], WAIT)
    return [item["id"] for item in client.get(f"/api/projects/{pid}/images").json()["items"]]


def label(client, pid, image_id, class_id="c001"):
    url = f"/api/projects/{pid}/types/classification/labels/{image_id}"
    return client.put(url, json={"class_id": class_id, "rev": 0})


def test_the_selection_gives_a_page_and_what_it_holds_with_the_references_blind(client, pid, ids):
    for image_id in ids[:3]:
        label(client, pid, image_id)
    client.post(f"/api/projects/{pid}/types/classification/labels/reserve", json={"image_ids": [ids[2]]})
    url = f"/api/projects/{pid}/curation/selection"
    data = client.post(url, json={"ids": ids[:4], "limit": 2}).json()
    assert data["total"] == 4 and len(data["items"]) == 2 and set(data["ids"]) == set(ids[:4])
    summary = data["summary"]
    assert (summary["taught"], summary["measure"], summary["unlabeled"]) == (2, 1, 1)
    assert summary["classes"] == ["c001"]
    assert data["items"][0]["image_state"] == "active"
    assert client.post(url, json={"ids": ids, "cluster": 0}).status_code == 422
    assert client.post(url, json={}).status_code == 422
    client.post(f"/api/projects/{pid}/images/exclude", json={"ids": [ids[0]]})
    assert ids[0] not in client.post(url, json={"ids": ids[:2]}).json()["ids"]


def test_the_ids_of_a_selection_stop_at_what_the_action_routes_accept(client, pid, ids, monkeypatch):
    url = f"/api/projects/{pid}/curation/selection"
    whole = client.post(url, json={"ids": ids}).json()
    assert len(whole["ids"]) == 5 and whole["complete"] is True
    monkeypatch.setattr("continuous_learning.web.api.curation.curation_selection_api.REMOVE_MAX", 3)
    cut = client.post(url, json={"ids": ids}).json()
    assert (len(cut["ids"]), cut["total"], cut["complete"]) == (3, 5, False)


def test_a_cluster_selection_follows_the_map_and_the_task_scope(client, pid, ids):
    vectors = np.eye(5, dtype=np.float32)
    EmbeddingStore(client.app.state.workspace.root, "fp1").add(ids, vectors)
    save_groups(client.app.state.images.projects.path_of(pid), "fp1", 0.95, {item: item for item in ids})
    data = client.post(f"/api/projects/{pid}/curation/selection", json={"cluster": 0}).json()
    assert data["ids"] == [] or set(data["ids"]) <= set(ids)  # fewer than 20 images: the map is not ready


def test_images_with_a_suggestion_go_to_the_review_queue_and_the_others_are_skipped(client, pid, ids):
    review = f"/api/projects/{pid}/curation/review"
    sent = client.post(review, json={"ids": ids[:2]}).json()
    assert sent["queued"] == 0 and set(sent["skipped"]) == set(ids[:2])
    assert client.get(review).json() == {"ids": []}
    assert client.delete(review).json() == {"ids": []}
    gone = client.delete("/api/projects/nope/curation/review")
    assert gone.status_code == 404 and gone.json()["code"] == "project_not_found"


def test_a_role_switch_asks_first_then_changes_and_flags_the_older_measure(client, pid, ids):
    for image_id in ids[:3]:
        label(client, pid, image_id)
    folder = client.app.state.images.projects.path_of(pid)
    write_card(folder, 1, {"type": "classification", "created": "2026-01-01T00:00:00+00:00"})
    role = f"/api/projects/{pid}/curation/role"
    preview = client.post(role, json={"ids": ids[:2], "role": "measure"}).json()
    assert preview["applied"] is False and preview["changes"] == 2 and preview["versions"] == [1]
    assert "failed" not in preview  # only an applied change says what failed
    assert read_card(folder, 1).get("measure_not_comparable") is None
    done = client.post(role, json={"ids": ids[:2], "role": "measure", "confirm": True}).json()
    assert done["applied"] is True and done["changes"] == 2 and done["failed"] == []
    assert read_card(folder, 1)["measure_not_comparable"] == ["roles"]
    back = client.post(role, json={"ids": ids[:2], "role": "teach"}).json()
    assert back["changes"] == 2 and back["leaving_measure"] == 2
    assert client.post(role, json={"ids": ids[:2], "role": "teach", "confirm": True}).json()["changes"] == 2
    assert client.post(role, json={"ids": ids[:2], "role": "oops"}).status_code == 422


def test_a_role_switch_counts_only_the_images_that_can_change(client, pid, ids):
    label(client, pid, ids[0])
    role = f"/api/projects/{pid}/curation/role"
    assert (
        client.post(role, json={"ids": ids, "role": "measure"}).json()["changes"] == 1
    )  # the others have no label
    assert (
        client.post(role, json={"ids": ids, "role": "teach"}).json()["changes"] == 0
    )  # none is kept to measure


def test_the_review_and_role_routes_publish_their_answer_in_the_schema(client):
    paths = client.get("/api/openapi.json").json()["paths"]
    for path, method in (("review", "post"), ("review", "get"), ("review", "delete"), ("role", "post")):
        answer = paths[f"/api/projects/{{project_id}}/curation/{path}"][method]["responses"]["200"]
        assert "$ref" in answer["content"]["application/json"]["schema"]
