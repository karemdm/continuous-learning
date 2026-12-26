"""Tests of labels_api."""

import pytest

from continuous_learning.data.groups import save_groups
from continuous_learning.labeling.classes.reserve import choose_reserved, default_seed
from continuous_learning.labeling.classes.summaries import ClassImport
from continuous_learning.ml.versions.models import write_card
from continuous_learning.ml.versions.versions import write_current
from continuous_learning.web.api.labels import labels_api
from continuous_learning.web.api.models.auto_learn_state import after_label_write

WAIT = 10

MISSING = "0" * 16


def make_project(client):
    pid = client.post("/api/projects", json={"name": "Flowers"}).json()["id"]
    for name in ("Rose", "Tulip"):
        assert (
            client.post(f"/api/projects/{pid}/types/classification/classes", json={"name": name}).status_code
            == 201
        )
    return pid


@pytest.fixture
def pid(client):
    return make_project(client)


@pytest.fixture
def ids(client, pid, tmp_path, make_image):
    folder = tmp_path / "photos"
    for number in range(4):
        make_image(folder / f"{number}.jpg", seed=number, size=(80, 60))
    queued = client.post(f"/api/projects/{pid}/images/import-folder", json={"path": str(folder)}).json()
    client.app.state.scheduler.wait(queued["id"], WAIT)
    items = client.get(f"/api/projects/{pid}/images").json()["items"]
    return [item["id"] for item in items]


def label_url(pid, image_id):
    return f"/api/projects/{pid}/types/classification/labels/{image_id}"


def put(client, pid, image_id, class_id, rev, **headers):
    return client.put(label_url(pid, image_id), json={"class_id": class_id, "rev": rev}, headers=headers)


def test_an_unlabelled_image_reads_as_revision_zero(client, pid, ids):
    body = client.get(label_url(pid, ids[0])).json()
    assert body["rev"] == 0 and body["state"] == "unlabeled" and body["class_id"] is None
    assert body["image_classes"] == [] and body["suggestions"] == [] and body["updated"] is None


def test_an_image_of_a_project_with_several_classes_per_image_takes_a_set(client, ids, pid):
    client.patch(f"/api/projects/{pid}/types/classification", json={"multi_label": True})
    url = label_url(pid, ids[0]) + "/classes"
    saved = client.put(url, json={"classes": ["c002", "c001"], "rev": 0, "via": "key"})
    assert saved.status_code == 200
    assert [item["class_id"] for item in saved.json()["image_classes"]] == ["c002", "c001"]
    listed = client.get(f"/api/projects/{pid}/images").json()["items"][0]
    assert listed["label"]["classes"] == ["c002", "c001"]
    none = client.put(url, json={"classes": [], "rev": 1}).json()
    assert (none["state"], none["complete"], none["image_classes"]) == ("labeled", True, [])
    stale = client.put(url, json={"classes": ["c001"], "rev": 1})
    assert (stale.status_code, stale.json()["code"]) == (409, "label_conflict")
    unknown = client.put(url, json={"classes": ["c099"], "rev": 2})
    assert (unknown.status_code, unknown.json()["code"]) == (404, "class_not_found")


def test_a_set_of_classes_is_refused_with_one_class_per_image(client, pid, ids):
    answer = client.put(label_url(pid, ids[0]) + "/classes", json={"classes": ["c001"], "rev": 0})
    assert (answer.status_code, answer.json()["code"]) == (422, "not_multi_label")


def test_put_get_and_delete_walk_the_revisions(client, pid, ids):
    saved = put(client, pid, ids[0], "c001", 0)
    assert saved.status_code == 200
    body = saved.json()
    assert (body["rev"], body["state"], body["class_id"], body["source"]) == (1, "labeled", "c001", "human")
    assert body["image_classes"][0]["via"] is None and body["updated"]["by"] == "human"
    assert client.get(label_url(pid, ids[0])).json() == body
    cleared = client.delete(label_url(pid, ids[0]), params={"rev": 1})
    assert cleared.status_code == 200 and cleared.json()["rev"] == 2
    assert cleared.json()["class_id"] is None and cleared.json()["state"] == "unlabeled"


def test_a_label_says_how_it_was_picked_and_keeps_what_it_replaced(client, pid, ids):
    url = label_url(pid, ids[0])
    first = client.put(url, json={"class_id": "c001", "rev": 0, "via": "key"}).json()
    assert first["updated"]["via"] == "key"
    second = client.put(url, json={"class_id": "c002", "rev": 1, "via": "click"}).json()
    assert second["history"][0]["class"] == "c001" and second["history"][0]["replaced_via"] == "click"
    cleared = client.delete(url, params={"rev": 2, "via": "key"}).json()
    assert cleared["updated"]["via"] == "key" and cleared["history"][-1]["replaced_via"] == "key"
    assert client.put(url, json={"class_id": "c001", "rev": 3, "via": "voice"}).status_code == 422


def test_a_stale_rev_is_a_409_with_the_current_label_in_params(client, pid, ids):
    assert put(client, pid, ids[0], "c001", 0).status_code == 200
    late = put(client, pid, ids[0], "c002", 0)
    body = late.json()
    assert late.status_code == 409 and body["code"] == "label_conflict"
    assert body["params"]["current_rev"] == 1 and body["params"]["rev"] == 0
    assert body["params"]["current"]["image_classes"][0]["class"] == "c001"
    assert "revision 1" in body["detail"]
    portuguese = put(client, pid, ids[0], "c002", 0, **{"Accept-Language": "pt-BR"}).json()["detail"]
    assert "revisão 1" in portuguese
    assert client.delete(label_url(pid, ids[0]), params={"rev": 0}).status_code == 409
    assert client.get(label_url(pid, ids[0])).json()["class_id"] == "c001"


@pytest.mark.parametrize(
    ("body", "status", "code"),
    [
        ({"class_id": "c099", "rev": 0}, 404, "class_not_found"),
        ({"class_id": "c001", "rev": -1}, 422, "invalid_request"),
        ({"class_id": "c001"}, 422, "invalid_request"),
        ({"class_id": "c001", "rev": 0, "source": "model"}, 422, "invalid_request"),
    ],
)
def test_a_bad_put_gets_the_error_contract(client, pid, ids, body, status, code):
    response = client.put(label_url(pid, ids[0]), json=body)
    assert (response.status_code, response.json()["code"]) == (status, code)


def test_an_image_the_project_does_not_have_is_404(client, pid, ids):
    assert client.get(label_url(pid, MISSING)).json()["code"] == "image_not_found"
    assert client.delete(label_url(pid, MISSING), params={"rev": 0}).status_code == 404
    assert put(client, pid, MISSING, "c001", 0).status_code == 404


def test_delete_without_rev_is_invalid_and_an_unknown_project_is_404(client, pid, ids):
    assert client.delete(label_url(pid, ids[0])).json()["code"] == "invalid_request"
    assert client.get(label_url("p9999", ids[0])).json()["code"] == "project_not_found"
    assert client.get("/api/projects/p9999/types/classification/labels/summary").status_code == 404


def test_bulk_labels_a_selection_and_reports_failures(client, pid, ids):
    selection = {"image_ids": [ids[0], MISSING, ids[1]], "class_id": "c002"}
    response = client.post(f"/api/projects/{pid}/types/classification/labels/bulk", json=selection)
    assert response.status_code == 200
    body = response.json()
    assert body["updated"] == [ids[0], ids[1]]
    assert body["failed"] == [{"image_id": MISSING, "code": "image_not_found", "params": {"image": MISSING}}]
    label = client.get(label_url(pid, ids[0])).json()
    assert label["image_classes"][0]["via"] == "batch" and label["rev"] == 1
    missing = client.post(
        f"/api/projects/{pid}/types/classification/labels/bulk",
        json={"image_ids": [ids[2]], "class_id": "c099"},
    )
    assert (missing.status_code, missing.json()["code"]) == (404, "class_not_found")


def test_a_label_tells_which_class_a_batch_replaced(client, pid, ids):
    assert put(client, pid, ids[0], "c001", 0).status_code == 200
    assert client.get(label_url(pid, ids[0])).json()["history"] == []
    client.post(
        f"/api/projects/{pid}/types/classification/labels/bulk",
        json={"image_ids": [ids[0]], "class_id": "c002"},
    )
    (item,) = client.get(label_url(pid, ids[0])).json()["history"]
    assert (item["class"], item["source"], item["replaced_by"], item["replaced_via"]) == (
        "c001",
        "human",
        "human",
        "batch",
    )


def test_summary_and_the_images_list_filter_with_real_counts(client, pid, ids):
    put(client, pid, ids[0], "c001", 0)
    client.post(
        f"/api/projects/{pid}/types/classification/labels/bulk",
        json={"image_ids": ids[1:3], "class_id": "c002"},
    )
    summary = client.get(f"/api/projects/{pid}/types/classification/labels/summary").json()
    assert summary == {
        "type": "classification",
        "total_images": 4,
        "labeled": 3,
        "unlabeled": 1,
        "per_class": {"c001": 1, "c002": 2},
        "reference": {
            "total": 0,
            "per_class": {"c001": 0, "c002": 0},
            "seen": 0,
            "paired": 0,
            "agree": 0,
            "floor": 10,
        },
        "damaged": [],
        "boxes_per_class": {"c001": 0, "c002": 0},
        "complete": 0,
        "suggestions": {
            "total": 4,
            "to_label": 1,
            "to_review": 0,
            "labeled": 3,
            "likely": 0,
            "uncertain": 0,
            "dont_know": 0,
            "held_back": 0,
            "batch_accepted": 0,
            "kept": 0,
            "check": 0,
            "model": None,  # no version yet
            "orphaned": False,
        },
        "status": None,  # only a type of boxes has the states
        "scope": None,  # only a task or a job has its own counts
    }
    labeled = client.get(f"/api/projects/{pid}/images", params={"state": "labeled"}).json()
    assert labeled["total"] == 3 and [item["id"] for item in labeled["items"]] == ids[:3]
    assert labeled["items"][1]["label"] == {
        "class_id": "c002",
        "source": "human",
        "rev": 1,
        "classes": ["c002"],
    }
    unlabeled = client.get(f"/api/projects/{pid}/images", params={"state": "unlabeled"}).json()
    assert unlabeled["total"] == 1 and unlabeled["items"][0]["id"] == ids[3]
    assert unlabeled["items"][0]["label"] is None
    everything = client.get(f"/api/projects/{pid}/images").json()
    assert everything["total"] == 4 and everything["items"][0]["label"]["class_id"] == "c001"
    paged = {"state": "labeled", "offset": 2, "limit": 5}
    page = client.get(f"/api/projects/{pid}/images", params=paged).json()
    assert page["total"] == 3 and [item["id"] for item in page["items"]] == [ids[2]]
    assert client.get(f"/api/projects/{pid}/images", params={"state": "weird"}).status_code == 422


def test_the_review_list_and_counts_follow_suggestions_scope_and_the_reference_rule(client, pid, ids):
    labels = client.app.state.labels
    guesses = [("likely", "c001"), ("uncertain", "c002"), ("dont_know", "c001"), ("likely", "c002")]
    labels.suggest_many(
        pid,
        [
            (image, {"class": class_id, "score": 0.5, "level": level, "model": 1, "run": "r1"})
            for image, (level, class_id) in zip(ids, guesses, strict=True)
        ],
    )
    labels.import_references(pid, [ClassImport(ids[3], "c002")], "measure_some")
    put(client, pid, ids[0], "c001", 0)  # validated
    base = f"/api/projects/{pid}/types/classification/labels/summary"
    counts = client.get(base).json()["suggestions"]
    assert (counts["to_label"], counts["to_review"], counts["labeled"], counts["held_back"]) == (0, 2, 1, 1)
    assert counts["kept"] == 1  # the image kept to measure is not work to do
    assert (
        counts["to_label"] + counts["to_review"] + counts["labeled"] + counts["kept"] == counts["total"] == 4
    )
    assert client.get(base, params={"include_reference": True}).json()["suggestions"]["to_review"] == 3
    assert client.get(base, params={"job": 1}).status_code == 422
    scoped = client.get(base, params={"task": 1, "job": 1}).json()
    assert scoped["suggestions"]["total"] == 4
    # the counts of the job: a suggestion is not a label, the image kept to measure is not work
    expected = {"total_images": 4, "labeled": 1, "per_class": {"c001": 1, "c002": 0}, "references": 1}
    assert scoped["scope"] == expected
    assert client.get(base).json()["scope"] is None
    listed = client.get(f"/api/projects/{pid}/images", params={"suggested": True, "sort": "review"}).json()
    assert [item["id"] for item in listed["items"]] == [ids[1], ids[2]]
    assert [item["suggestion"]["level"] for item in listed["items"]] == ["uncertain", "dont_know"]
    both = client.get(
        f"/api/projects/{pid}/images",
        params={"level": ["likely", "dont_know"], "include_reference": True},
    ).json()
    assert [item["id"] for item in both["items"]] == [ids[2]]  # the held image has no level to match
    everything = client.get(f"/api/projects/{pid}/images").json()["items"]
    assert everything[3]["suggestion"] is None and everything[3]["reference"] == {
        "class_id": None,
        "seen": False,
        "classes": [],
    }
    shown = client.get(f"/api/projects/{pid}/images", params={"include_reference": True}).json()["items"]
    assert shown[3]["suggestion"] == {
        "class_id": None,
        "level": None,
        "rejected": [],
    }  # it has one; the list never says which
    assert client.get(f"/api/projects/{pid}/images", params={"sort": "best"}).status_code == 422
    to_label = client.get(f"/api/projects/{pid}/images", params={"suggested": False}).json()
    assert to_label["items"] == [] and to_label["total"] == counts["to_label"] == 0  # kept to measure


def test_the_summary_names_the_version_the_suggestions_come_from_not_the_newest(client, pid, ids):
    folder = client.app.state.projects.path_of(pid)
    base = f"/api/projects/{pid}/types/classification/labels/summary"
    write_card(folder, 1, {"type": "classification"})
    assert client.get(base).json()["suggestions"]["model"] == 1
    write_card(folder, 2, {"type": "classification"})
    assert client.get(base).json()["suggestions"]["model"] == 2  # the live loop: the newest writes them
    write_current(folder, "classification", 1)
    write_card(folder, 3, {"type": "classification"})
    assert client.get(base).json()["suggestions"]["model"] == 1  # pinned: a newer version changes nothing


def test_a_class_with_labels_cannot_be_deleted_and_removed_images_lose_their_labels(client, pid, ids):
    put(client, pid, ids[0], "c001", 0)
    refused = client.delete(f"/api/projects/{pid}/types/classification/classes/c001")
    assert (refused.status_code, refused.json()["code"]) == (409, "class_in_use")
    assert refused.json()["params"] == {"name": "Rose", "count": 1}
    assert client.request("DELETE", f"/api/projects/{pid}/images", json={"ids": [ids[0]]}).status_code == 200
    assert (
        client.get(f"/api/projects/{pid}/types/classification/labels/summary").json()["per_class"]["c001"]
        == 0
    )
    assert client.delete(f"/api/projects/{pid}/types/classification/classes/c001").status_code == 204


def test_labels_are_editable_while_the_project_is_busy_but_not_after_it_is_deleted(client, pid, ids):
    projects = client.app.state.projects
    projects.mark_busy(pid, "import")
    assert put(client, pid, ids[0], "c001", 0).status_code == 200
    projects.clear_busy(pid, "import")
    assert client.delete(f"/api/projects/{pid}").status_code == 204
    assert put(client, pid, ids[0], "c001", 1).json()["code"] == "project_not_found"


def test_a_damaged_label_file_is_listed_in_the_summary(client, pid, ids):
    labels = client.app.state.labels
    labels.set_class(pid, ids[0], "c001", 0)
    labels.path_of(pid, ids[1]).write_text("{broken", encoding="utf-8")
    labels.flush()
    labels._indexes.clear()  # as after a restart
    summary = client.get(f"/api/projects/{pid}/types/classification/labels/summary").json()
    assert summary["damaged"] == [ids[1]] and summary["labeled"] == 1
    damaged = client.get(label_url(pid, ids[1])).json()
    assert damaged["code"] == "damaged_file" and damaged["params"] == {}
    assert str(labels.path_of(pid, ids[1]).parent) not in str(damaged) and ids[1] not in damaged["detail"]
    assert client.get(f"/api/projects/{pid}/images", params={"state": "unlabeled"}).json()["total"] == 3


def test_the_image_list_filters_by_class(client, pid, ids):
    assert put(client, pid, ids[1], "c002", 0).status_code == 200
    assert put(client, pid, ids[2], "c001", 0).status_code == 200
    body = client.get(f"/api/projects/{pid}/images", params={"class_id": "c002"}).json()
    assert body["total"] == 1 and [item["id"] for item in body["items"]] == [ids[1]]
    assert body["items"][0]["label"]["class_id"] == "c002"
    assert client.get(f"/api/projects/{pid}/images", params={"class_id": "c077"}).json()["total"] == 0


def test_a_project_with_three_hundred_classes_summarises_and_filters(client, pid, ids):
    for number in range(300):
        assert (
            client.post(
                f"/api/projects/{pid}/types/classification/classes", json={"name": f"Class {number:03d}"}
            ).status_code
            == 201
        )
    classes = client.get(f"/api/projects/{pid}/types/classification/classes").json()["classes"]
    assert len(classes) == 302
    wanted = classes[-1]["id"]
    assert put(client, pid, ids[0], wanted, 0).status_code == 200
    summary = client.get(f"/api/projects/{pid}/types/classification/labels/summary").json()
    assert len(summary["per_class"]) == 302 and summary["per_class"][wanted] == 1
    body = client.get(f"/api/projects/{pid}/images", params={"class_id": wanted}).json()
    assert [item["id"] for item in body["items"]] == [ids[0]]


def test_putting_the_same_class_again_answers_200_with_the_same_rev(client, pid, ids):
    first = put(client, pid, ids[0], "c001", 0).json()
    again = put(client, pid, ids[0], "c001", first["rev"])
    assert again.status_code == 200 and again.json() == first
    assert put(client, pid, ids[0], "c001", first["rev"]).status_code == 200  # a second tab with the same rev


def test_the_type_routes_read_and_write_labels_summaries_and_clear(client, pid, ids):
    base = f"/api/projects/{pid}/types/classification/labels"
    saved = client.put(f"{base}/{ids[0]}", json={"class_id": "c001", "rev": 0}).json()
    assert saved["type"] == "classification" and saved["rev"] == 1
    assert client.get(label_url(pid, ids[0])).json() == saved
    client.post(f"{base}/bulk", json={"image_ids": ids[1:3], "class_id": "c002"})
    summary = client.get(f"{base}/summary").json()
    assert summary["labeled"] == 3
    cleared = client.delete(f"{base}/{ids[0]}", params={"rev": 1}).json()
    assert cleared["rev"] == 2 and cleared["class_id"] is None
    listed = client.get(f"/api/projects/{pid}/images", params={"state": "labeled", "type": "classification"})
    assert listed.json()["total"] == 2


def test_a_type_the_project_does_not_have_is_404_everywhere(client, pid, ids):
    base = f"/api/projects/{pid}/types/detection/labels"
    for answer in (
        client.get(f"{base}/summary"),
        client.get(f"{base}/{ids[0]}"),
        client.put(f"{base}/{ids[0]}", json={"class_id": "c001", "rev": 0}),
        client.get(f"/api/projects/{pid}/images", params={"type": "detection"}),
    ):
        assert (answer.status_code, answer.json()["code"]) == (404, "type_not_found")


@pytest.fixture
def boxes(client, pid):
    """Add detection to the project with two classes; give the base URL of its labels."""
    assert client.post(f"/api/projects/{pid}/types", json={"type": "detection"}).status_code == 201
    for name in ("Scratch", "Void"):
        url = f"/api/projects/{pid}/types/detection/classes"
        assert client.post(url, json={"name": name}).status_code == 201
    return f"/api/projects/{pid}/types/detection/labels"


def test_boxes_are_saved_read_and_counted_apart_from_the_class(client, pid, ids, boxes):
    assert put(client, pid, ids[0], "c001", 0).status_code == 200
    body = {"rev": 0, "boxes": [{"class_id": "c003", "bbox": [-0.1, 0.2, 0.5, 0.5]}], "complete": True}
    saved = client.put(f"{boxes}/{ids[0]}/boxes", json=body)
    assert saved.status_code == 200
    label = saved.json()
    assert (label["type"], label["rev"], label["state"], label["complete"], label["absent"]) == (
        "detection",
        1,
        "labeled",
        True,
        [],
    )
    assert label["objects"][0]["bbox"] == [0.0, 0.2, 0.4, 0.5] and label["objects"][0]["id"] == "o1"
    assert client.get(f"{boxes}/{ids[0]}").json() == label
    assert client.get(label_url(pid, ids[0])).json()["rev"] == 1  # the class keeps its own revision
    late = client.put(f"{boxes}/{ids[0]}/boxes", json={"rev": 0, "boxes": []})
    assert late.status_code == 409 and late.json()["params"]["current"]["type"] == "detection"
    absent = client.put(f"{boxes}/{ids[1]}/boxes", json={"rev": 0, "boxes": [], "absent": ["c004"]})
    assert absent.json()["absent"] == ["c004"]
    summary = client.get(f"{boxes}/summary").json()
    assert (summary["labeled"], summary["complete"]) == (1, 1)  # absent classes alone are in progress
    assert summary["per_class"] == {"c003": 1, "c004": 0} and summary["boxes_per_class"] == {
        "c003": 1,
        "c004": 0,
    }
    listed = client.get(
        f"/api/projects/{pid}/images", params={"type": "detection", "class_id": "c003"}
    ).json()
    assert listed["total"] == 1 and (listed["items"][0]["boxes"], listed["items"][0]["complete"]) == (1, True)
    cleared = client.delete(f"{boxes}/{ids[0]}", params={"rev": 1}).json()
    assert (cleared["rev"], cleared["objects"], cleared["complete"]) == (2, [], False)


@pytest.mark.parametrize(
    ("box", "code"),
    [
        ({"class_id": "c003", "bbox": [0.1, 0.1, 0.0, 0.2]}, "box_degenerate"),
        ({"class_id": "c003", "bbox": [1.1, 0.1, 0.2, 0.2]}, "box_outside"),
        ({"class_id": "c003", "bbox": [0.1, 0.1, 0.2]}, "invalid_request"),
        ({"class_id": "c003", "bbox": [0.1, 0.1, 0.2, 0.2], "source": "model"}, "invalid_request"),
    ],
)
def test_a_bad_box_is_refused_with_a_code(client, pid, ids, boxes, box, code):
    refused = client.put(f"{boxes}/{ids[0]}/boxes", json={"rev": 0, "boxes": [box]})
    assert (refused.status_code, refused.json()["code"]) == (422, code)


def test_boxes_on_a_type_of_image_classes_or_absent_with_boxes_are_refused(client, pid, ids, boxes):
    box = {"class_id": "c003", "bbox": [0.1, 0.1, 0.2, 0.2]}
    wrong = client.put(f"{label_url(pid, ids[0])}/boxes", json={"rev": 0, "boxes": []})
    assert (wrong.status_code, wrong.json()["code"]) == (422, "type_not_available")
    both = client.put(f"{boxes}/{ids[0]}/boxes", json={"rev": 0, "boxes": [box], "absent": ["c003"]})
    assert (both.status_code, both.json()["code"]) == (422, "absent_has_boxes")
    assert "not here" in both.json()["detail"]


def test_the_images_list_filters_complete_boxes_and_empty(client, pid, ids, boxes):
    box = {"class_id": "c003", "bbox": [0.1, 0.1, 0.4, 0.4]}
    client.put(f"{boxes}/{ids[0]}/boxes", json={"rev": 0, "boxes": [box], "complete": True})
    client.put(f"{boxes}/{ids[1]}/boxes", json={"rev": 0, "boxes": [], "complete": True})
    url = f"/api/projects/{pid}/images"
    counts = {
        marks: client.get(url, params={"type": "detection", "marks": marks}).json()["total"]
        for marks in ("complete", "boxes", "empty")
    }
    assert counts == {"complete": 2, "boxes": 1, "empty": 2}
    wrong = client.get(url, params={"type": "detection", "marks": "other"})
    assert (wrong.status_code, wrong.json()["code"]) == (422, "invalid_request")


def test_class_id_repeats_for_a_union_and_composes_with_the_other_filters(client, pid, ids):
    labels = client.app.state.labels
    put(client, pid, ids[0], "c001", 0)
    put(client, pid, ids[1], "c002", 0)
    labels.suggest_many(
        pid,
        [
            (ids[2], {"class": "c001", "score": 0.5, "level": "uncertain", "model": 1, "run": "r1"}),
            (ids[3], {"class": "c002", "score": 0.5, "level": "likely", "model": 1, "run": "r1"}),
        ],
    )
    url = f"/api/projects/{pid}/images"

    def listed(**params):
        body = client.get(url, params=params).json()
        return body["total"], [item["id"] for item in body["items"]]

    assert listed(class_id="c001") == (1, [ids[0]])
    assert listed(class_id=["c001", "c002"]) == (2, [ids[0], ids[1]])
    assert listed(class_id=["c001", "c002"], state="unlabeled") == (0, [])
    assert listed(class_id=["c001", "c002"], suggested=True, sort="review") == (2, [ids[2], ids[3]])
    assert listed(class_id="c001", level="uncertain") == (1, [ids[2]])
    assert listed(class_id="c002", level="uncertain") == (0, [])
    assert listed(class_id="c099") == (0, [])
    summary = f"/api/projects/{pid}/types/classification/labels/summary"
    one = client.get(summary, params={"class_id": "c001"}).json()
    assert one["suggestions"]["total"] == 2 and one["per_class"] == {"c001": 1, "c002": 1}
    both = client.get(summary, params={"class_id": ["c001", "c002"]}).json()["suggestions"]
    assert both["total"] == 4 and both["to_review"] == listed(class_id=["c001", "c002"], suggested=True)[0]
    assert both["labeled"] == listed(class_id=["c001", "c002"], state="labeled")[0]


def test_more_than_fifty_class_ids_are_a_422(client, pid, ids):
    many = [f"c{number:03d}" for number in range(51)]
    assert client.get(f"/api/projects/{pid}/images", params={"class_id": many}).status_code == 422
    summary = f"/api/projects/{pid}/types/classification/labels/summary"
    assert client.get(summary, params={"class_id": many}).status_code == 422
    assert client.get(summary, params={"class_id": many[:50]}).status_code == 200


def test_status_splits_the_images_of_boxes_into_four_states_that_add_up(client, pid, ids, boxes):
    box = {"class_id": "c003", "bbox": [0.1, 0.1, 0.4, 0.4]}
    client.put(f"{boxes}/{ids[0]}/boxes", json={"rev": 0, "boxes": [box], "complete": True})  # complete
    client.put(f"{boxes}/{ids[1]}/boxes", json={"rev": 0, "boxes": [], "complete": True})  # no object
    client.put(f"{boxes}/{ids[2]}/boxes", json={"rev": 0, "boxes": [box]})  # in progress
    url = f"/api/projects/{pid}/images"

    def listed(*states, **extra):
        body = client.get(url, params={"type": "detection", "status": list(states), **extra}).json()
        return body["total"], [item["id"] for item in body["items"]]

    assert listed("complete") == (1, [ids[0]])
    assert listed("no_object") == (1, [ids[1]])
    assert listed("in_progress") == (1, [ids[2]])
    assert listed("to_label") == (1, [ids[3]])
    assert listed("complete", "no_object") == (2, [ids[0], ids[1]])
    assert listed("in_progress", class_id="c003") == (1, [ids[2]])
    assert listed("in_progress", class_id="c004") == (0, [])
    summary = client.get(f"/api/projects/{pid}/types/detection/labels/summary").json()
    assert summary["status"] == {"to_label": 1, "in_progress": 1, "complete": 1, "no_object": 1, "kept": 0}
    counts = summary["suggestions"]
    assert sum(summary["status"].values()) + counts["to_review"] == counts["total"] == 4
    scoped = client.get(f"{boxes}/summary", params={"class_id": "c003"}).json()["status"]
    assert scoped == {"to_label": 0, "in_progress": 1, "complete": 1, "no_object": 0, "kept": 0}
    # the old filter keeps its meaning for one release
    legacy = client.get(url, params={"type": "detection", "marks": "complete"}).json()["total"]
    assert legacy == 2


def test_every_image_and_label_of_boxes_carries_its_state_and_classification_none(client, pid, ids, boxes):
    box = {"class_id": "c003", "bbox": [0.1, 0.1, 0.4, 0.4]}
    written = [
        client.put(f"{boxes}/{ids[0]}/boxes", json={"rev": 0, "boxes": [box], "complete": True}).json(),
        client.put(f"{boxes}/{ids[1]}/boxes", json={"rev": 0, "boxes": [], "complete": True}).json(),
        client.put(f"{boxes}/{ids[2]}/boxes", json={"rev": 0, "boxes": [], "absent": ["c004"]}).json(),
    ]
    assert [out["status"] for out in written] == ["complete", "no_object", "in_progress"]
    assert client.get(f"{boxes}/{ids[3]}").json()["status"] == "to_label"
    url = f"/api/projects/{pid}/images"
    items = client.get(url, params={"type": "detection"}).json()["items"]
    states = {item["id"]: item["status"] for item in items}
    assert [states[image] for image in ids[:4]] == ["complete", "no_object", "in_progress", "to_label"]
    assert {item["status"] for item in client.get(url).json()["items"]} == {None}  # classification
    label = client.get(f"/api/projects/{pid}/types/classification/labels/{ids[0]}").json()
    assert label["status"] is None


def test_status_is_refused_for_classification_and_for_an_unknown_state(client, pid, ids, boxes):
    url = f"/api/projects/{pid}/images"
    wrong = client.get(url, params={"status": "complete"})
    assert (wrong.status_code, wrong.json()["code"]) == (422, "invalid_request")
    assert client.get(url, params={"type": "detection", "status": "other"}).status_code == 422
    assert client.get(f"/api/projects/{pid}/types/classification/labels/summary").json()["status"] is None


SUGGESTED = [
    {"class": "c003", "bbox": [0.1, 0.1, 0.4, 0.4], "score": 0.9, "level": "likely"},
    {"class": "c004", "bbox": [0.5, 0.5, 0.4, 0.4], "score": 0.4, "level": "uncertain"},
]


def suggest(client, pid, image_id):
    client.app.state.labels.suggest_boxes_many(
        pid, [(image_id, {"boxes": SUGGESTED, "model": 2, "run": "j9"})]
    )


def test_the_suggested_boxes_of_an_image_are_read_and_answered_one_at_a_time(client, pid, ids, boxes):
    suggest(client, pid, ids[0])
    types = f"/api/projects/{pid}/types/detection/suggestions"
    seen = client.get(f"{types}/{ids[0]}").json()
    assert (seen["has_suggestion"], seen["model"], seen["run"], seen["rejected_boxes"]) == (True, 2, "j9", 0)
    assert [(item["id"], item["class_id"], item["level"]) for item in seen["boxes"]] == [
        ("s1", "c004", "uncertain"),
        ("s2", "c003", "likely"),
    ]
    assert client.get(f"{types}/{ids[1]}").json()["boxes"] == []
    base = {"rev": seen["rev"], "run": "j9"}
    refused = client.post(
        f"{types}/{ids[0]}/review", json={**base, "ops": [{"id": "s1", "action": "reject"}]}
    )
    assert refused.status_code == 200
    again = client.get(f"{types}/{ids[0]}").json()
    assert [item["id"] for item in again["boxes"]] == ["s2"] and again["rejected_boxes"] == 1
    stale = client.post(
        f"{types}/{ids[0]}/review",
        json={"rev": again["rev"], "run": "j1", "ops": [{"id": "s2", "action": "accept"}]},
    )
    assert (stale.status_code, stale.json()["code"]) == (409, "suggestion_changed")
    done = client.post(
        f"{types}/{ids[0]}/review",
        json={"rev": again["rev"], "run": "j9", "ops": [{"id": "s2", "action": "accept"}]},
    )
    assert done.status_code == 200 and done.json()["objects"][0]["source"] == "confirmed"
    assert done.json()["objects"][0]["from"]["run"] == "j9"
    assert client.get(f"{types}/{ids[0]}").json()["has_suggestion"] is False


def test_an_image_marked_as_having_no_object_is_listed_to_check_and_answered_like_a_suggestion(
    client, pid, ids, boxes
):
    for image_id in ids[:2]:
        client.put(f"{boxes}/{image_id}/boxes", json={"rev": 0, "boxes": [], "complete": True})
    suggest(client, pid, ids[2])  # an image nobody labelled: in the review, not to check
    client.app.state.labels.suggest_checks_many(
        pid,
        [(image_id, {"boxes": SUGGESTED, "model": 2, "run": "j9"}) for image_id in ids[:2]],
        annotation_type="detection",
    )
    url = f"/api/projects/{pid}/images"
    listed = client.get(url, params={"type": "detection", "suggested": True, "check": True}).json()
    assert listed["total"] == 2 and [item["id"] for item in listed["items"]] == ids[:2]
    everything = client.get(url, params={"type": "detection", "suggested": True}).json()["total"]
    assert everything == 3
    counts = client.get(f"/api/projects/{pid}/types/detection/labels/summary").json()["suggestions"]
    assert (counts["to_review"], counts["check"]) == (3, 2)
    types = f"/api/projects/{pid}/types/detection/suggestions"
    seen = client.get(f"{types}/{ids[0]}").json()
    assert seen["has_suggestion"] and all(item["check"] for item in seen["boxes"])
    assert client.get(f"{types}/{ids[2]}").json()["boxes"][0]["check"] is False
    accepted = client.post(
        f"{types}/{ids[0]}/review",
        json={"rev": seen["rev"], "run": "j9", "ops": [{"id": "s2", "action": "accept"}]},
    ).json()
    assert accepted["complete"] is False and accepted["objects"][0]["class"] == "c003"
    other = client.get(f"{types}/{ids[1]}").json()
    ops = [{"id": item["id"], "action": "reject"} for item in other["boxes"]]
    rejected = client.post(
        f"{types}/{ids[1]}/review", json={"rev": other["rev"], "run": "j9", "ops": ops}
    ).json()
    assert rejected["complete"] is True and rejected["objects"] == []
    after = client.get(f"/api/projects/{pid}/types/detection/labels/summary").json()["suggestions"]
    assert after["check"] == 0


def test_a_suggested_box_moved_before_the_answer_is_saved_as_corrected_in_one_write(client, pid, ids, boxes):
    suggest(client, pid, ids[0])
    types = f"/api/projects/{pid}/types/detection/suggestions"
    seen = client.get(f"{types}/{ids[0]}").json()
    op = {"id": "s2", "action": "accept", "bbox": [0.12, 0.12, 0.4, 0.4]}
    done = client.post(f"{types}/{ids[0]}/review", json={"rev": seen["rev"], "run": "j9", "ops": [op]})
    assert done.status_code == 200
    box = done.json()["objects"][0]
    assert (box["source"], box["bbox"], box["from"]["suggestion"]) == (
        "corrected",
        [0.12, 0.12, 0.4, 0.4],
        "s2",
    )
    undone = client.post(f"{types}/{ids[0]}/undo", json={"rev": done.json()["rev"]})
    assert undone.status_code == 200 and undone.json()["objects"] == []
    flat = client.post(
        f"/api/projects/{pid}/types/classification/suggestions/{ids[0]}/review",
        json={"rev": 0, "ops": [{"id": "s1", "action": "accept", "bbox": [0.1, 0.1, 0.2, 0.2]}]},
    )
    assert flat.status_code == 422


def test_a_box_accepted_in_a_batch_teaches_only_with_the_explicit_flag(client, pid, ids, boxes):
    types = f"/api/projects/{pid}/types/detection/suggestions"
    for index, flag in ((0, False), (1, True)):
        suggest(client, pid, ids[index])
        body = {"rev": 0, "batch": True, "use_as_example": flag, "ops": [{"id": "s2", "action": "accept"}]}
        saved = client.post(f"{types}/{ids[index]}/review", json=body).json()["objects"][0]
        assert saved["source"] == "accepted_batch" and saved.get("use_as_example", False) is flag
        client.put(
            f"{boxes}/{ids[index]}/boxes",
            json={"rev": 1, "boxes": [{**saved_box(saved)}], "complete": True},
        )
    lines = client.app.state.labels.box_dataset(pid)
    assert [line["image_id"] for line in lines if line["objects"]] == [ids[1]]
    plain = client.post(
        f"{types}/{ids[2]}/review",
        json={"rev": 0, "use_as_example": True, "ops": [{"id": "s1", "action": "accept"}]},
    )
    assert plain.status_code == 422


def saved_box(saved):
    return {"id": saved["id"], "class_id": saved["class"], "bbox": saved["bbox"], "source": saved["source"]}


def test_an_image_stays_in_review_while_a_suggested_box_waits_and_the_counts_follow(client, pid, ids, boxes):
    suggest(client, pid, ids[0])
    types = f"/api/projects/{pid}/types/detection"
    listed = f"/api/projects/{pid}/images"

    def counts():
        return client.get(f"{types}/labels/summary").json()["suggestions"]

    def waiting():
        found = client.get(listed, params={"type": "detection", "suggested": "true"}).json()
        return [item["id"] for item in found["items"]]

    assert (counts()["to_review"], waiting()) == (1, [ids[0]])
    seen = client.get(f"{types}/suggestions/{ids[0]}").json()
    one = client.post(
        f"{types}/suggestions/{ids[0]}/review",
        json={"rev": seen["rev"], "run": "j9", "ops": [{"id": "s2", "action": "accept"}]},
    )
    assert one.status_code == 200 and len(one.json()["objects"]) == 1
    now = counts()
    assert (now["to_review"], waiting()) == (1, [ids[0]])  # a box is accepted, another one still waits
    assert now["to_label"] + now["to_review"] + now["labeled"] == now["total"]
    labeled = client.get(listed, params={"type": "detection", "state": "labeled"}).json()["items"]
    assert ids[0] not in [item["id"] for item in labeled]
    status = client.get(f"{types}/labels/summary").json()["status"]
    assert sum(status.values()) + now["to_review"] == now["total"]
    last = client.post(
        f"{types}/suggestions/{ids[0]}/review",
        json={"rev": one.json()["rev"], "run": "j9", "ops": [{"id": "s1", "action": "reject"}]},
    )
    assert last.status_code == 200
    assert (counts()["to_review"], waiting()) == (0, [])
    rejected = last.json()["rejected"]
    assert [(row["class_id"], row["model"], len(row["bbox"])) for row in rejected] == [
        (rejected[0]["class_id"], 2, 4)
    ]
    forget = {"rev": last.json()["rev"], "class_id": rejected[0]["class_id"]}
    forgotten = client.post(f"{types}/suggestions/{ids[0]}/forget", json=forget)
    assert forgotten.status_code == 200 and forgotten.json()["rejected"][0]["forgotten_at"] is not None


def test_several_boxes_of_an_image_are_accepted_in_one_write_and_taken_back_together(client, pid, ids, boxes):
    suggest(client, pid, ids[0])
    types = f"/api/projects/{pid}/types/detection/suggestions"
    seen = client.get(f"{types}/{ids[0]}").json()
    ops = [{"id": "s1", "action": "accept"}, {"id": "s2", "action": "accept"}]
    body = {"rev": seen["rev"], "run": "j9", "batch": True, "ops": ops}
    done = client.post(f"{types}/{ids[0]}/review", json=body)
    assert done.status_code == 200 and done.json()["rev"] == seen["rev"] + 1
    assert [item["source"] for item in done.json()["objects"]] == ["accepted_batch"] * 2
    assert all(not item.get("use_as_example") for item in done.json()["objects"])
    assert client.get(f"{types}/{ids[0]}").json()["has_suggestion"] is False
    undone = client.post(f"{types}/{ids[0]}/undo", json={"rev": done.json()["rev"]})
    assert undone.status_code == 200 and undone.json()["objects"] == []
    assert [item["id"] for item in client.get(f"{types}/{ids[0]}").json()["boxes"]] == ["s1", "s2"]


def test_a_stale_run_or_mixed_answers_write_nothing_for_several_boxes(client, pid, ids, boxes):
    suggest(client, pid, ids[0])
    types = f"/api/projects/{pid}/types/detection/suggestions"
    rev = client.get(f"{types}/{ids[0]}").json()["rev"]
    ops = [{"id": "s1", "action": "accept"}, {"id": "s2", "action": "accept"}]
    stale = client.post(f"{types}/{ids[0]}/review", json={"rev": rev, "run": "j1", "ops": ops})
    assert (stale.status_code, stale.json()["code"]) == (409, "suggestion_changed")
    mixed = [{"id": "s1", "action": "accept"}, {"id": "s2", "action": "reject"}]
    assert client.post(f"{types}/{ids[0]}/review", json={"rev": rev, "ops": mixed}).status_code == 422
    twice = [{"id": "s1", "action": "accept"}, {"id": "s1", "action": "accept"}]
    assert client.post(f"{types}/{ids[0]}/review", json={"rev": rev, "ops": twice}).status_code == 422
    missing = [{"id": "s1", "action": "accept"}, {"id": "s9", "action": "accept"}]
    refused = client.post(f"{types}/{ids[0]}/review", json={"rev": rev, "ops": missing})
    assert refused.status_code == 409
    assert len(client.get(f"{types}/{ids[0]}").json()["boxes"]) == 2  # nothing was written
    flat = client.post(
        f"/api/projects/{pid}/types/classification/suggestions/{ids[0]}/review", json={"rev": 0, "ops": ops}
    )
    assert flat.status_code == 422


def test_the_summary_and_the_sample_of_suggested_boxes(client, pid, ids, boxes):
    for image_id in ids[:3]:
        suggest(client, pid, image_id)
    types = f"/api/projects/{pid}/types/detection/suggestions"
    found = client.get(f"{types}/summary").json()
    assert (found["boxes"], found["images"]) == (
        {"likely": 3, "uncertain": 3},
        {"likely": 3, "uncertain": 3},
    )
    assert found["thresholds"][0] == 0.0 and found["thresholds"] == sorted(found["thresholds"])
    params = {"level": "likely", "n": 2, "seed": 5}
    first = client.get(f"{types}/sample", params=params).json()
    assert first == client.get(f"{types}/sample", params=params).json()
    assert len(first["boxes"]) == 2 and {item["level"] for item in first["boxes"]} == {"likely"}
    assert {"image_id", "id", "class_id", "bbox"} <= set(first["boxes"][0])
    assert client.get(f"{types}/sample", params={"level": "likely", "n": 0}).status_code == 422
    assert client.get(f"{types}/sample", params={"level": "dont_know"}).status_code == 422
    flat = client.get(f"/api/projects/{pid}/types/nothing/suggestions/summary")
    assert (
        flat.status_code == 422 and flat.json()["code"] == "type_not_available"
    )  # not "check annotation_type"
    assert client.get(f"{types}/summary", params={"job": 1}).status_code == 422


def test_the_bound_of_a_checked_sample_follows_the_count_of_wrong_boxes(client, pid, boxes):
    types = f"/api/projects/{pid}/types/detection/suggestions"
    assert client.get(f"{types}/bound", params={"checked": 30}).json() == {"checked": 30, "wrong": 0, "k": 10}
    assert client.get(f"{types}/bound", params={"checked": 30, "wrong": 1}).json()["k"] == 5
    assert client.get(f"{types}/bound", params={"checked": 3, "wrong": 4}).status_code == 422
    flat = f"/api/projects/{pid}/types/nothing/suggestions/bound"
    assert client.get(flat, params={"checked": 3}).json()["code"] == "type_not_available"
    gone = client.get("/api/projects/nope/types/detection/suggestions/bound", params={"checked": 3})
    assert gone.status_code == 404 and gone.json()["code"] == "project_not_found"
    lacking = client.get(f"/api/projects/{pid}/types/segmentation/suggestions/bound", params={"checked": 3})
    assert lacking.status_code == 404 and lacking.json()["code"] == "type_not_found"


def test_accept_likely_is_a_light_job_that_writes_a_batch_and_never_the_uncertain_boxes(
    client, pid, ids, boxes
):
    for image_id in ids[:3]:
        suggest(client, pid, image_id)
    types = f"/api/projects/{pid}/types/detection/suggestions"
    queued = client.post(f"{types}/accept-likely", json={})
    assert queued.status_code == 202 and queued.json()["kind"] == "box_accept_likely"
    client.app.state.scheduler.wait(queued.json()["id"], 60)
    done = client.get(f"/api/jobs/{queued.json()['id']}").json()
    assert done["state"] == "done" and (done["result"]["accepted"], done["result"]["images"]) == (3, 3)
    label = client.get(f"{boxes}/{ids[0]}").json()
    assert [item["source"] for item in label["objects"]] == ["accepted_batch"]
    assert [item["id"] for item in client.get(f"{types}/{ids[0]}").json()["boxes"]] == ["s1"]
    assert client.post(f"{types}/accept-likely", json={"job": 1}).status_code == 422
    flat = f"/api/projects/{pid}/types/nothing/suggestions/accept-likely"
    assert client.post(flat, json={}).json()["code"] == "type_not_available"


def test_rejected_boxes_does_not_count_a_rejection_the_person_forgot(client, pid, ids, boxes):
    suggest(client, pid, ids[0])
    types = f"/api/projects/{pid}/types/detection/suggestions"
    seen = client.get(f"{types}/{ids[0]}").json()
    rejected = client.post(
        f"{types}/{ids[0]}/review",
        json={"rev": seen["rev"], "run": "j9", "ops": [{"id": "s1", "action": "reject"}]},
    )
    assert client.get(f"{types}/{ids[0]}").json()["rejected_boxes"] == 1
    labels = client.app.state.labels
    labels.forget_rejection(pid, ids[0], rejected.json()["rev"], "c004", annotation_type="detection")
    assert client.get(f"{types}/{ids[0]}").json()["rejected_boxes"] == 0


def test_a_review_with_a_box_that_is_not_finite_is_refused_and_a_moved_accept_undoes_to_the_model_box(
    client, pid, ids, boxes
):
    suggest(client, pid, ids[0])
    types = f"/api/projects/{pid}/types/detection/suggestions"
    seen = client.get(f"{types}/{ids[0]}").json()
    raw = '{"rev": %d, "run": "j9", "ops": [{"id": "s2", "action": "accept", "bbox": [0.1, 0.1, NaN, 0.2]}]}'
    bad = client.post(
        f"{types}/{ids[0]}/review", content=raw % seen["rev"], headers={"content-type": "application/json"}
    )
    assert (bad.status_code, bad.json()["code"]) == (422, "invalid_request")
    op = {"id": "s2", "action": "accept", "bbox": [0.5, 0.5, 0.1, 0.1]}
    done = client.post(f"{types}/{ids[0]}/review", json={"rev": seen["rev"], "run": "j9", "ops": [op]})
    client.post(f"{types}/{ids[0]}/undo", json={"rev": done.json()["rev"]})
    back = client.get(f"{types}/{ids[0]}").json()
    assert next(item for item in back["boxes"] if item["id"] == "s2")["bbox"] == [0.1, 0.1, 0.4, 0.4]


def reserve_url(pid):
    return f"/api/projects/{pid}/types/classification/labels/reserve"


def test_reserving_images_moves_their_labels_into_references_and_promoting_gives_them_back(client, pid, ids):
    assert put(client, pid, ids[0], "c001", 0).status_code == 200
    answer = client.post(reserve_url(pid), json={"image_ids": [ids[0], ids[1]]})
    assert answer.status_code == 200
    body = answer.json()
    assert body["updated"] == [ids[0]] and body["failed"][0]["code"] == "not_reservable"
    summary = client.get(f"/api/projects/{pid}/types/classification/labels/summary").json()
    assert summary["reference"]["total"] == 1 and summary["labeled"] == 0
    promoted = client.post(
        f"/api/projects/{pid}/types/classification/labels/promote", json={"image_ids": [ids[0]]}
    )
    assert promoted.json()["updated"] == [ids[0]]


def test_reserving_a_share_draws_from_the_labelled_images(client, pid, ids):
    for number, image_id in enumerate(ids):
        put(client, pid, image_id, "c001" if number < 2 else "c002", 0)
    answer = client.post(reserve_url(pid), json={"percent": 50}).json()
    assert len(answer["updated"]) == 2 and answer["failed"] == []


def test_a_share_keeps_near_duplicate_groups_whole(client, pid, ids):
    for image_id in ids:
        put(client, pid, image_id, "c001", 0)
    alone = choose_reserved([(image_id, "c001") for image_id in ids], 50, default_seed(pid))
    rest = [image_id for image_id in ids if image_id not in alone]
    pairs = {alone[0]: "g1", rest[0]: "g1", alone[1]: "g2", rest[1]: "g2"}  # a draw of images splits both
    save_groups(client.app.state.labels.projects.path_of(pid), "fp1", 0.95, pairs)
    preview = client.get(f"{reserve_url(pid)}/preview", params={"percent": 50}).json()
    kept = client.post(reserve_url(pid), json={"percent": 50}).json()["updated"]
    assert preview["per_class"] == {"c001": 2} and len(kept) == 2 and len({pairs[i] for i in kept}) == 1


def test_the_preview_of_a_share_says_what_each_class_would_keep_and_the_floor(client, pid, ids):
    # the person learned that 8 images were too few to measure only after learning
    for number, image_id in enumerate(ids):
        put(client, pid, image_id, "c001" if number < 2 else "c002", 0)
    client.post(reserve_url(pid), json={"image_ids": [ids[2]]})  # c002 already keeps one
    preview = client.get(f"{reserve_url(pid)}/preview", params={"percent": 50})
    assert preview.status_code == 200
    body = preview.json()
    assert (body["percent"], body["images"], body["per_class"]) == (50, 1, {"c001": 1})
    assert (body["kept"]["c001"], body["kept"]["c002"], body["floor"]) == (1, 1, 10)
    summary = client.get(f"/api/projects/{pid}/types/classification/labels/summary").json()
    assert summary["reference"]["total"] == 1  # the preview kept nothing
    for percent in (0, 4, 95):
        bad = client.get(f"{reserve_url(pid)}/preview", params={"percent": percent})
        assert bad.status_code == 422


def test_reserving_needs_the_images_or_a_share_and_a_valid_one(client, pid, ids):
    shares = ({"percent": 0}, {"percent": 4}, {"percent": 95})
    for body in ({}, {"image_ids": [ids[0]], "percent": 20}, *shares, {"other": 1}):
        bad = client.post(reserve_url(pid), json=body)
        assert bad.status_code == 422 and bad.json()["code"] == "invalid_request", body
    gone = client.post(f"/api/projects/{pid}/types/anomaly/labels/reserve", json={"percent": 20})
    assert gone.status_code == 404


def test_the_summary_of_boxes_says_whether_the_version_can_call_a_box_likely(client, pid, ids, boxes):
    types = f"/api/projects/{pid}/types/detection/suggestions"
    assert client.get(f"{types}/summary").json()["likely"] is None  # no version yet
    folder = client.app.state.projects.path_of(pid)
    missing = {"status": "unreachable", "more_images": 7, "images_left": 3}
    write_card(folder, 1, {"type": "detection", "levels": {"likely": missing}})
    assert client.get(f"{types}/summary").json()["likely"] == {
        "status": "unreachable",
        "more_images": 7,
        "images_left": 3,
    }
    calibrated = {"status": "calibrated", "answers": 12}
    write_card(folder, 2, {"type": "detection", "levels": {"likely": calibrated}})
    assert client.get(f"{types}/summary").json()["likely"] == {
        "status": "calibrated",
        "more_images": None,
        "images_left": None,
    }
    write_card(folder, 3, {"type": "detection"})
    assert client.get(f"{types}/summary").json()["likely"] is None  # a card without levels


@pytest.fixture
def masks(client, pid):
    """Add the segmentation type with four classes (c003 to c006); give the base URL of its labels."""
    assert client.post(f"/api/projects/{pid}/types", json={"type": "segmentation"}).status_code == 201
    for name in ("Cell", "Dust", "Stain", "Rust"):
        added = client.post(f"/api/projects/{pid}/types/segmentation/classes", json={"name": name})
        assert added.status_code == 201
    return f"/api/projects/{pid}/types/segmentation/labels"


@pytest.mark.parametrize(
    ("shape", "code"),
    [
        ({"class_id": "c003", "kind": "polygon", "points": [[0.1, 0.1], [0.2, 0.2]]}, "shape_degenerate"),
        ({"class_id": "c003", "kind": "polygon"}, "shape_invalid"),
        (
            {"class_id": "c003", "kind": "polygon", "points": [[0, 0], [1, 0], [1, 1]], "png": "x"},
            "shape_invalid",
        ),
        ({"class_id": "c003", "kind": "mask", "points": [[0, 0], [1, 0], [1, 1]]}, "shape_invalid"),
        (
            {"class_id": "c003", "kind": "mask", "rle": {"size": [1, 1], "counts": [1]}, "png": "x"},
            "shape_invalid",
        ),
        ({"class_id": "c003", "kind": "mask"}, "shape_invalid"),
        ({"class_id": "c003", "kind": "mask", "png": "%%%"}, "mask_invalid"),
        ({"class_id": "c003", "kind": "mask", "rle": {"size": [1, 1], "counts": [1]}}, "mask_invalid"),
    ],
)
def test_a_bad_shape_is_refused_with_a_code(client, pid, ids, masks, shape, code):
    answer = client.put(f"{masks}/{ids[0]}/shapes", json={"rev": 0, "shapes": [shape]})
    assert (answer.status_code, answer.json()["code"]) == (422, code)


def test_shapes_on_another_type_or_image_are_refused(client, pid, ids, masks):
    triangle = {"class_id": "c003", "kind": "polygon", "points": [[0.1, 0.1], [0.5, 0.1], [0.3, 0.6]]}
    other = client.put(
        f"/api/projects/{pid}/types/classification/labels/{ids[0]}/shapes", json={"rev": 0, "shapes": []}
    )
    assert (other.status_code, other.json()["code"]) == (422, "type_not_available")
    missing = client.put(f"{masks}/{MISSING}/shapes", json={"rev": 0, "shapes": [triangle]})
    assert missing.status_code == 404
    absent = {"rev": 0, "shapes": [triangle], "absent": ["c003"]}
    refused = client.put(f"{masks}/{ids[0]}/shapes", json=absent)
    assert (refused.status_code, refused.json()["code"]) == (422, "absent_has_shapes")


def test_box_flags_are_saved_read_and_kept_when_a_client_sends_none(client, pid, ids, boxes):
    box = {"class_id": "c003", "bbox": [0.1, 0.2, 0.3, 0.3], "occluded": True, "difficult": False}
    saved = client.put(f"{boxes}/{ids[0]}/boxes", json={"rev": 0, "boxes": [box]}).json()
    item = saved["objects"][0]
    assert item["occluded"] is True and "difficult" not in item and "truncated" not in item
    plain = {"id": item["id"], "class_id": "c003", "bbox": [0.1, 0.2, 0.3, 0.3]}
    again = client.put(f"{boxes}/{ids[0]}/boxes", json={"rev": saved["rev"], "boxes": [plain]}).json()
    assert again["rev"] == saved["rev"] and again["objects"] == saved["objects"]
    off = {**plain, "occluded": False, "truncated": True}
    final = client.put(f"{boxes}/{ids[0]}/boxes", json={"rev": again["rev"], "boxes": [off]}).json()
    assert final["objects"][0]["truncated"] is True and "occluded" not in final["objects"][0]
    assert client.get(f"{boxes}/{ids[0]}").json()["objects"] == final["objects"]


def test_the_objects_of_a_class_move_to_another_class_so_it_can_be_deleted(client, pid, ids, boxes):
    body = {"rev": 0, "boxes": [{"class_id": "c003", "bbox": [0.1, 0.1, 0.5, 0.5]}], "complete": True}
    assert client.put(f"{boxes}/{ids[0]}/boxes", json=body).status_code == 200
    classes = f"/api/projects/{pid}/types/detection/classes"
    assert client.delete(f"{classes}/c003").status_code == 409  # in use
    move = {"image_ids": [ids[0], ids[1]], "from_class_id": "c003", "class_id": "c004"}
    moved = client.post(f"{boxes}/move", json=move)
    assert moved.status_code == 200 and moved.json() == {"updated": [ids[0]], "failed": [], "objects": 1}
    assert client.get(f"{boxes}/{ids[0]}").json()["objects"][0]["class"] == "c004"
    assert client.delete(f"{classes}/c003").status_code == 204
    flat = f"/api/projects/{pid}/types/classification/labels/move"
    same = {**move, "class_id": "c001", "from_class_id": "c002"}
    assert client.post(flat, json=same).json()["code"] == "type_not_available"


def test_the_shapes_of_a_class_move_to_another_class(client, pid, ids):
    assert client.post(f"/api/projects/{pid}/types", json={"type": "segmentation"}).status_code == 201
    url = f"/api/projects/{pid}/types/segmentation"
    for name in ("Cell", "Dust"):
        assert client.post(f"{url}/classes", json={"name": name}).status_code == 201
    shape = {"class_id": "c003", "kind": "polygon", "points": [[0.1, 0.1], [0.5, 0.1], [0.3, 0.6]]}
    assert client.put(f"{url}/labels/{ids[0]}/shapes", json={"rev": 0, "shapes": [shape]}).status_code == 200
    move = {"image_ids": [ids[0]], "from_class_id": "c003", "class_id": "c004"}
    assert client.post(f"{url}/labels/move", json=move).json()["objects"] == 1
    summary = client.get(f"{url}/labels/summary").json()
    assert (summary["per_class"], summary["boxes_per_class"]) == (
        {"c003": 0, "c004": 1},
        {"c003": 0, "c004": 1},
    )


def test_accept_likely_queues_nothing_for_a_missing_project_or_type(client, pid):
    jobs = client.app.state.scheduler
    before = len(jobs.list())
    gone = client.post("/api/projects/nope/types/detection/suggestions/accept-likely", json={})
    assert gone.status_code == 404 and gone.json()["code"] == "project_not_found"
    lacking = client.post(f"/api/projects/{pid}/types/segmentation/suggestions/accept-likely", json={})
    assert lacking.status_code == 404 and lacking.json()["code"] == "type_not_found"
    assert len(jobs.list()) == before


def test_every_label_write_lets_the_type_learn_again_on_its_own():
    # promote and reserve change the examples too, so they run the same hook as the other writes
    writes = {
        (route.path, method): [dependency.call for dependency in route.dependant.dependencies]
        for route in labels_api.router.routes
        for method in route.methods
        if method in {"POST", "PUT", "DELETE"}
    }
    assert writes and all(after_label_write in hooks for hooks in writes.values())
