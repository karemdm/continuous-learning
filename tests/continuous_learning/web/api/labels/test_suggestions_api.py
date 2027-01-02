"""Tests of web.api.suggestions_api."""

import pytest
from tests.continuous_learning.web.conftest import ANOMALY_TYPE, learn_parts, wait_for_job

from continuous_learning.labeling.classes.summaries import ClassImport
from continuous_learning.ml.versions.models import write_card

TYPE = "types/classification"


@pytest.fixture
def project(client, tmp_path, make_image, fake_components):
    client.app.state.components = fake_components
    pid = client.post("/api/projects", json={"name": "Flowers"}).json()["id"]
    for name in ("Rose", "Tulip", "Daisy"):
        client.post(f"/api/projects/{pid}/{TYPE}/classes", json={"name": name})
    for number in range(12):
        make_image(tmp_path / "src" / f"{number}.jpg", seed=number, size=(60, 40))
    job = client.post(
        f"/api/projects/{pid}/images/import-folder", json={"path": str(tmp_path / "src")}
    ).json()
    assert wait_for_job(client, job["id"])["state"] == "done"
    return pid


@pytest.fixture
def ids(client, project):
    return [item["id"] for item in client.get(f"/api/projects/{project}/images").json()["items"]]


def label(client, project, ids_, class_id):
    done = client.post(
        f"/api/projects/{project}/{TYPE}/labels/bulk", json={"image_ids": ids_, "class_id": class_id}
    )
    assert done.status_code == 200 and done.json()["failed"] == []


def teach(client, project, ids):
    """Two examples of each class: the first six images."""
    for number, class_id in enumerate(("c001", "c002", "c003")):
        label(client, project, ids[number * 2 : number * 2 + 2], class_id)


def learn(client, project, **body):
    body = {"component": "fakenet", "again": True, **body}  # a new version even when no label changed
    response = client.post(f"/api/projects/{project}/{TYPE}/learn", json=body)
    assert response.status_code == 202, response.json()
    job = wait_for_job(client, response.json()["id"])
    assert job["state"] == "done", job
    if job["kind"] == "ml_embed":
        job = wait_for_job(client, job["result"]["next_job"])
        assert job["kind"] == "learn_and_suggest" and job["state"] == "done", job
    return job


def test_a_multi_label_suggestion_lists_every_class_over_its_threshold(client, project, ids):
    client.patch(f"/api/projects/{project}/{TYPE}", json={"multi_label": True})
    for number, classes in enumerate((["c001"], ["c001", "c002"], ["c002", "c003"], ["c003"], [])):
        for image in ids[number * 2 : number * 2 + 2]:
            url = f"/api/projects/{project}/{TYPE}/labels/{image}/classes"
            assert client.put(url, json={"classes": classes, "rev": 0}).status_code == 200
    learn(client, project)
    body = client.get(f"/api/projects/{project}/{TYPE}/suggestions/{ids[-1]}").json()
    assert body["has_suggestion"] is True and isinstance(body["classes"], list)
    assert all(item["class_id"] in ("c001", "c002", "c003") for item in body["classes"])
    assert all(0 <= item["score"] <= 1 for item in body["classes"])


def test_one_class_of_a_multi_label_suggestion_is_rejected_and_the_set_shrinks(client, project, ids):
    client.patch(f"/api/projects/{project}/{TYPE}", json={"multi_label": True})
    sets = [{"class": "c001", "score": 0.9}, {"class": "c002", "score": 0.7}]
    guess = {"class": "c001", "score": 0.9, "level": "likely", "model": 1, "run": "j0001", "classes": sets}
    client.app.state.labels.suggest_many(project, [(ids[0], guess)])
    url = f"/api/projects/{project}/{TYPE}/suggestions/{ids[0]}"
    outside = {"rev": 0, "ops": [{"id": "s1", "action": "reject", "class_id": "c003"}]}
    assert client.post(f"{url}/review", json=outside).json()["code"] == "invalid_request"
    body = {"rev": 0, "ops": [{"id": "s1", "action": "reject", "class_id": "c002"}]}
    assert client.post(f"{url}/review", json=body).status_code == 200
    shown = client.get(url).json()
    assert shown["has_suggestion"] is True and [item["class_id"] for item in shown["classes"]] == ["c001"]


def test_a_rejected_none_of_these_is_listed_says_why_the_next_set_and_can_be_forgotten(client, project, ids):
    client.patch(f"/api/projects/{project}/{TYPE}", json={"multi_label": True})
    none = {"class": "c001", "score": 0.4, "level": "likely", "model": 1, "run": "j0001", "classes": []}
    store = client.app.state.labels
    store.suggest_many(project, [(ids[0], none)])
    url = f"/api/projects/{project}/{TYPE}/suggestions/{ids[0]}"
    rejected = client.post(f"{url}/review", json={"rev": 0, "ops": [{"id": "s1", "action": "reject"}]}).json()
    assert [(item["kind"], item["class_id"]) for item in rejected["rejected"]] == [("none", "c001")]
    store.suggest_many(project, [(ids[0], {**none, "model": 2, "run": "j0002"})])
    shown = client.get(url).json()
    assert ([item["class_id"] for item in shown["classes"]], shown["rejected_none"]) == (["c001"], True)
    forgotten = client.post(f"{url}/forget", json={"rev": rejected["rev"]})
    assert forgotten.json()["rejected"][0]["forgotten_at"] is not None
    assert client.get(url).json()["rejected_none"] is False  # the rejection no longer stands


def test_the_suggestion_of_an_image_has_the_best_classes_and_the_examples_it_looks_like(client, project, ids):
    teach(client, project, ids)
    learn(client, project)
    body = client.get(f"/api/projects/{project}/{TYPE}/suggestions/{ids[8]}").json()
    assert body["has_suggestion"] is True and body["model"] == 1 and body["rev"] == 0
    assert (
        body["level"] in ("likely", "uncertain", "dont_know")
        and body["class_id"] == body["top"][0]["class_id"]
    )
    assert len(body["top"]) == 3 and {item["class_id"] for item in body["top"]} == {"c001", "c002", "c003"}
    assert body["classes"] is None  # one class per image: no set
    assert len(body["near"]) == 3 and {item["image_id"] for item in body["near"]} <= set(ids[:6])
    assert all(item["class_id"] in ("c001", "c002", "c003") for item in body["near"])
    taught = client.get(f"/api/projects/{project}/{TYPE}/suggestions/{ids[0]}").json()
    assert taught["has_suggestion"] is False and taught["near"] == [] and taught["top"] == []


def test_the_suggestion_of_an_image_kept_to_measure_is_held_back_unless_asked(client, project, ids):
    teach(client, project, ids)
    client.app.state.labels.import_references(project, [ClassImport(ids[8], "c001")], "measure_some")
    learn(client, project)
    url = f"/api/projects/{project}/{TYPE}/suggestions/{ids[8]}"
    assert client.get(url).json()["has_suggestion"] is False
    assert client.get(url, params={"include_reference": True}).json()["has_suggestion"] is True


def test_accepting_a_suggestion_makes_a_confirmed_label_that_joins_the_support(client, project, ids):
    teach(client, project, ids)
    learn(client, project)
    open_ = [
        item
        for item in client.get(f"/api/projects/{project}/images").json()["items"]
        if item["suggestion"] is not None and item["suggestion"]["level"] != "dont_know"
    ]
    target = open_[0]
    url = f"/api/projects/{project}/{TYPE}/suggestions/{target['id']}/accept"
    accepted = client.post(url, json={"rev": 0})
    assert accepted.status_code == 200
    body = accepted.json()
    assert (body["source"], body["class_id"], body["rev"]) == (
        "confirmed",
        target["suggestion"]["class_id"],
        1,
    )
    again = client.post(url, json={"rev": 1})
    assert again.status_code == 409 and again.json()["code"] == "no_suggestion"  # it is a label now
    state = client.get(f"/api/projects/{project}/{TYPE}/models").json()["state"]
    assert state["support"] == 7 and state["new_since_last"] == 1


def test_accepting_needs_a_suggestion_a_current_rev_and_not_dont_know(client, project, ids):
    none = client.post(f"/api/projects/{project}/{TYPE}/suggestions/{ids[0]}/accept", json={"rev": 0})
    assert none.status_code == 409 and none.json()["code"] == "no_suggestion"
    teach(client, project, ids)
    learn(client, project)
    stale = client.post(f"/api/projects/{project}/{TYPE}/suggestions/{ids[9]}/accept", json={"rev": 5})
    assert stale.status_code == 409 and stale.json()["code"] == "label_conflict"
    unknown = client.post(f"/api/projects/{project}/{TYPE}/suggestions/{'0' * 16}/accept", json={"rev": 0})
    assert unknown.status_code == 404


def test_a_dont_know_answer_cannot_be_accepted(client, project, ids, monkeypatch):
    teach(client, project, ids)
    learn(client, project)
    labels = client.app.state.labels
    record = labels.get(project, ids[10])
    labels.suggest_many(
        project,
        [(ids[10], {**record.suggestions[0], "level": "dont_know"})],
        annotation_type="classification",
    )
    refused = client.post(f"/api/projects/{project}/{TYPE}/suggestions/{ids[10]}/accept", json={"rev": 0})
    assert refused.status_code == 409 and refused.json()["code"] == "no_suggestion"
    assert client.get(f"/api/projects/{project}/{TYPE}/labels/{ids[10]}").json()["state"] == "unlabeled"


def review(client, project, image, rev, action, class_id=None, **extra):
    op = {"id": "s1", "action": action, **({"class_id": class_id} if class_id else {})}
    return client.post(
        f"/api/projects/{project}/{TYPE}/suggestions/{image}/review", json={"rev": rev, "ops": [op], **extra}
    )


def test_review_accepts_corrects_rejects_and_undo_brings_the_image_back(client, project, ids):
    teach(client, project, ids)
    learn(client, project)
    labels = client.app.state.labels
    for image in ids[6:9]:
        record = labels.get(project, image)
        labels.suggest_many(project, [(image, {**record.suggestions[0], "class": "c001", "level": "likely"})])
    summary = f"/api/projects/{project}/{TYPE}/labels/summary"
    counted = client.get(summary).json()["suggestions"]
    before = counted["to_review"]
    accepted = review(client, project, ids[6], 0, "accept")
    assert accepted.status_code == 200, accepted.json()
    body = accepted.json()
    assert (body["source"], body["class_id"], body["updated"]["via"]) == ("confirmed", "c001", "accept")
    assert body["image_classes"][0]["from"]["model"] == 1
    corrected = review(client, project, ids[7], 0, "correct", "c002").json()
    assert (corrected["source"], corrected["class_id"]) == ("corrected", "c002")
    rejected = review(client, project, ids[8], 0, "reject").json()
    assert rejected["class_id"] is None and rejected["suggestions"] == []
    after = client.get(summary).json()["suggestions"]
    assert after["to_review"] == before - 3 and after["labeled"] == 8
    assert after["to_label"] == counted["to_label"] + 1  # the rejected image is to label again
    assert after["unseen"] == counted["unseen"]  # but its version saw it: it is not new
    listed = client.get(f"/api/projects/{project}/images", params={"suggested": True}).json()["items"]
    assert not {ids[6], ids[7], ids[8]} & {item["id"] for item in listed}
    for image, rev in ((ids[6], 1), (ids[7], 1), (ids[8], 1)):
        undone = client.post(f"/api/projects/{project}/{TYPE}/suggestions/{image}/undo", json={"rev": rev})
        assert undone.status_code == 200 and undone.json()["class_id"] is None
    assert client.get(summary).json()["suggestions"]["to_review"] == before
    again = client.post(f"/api/projects/{project}/{TYPE}/suggestions/{ids[8]}/undo", json={"rev": 2})
    assert again.status_code == 409 and again.json()["code"] == "nothing_to_undo"


def test_a_corrected_class_counts_as_checked_but_an_accepted_one_waits(client, project, ids):
    teach(client, project, ids)
    learn(client, project)
    labels = client.app.state.labels
    for image in ids[6:8]:
        record = labels.get(project, image)
        labels.suggest_many(project, [(image, {**record.suggestions[0], "class": "c001", "level": "likely"})])
    marks = f"/api/projects/{project}/{TYPE}/marks"
    before = client.get(marks).json()["not_checked"]
    assert review(client, project, ids[6], 0, "accept").status_code == 200
    assert client.get(marks).json()["not_checked"] == before + 1
    assert review(client, project, ids[7], 0, "correct", "c002").status_code == 200
    assert client.get(marks).json()["not_checked"] == before + 1


def test_an_answer_to_a_suggestion_a_new_version_replaced_is_refused_and_writes_nothing(client, project, ids):
    teach(client, project, ids)
    first = learn(client, project)
    url = f"/api/projects/{project}/{TYPE}/suggestions/{ids[9]}"
    shown = client.get(url).json()
    assert shown["run"] == first["id"] and shown["model"] == 1
    second = learn(client, project)  # a new version lands while the image is on screen
    stale = review(client, project, ids[9], 0, "accept", run=shown["run"])
    body = stale.json()
    assert stale.status_code == 409 and body["code"] == "suggestion_changed"
    assert (body["params"]["model"], body["params"]["run"]) == (2, second["id"])
    assert body["params"]["suggestion"]["model"] == 2
    label = client.get(f"/api/projects/{project}/{TYPE}/labels/{ids[9]}").json()
    assert (label["state"], label["rev"]) == ("unlabeled", 0)
    alias = client.post(f"{url}/accept", json={"rev": 0, "run": shown["run"]})
    assert alias.status_code == 409 and alias.json()["code"] == "suggestion_changed"
    accepted = review(client, project, ids[9], 0, "accept", run=second["id"])
    assert accepted.status_code == 200 and accepted.json()["source"] == "confirmed"
    undone = client.post(f"{url}/undo", json={"rev": 1})
    assert undone.status_code == 200 and undone.json()["class_id"] is None
    plain = review(client, project, ids[10], 0, "reject")  # an older client sends no run: not checked
    assert plain.status_code == 200
    other = f"/api/projects/{project}/{TYPE}/suggestions/{ids[10]}/undo"
    assert client.post(other, json={"rev": 1, "answer": "keep"}).status_code == 422
    wrong = client.post(other, json={"rev": 1, "answer": "accept"})  # the answer named was not given
    assert wrong.status_code == 409 and wrong.json()["code"] == "nothing_to_undo"
    assert client.post(other, json={"rev": 1, "answer": "reject"}).json()["suggestions"][0]["class"]
    assert client.post(f"{url}/accept", json={"rev": 2, "run": second["id"]}).status_code == 200
    assert review(client, project, ids[11], 0, "accept", run="").status_code == 422


def test_the_next_version_does_not_offer_a_rejected_class_again_until_it_is_forgotten(client, project, ids):
    teach(client, project, ids)
    learn(client, project)
    url = f"/api/projects/{project}/{TYPE}/suggestions/{ids[9]}"
    first = client.get(url).json()
    rejected = review(client, project, ids[9], 0, "reject").json()
    learn(client, project)
    second = client.get(url).json()
    assert second["class_id"] != first["class_id"] and second["level"] in ("uncertain", "dont_know")
    assert client.get(f"/api/projects/{project}/{TYPE}/models").json()["models"][0]["rejections"] == 1
    body = {"rev": rejected["rev"], "class_id": first["class_id"]}
    forgotten = client.post(f"{url}/forget", json=body)
    assert forgotten.status_code == 200
    again = client.post(f"{url}/forget", json={**body, "rev": forgotten.json()["rev"]})
    assert again.status_code == 409 and again.json()["code"] == "nothing_to_undo"
    assert client.get(url).json()["rejected"] == []  # the forgotten rejection is gone from the suggestion too
    learn(client, project)
    assert client.get(url).json()["class_id"] == first["class_id"]
    stale = client.post(f"{url}/forget", json=body)
    assert stale.status_code == 409 and stale.json()["code"] == "label_conflict"


def test_review_is_validated_and_cannot_forge_a_confirmed_label(client, project, ids):
    teach(client, project, ids)
    learn(client, project)
    suggested = client.app.state.labels.get(project, ids[9]).suggestions[0]["class"]
    other = next(item for item in ("c001", "c002", "c003") if item != suggested)
    blank = review(client, project, ids[9], 0, "correct")
    assert blank.status_code == 422 and blank.json()["code"] == "invalid_request"
    assert review(client, project, ids[9], 0, "reject", batch=True).status_code == 422
    assert review(client, project, ids[9], 0, "maybe").status_code == 422
    stale = review(client, project, ids[9], 3, "accept")
    assert stale.status_code == 409 and stale.json()["code"] == "label_conflict"
    none = review(client, project, ids[0], 1, "accept")  # a person labelled it: nothing to review
    assert none.status_code == 409 and none.json()["code"] == "no_suggestion"
    # whatever the client says, accept writes the class the model suggested
    forged = client.post(
        f"/api/projects/{project}/{TYPE}/suggestions/{ids[9]}/review",
        json={"rev": 0, "ops": [{"id": "s1", "action": "accept", "class_id": other}]},
    ).json()
    assert (forged["class_id"], forged["source"]) == (suggested, "confirmed")
    batch = review(client, project, ids[10], 0, "accept", batch=True).json()
    assert batch["source"] == "accepted_batch" and batch["image_classes"][0]["via"] == "batch"


def test_an_image_kept_to_measure_gets_no_chip_level_or_map_after_learning(client, parts):
    pid, by_name, normal, defect = parts
    learn_parts(client, pid, by_name, normal, defect)
    kept = by_name["u1.png"]
    items = {item["id"]: item for item in client.get(f"/api/projects/{pid}/images").json()["items"]}
    assert items[kept]["suggestion"] is None
    assert (
        client.get(f"/api/projects/{pid}/{ANOMALY_TYPE}/suggestions/{kept}").json()["has_suggestion"] is False
    )
    refused = client.get(f"/api/projects/{pid}/{ANOMALY_TYPE}/maps/{kept}")
    assert (refused.status_code, refused.json()["params"]["reason"]) == (404, "kept_to_measure")
    open_image = client.get(f"/api/projects/{pid}/{ANOMALY_TYPE}/suggestions/{by_name['u0.png']}").json()
    assert open_image["has_suggestion"] is True


def test_suggestions_of_a_version_that_no_longer_exists_can_be_cleared(client, project, ids):
    state = client.app.state
    label(client, project, ids[:2], "c001")
    guess = {"class": "c002", "score": 0.9, "level": "likely", "model": 3, "run": "j3"}
    state.labels.suggest_many(project, [(image_id, guess) for image_id in ids[2:5]])
    base = f"/api/projects/{project}/{TYPE}"
    summary = client.get(f"{base}/labels/summary").json()["suggestions"]
    assert (summary["to_review"], summary["model"], summary["orphaned"]) == (3, None, True)
    assert client.post(f"{base}/suggestions/clear").json() == {"cleared": 3}
    after = client.get(f"{base}/labels/summary").json()
    assert after["suggestions"]["to_review"] == 0 and after["suggestions"]["orphaned"] is False
    assert after["labeled"] == 2


def test_suggestions_whose_version_exists_are_not_cleared(client, project, ids):
    state = client.app.state
    write_card(state.projects.path_of(project), 4, {"type": "classification"})
    guess = {"class": "c002", "score": 0.9, "level": "likely", "model": 4, "run": "j4"}
    state.labels.suggest_many(project, [(ids[0], guess)])
    base = f"/api/projects/{project}/{TYPE}"
    summary = client.get(f"{base}/labels/summary").json()["suggestions"]
    assert (summary["model"], summary["orphaned"]) == (4, False)
    refused = client.post(f"{base}/suggestions/clear")
    assert refused.status_code == 409 and refused.json()["code"] == "suggestions_not_orphaned"
    assert client.get(f"{base}/labels/summary").json()["suggestions"]["to_review"] == 1


def test_the_likely_classes_of_a_scope_are_counted_sampled_and_accepted_as_a_batch(client, project, ids):
    client.app.state.labels.suggest_many(
        project,
        [
            (image, {"class": "c001", "score": 0.9 - n / 100, "level": level, "model": 1, "run": "r1"})
            for n, (image, level) in enumerate(zip(ids[:3], ("likely", "likely", "uncertain"), strict=True))
        ],
    )
    base = f"/api/projects/{project}/{TYPE}/suggestions"
    found = client.get(f"{base}/summary").json()
    assert (found["boxes"], found["images"]) == ({"likely": 2, "uncertain": 1}, {"likely": 2, "uncertain": 1})
    drawn = client.get(f"{base}/sample", params={"n": 5}).json()["boxes"]
    assert sorted(item["image_id"] for item in drawn) == sorted(ids[:2])
    assert {tuple(item["bbox"]) for item in drawn} == {(0.0, 0.0, 1.0, 1.0)}
    assert client.post(f"{base}/accept-likely", json={"use_as_example": True}).status_code == 422
    assert client.post(f"{base}/accept-likely", json={"leave_out": [""]}).status_code == 422
    left_out = client.post(f"{base}/accept-likely", json={"leave_out": ids[:2]})  # nothing left to accept
    assert (left_out.status_code, left_out.json()["code"]) == (409, "no_likely_suggestion")
    one_out = client.post(f"{base}/accept-likely", json={"leave_out": ids[:1]})
    kept = wait_for_job(client, one_out.json()["id"])
    assert (kept["params"]["leave_out"], kept["result"]["accepted"]) == (1, 1)
    undone = client.post(f"{base}/undo-likely", json={"images": kept["result"]["written"]})
    assert undone.json()["undone"] == 1
    right = [
        {"image_id": ids[1], "id": item["id"], "run": "r1"} for item in drawn if item["image_id"] == ids[1]
    ]
    queued = client.post(f"{base}/accept-likely", json={"checked": right})  # marked right in the sample
    assert queued.status_code == 202 and queued.json()["kind"] == "class_accept_likely"
    done = wait_for_job(client, queued.json()["id"])
    assert done["state"] == "done" and (done["result"]["accepted"], done["result"]["images"]) == (2, 2)
    assert done["params"]["checked"] == 1
    labels_url = f"/api/projects/{project}/{TYPE}/labels"
    sources = [client.get(f"{labels_url}/{image}").json()["source"] for image in ids[:2]]
    assert sources == ["accepted_batch", "confirmed"]
    assert client.get(f"{base}/summary").json()["images"] == {"likely": 0, "uncertain": 1}
    assert client.post(f"{base}/undo-likely", json={"images": []}).status_code == 422
    back = client.post(f"{base}/undo-likely", json={"images": done["result"]["written"]})
    assert back.status_code == 200 and back.json() == {"undone": 2, "skipped": []}
    pending = client.get(f"{base}/summary").json()["images"]
    assert pending == {"likely": 2, "uncertain": 1}  # pending review again


def suggest_run(client, project, ids, run):
    """Suggest the first class, Likely, on the first two images, from run ``r<model>``."""
    guess = {"class": "c001", "score": 0.9, "level": "likely", "model": int(run[1:]), "run": run}
    client.app.state.labels.suggest_many(project, [(image, guess) for image in ids[:2]])


def test_a_batch_accept_is_refused_when_a_newer_run_replaced_the_sampled_suggestions(client, project, ids):
    suggest_run(client, project, ids, "r1")
    base = f"/api/projects/{project}/{TYPE}/suggestions"
    drawn = client.get(f"{base}/sample", params={"n": 5}).json()
    assert drawn["runs"] == ["r1"] and {item["run"] for item in drawn["boxes"]} == {"r1"}
    checked = [{"image_id": item["image_id"], "id": item["id"], "run": "r1"} for item in drawn["boxes"]]
    suggest_run(client, project, ids, "r2")
    stale = client.post(f"{base}/accept-likely", json={"checked": checked, "runs": drawn["runs"]})
    assert (stale.status_code, stale.json()["code"]) == (409, "sample_changed")
    assert client.get(f"/api/projects/{project}/{TYPE}/labels/{ids[0]}").json().get("source") is None
    fresh = client.post(f"{base}/accept-likely", json={"checked": checked, "runs": ["r2"]})
    done = wait_for_job(client, fresh.json()["id"])
    assert done["result"]["accepted"] == 2
    labels_url = f"/api/projects/{project}/{TYPE}/labels"
    sources = {client.get(f"{labels_url}/{image}").json()["source"] for image in ids[:2]}
    assert sources == {"accepted_batch"}  # checked on the run that was replaced: not confirmed


def detection_with_boxes(client, project, ids):
    """Add detection to the project and suggest a Likely box (0.9) and an Uncertain one (0.4) on three images.

    Args:
        client: the test client.
        project: the project id.
        ids: the image ids.

    Returns:
        The base URL of the suggestions of detection.
    """
    assert client.post(f"/api/projects/{project}/types", json={"type": "detection"}).status_code == 201
    url = f"/api/projects/{project}/types/detection/classes"
    first, second = (client.post(url, json={"name": name}).json()["id"] for name in ("Scratch", "Void"))
    suggested = [
        {"class": first, "bbox": [0.1, 0.1, 0.4, 0.4], "score": 0.9, "level": "likely"},
        {"class": second, "bbox": [0.5, 0.5, 0.4, 0.4], "score": 0.4, "level": "uncertain"},
    ]
    for image_id in ids[:3]:
        client.app.state.labels.suggest_boxes_many(
            project, [(image_id, {"boxes": suggested, "model": 1, "run": "j9"})]
        )
    return f"/api/projects/{project}/types/detection/suggestions"


def test_the_summary_counts_above_a_score_and_says_where_likely_starts(client, project, ids):
    types = detection_with_boxes(client, project, ids)
    found = client.get(f"{types}/summary").json()
    assert found["above"] is None and found["likely_from"] is None  # no version yet
    assert client.get(f"{types}/summary", params={"above": 0.3}).json()["above"] == {"boxes": 6, "images": 3}
    assert client.get(f"{types}/summary", params={"above": 0.5}).json()["above"] == {"boxes": 3, "images": 3}
    assert client.get(f"{types}/summary", params={"above": 1.5}).status_code == 422
    folder = client.app.state.projects.path_of(project)
    calibrated = {"likely_from": 0.62, "likely": {"status": "calibrated"}}
    write_card(folder, 1, {"type": "detection", "levels": calibrated})
    assert client.get(f"{types}/summary").json()["likely_from"] == 0.62


def test_each_step_of_the_summary_keeps_the_box_it_stands_on_and_accepts_it(client, project, ids):
    types = detection_with_boxes(client, project, ids)
    dent = client.post(f"/api/projects/{project}/types/detection/classes", json={"name": "Dent"}).json()["id"]
    exact = {"class": dent, "bbox": [0.2, 0.2, 0.3, 0.3], "score": 0.88585, "level": "uncertain"}
    suggested = {"boxes": [exact], "model": 1, "run": "j9"}
    client.app.state.labels.suggest_boxes_many(project, [(ids[3], suggested)])
    steps = client.get(f"{types}/summary").json()["thresholds"]
    assert all(step == round(step, 2) for step in steps) and 0.88 in steps  # rounded down, never up
    for step in steps:
        counted = client.get(f"{types}/summary", params={"above": step}).json()["above"]["boxes"]
        assert counted >= 1
    assert client.get(f"{types}/summary", params={"above": 0.88}).json()["above"] == {"boxes": 4, "images": 4}
    queued = client.post(f"{types}/accept-likely", json={"min_score": 0.88, "task": None})
    done = wait_for_job(client, queued.json()["id"])
    assert done["result"]["accepted"] == 4  # the same cutoff and the same "at least" as the count


def test_accept_all_above_a_score_takes_the_uncertain_boxes_as_a_batch(client, project, ids):
    types = detection_with_boxes(client, project, ids)
    queued = client.post(f"{types}/accept-likely", json={"min_score": 0.3, "task": None})
    assert queued.status_code == 202 and queued.json()["params"]["min_score"] == "0.3"
    done = wait_for_job(client, queued.json()["id"])
    assert (done["result"]["accepted"], done["result"]["images"]) == (6, 3)
    label = client.get(f"/api/projects/{project}/types/detection/labels/{ids[0]}").json()
    assert [item["source"] for item in label["objects"]] == ["accepted_batch", "accepted_batch"]
    assert not any(item.get("use_as_example") for item in label["objects"])


@pytest.mark.parametrize(
    "body",
    [
        {"min_score": 0.3, "use_as_example": True},
        {"min_score": 0.3, "runs": ["j9"]},
        {"min_score": 0.3, "checked": [{"image_id": "a", "id": "s1"}]},
        {"min_score": 1.2},
    ],
)
def test_a_score_cutoff_goes_without_a_sample_and_within_the_scale(client, project, ids, body):
    types = detection_with_boxes(client, project, ids)
    assert client.post(f"{types}/accept-likely", json=body).status_code == 422


def test_a_score_cutoff_is_refused_for_a_class_of_the_image_and_needs_a_suggestion_above_it(
    client, project, ids
):
    whole = client.post(f"/api/projects/{project}/{TYPE}/suggestions/accept-likely", json={"min_score": 0.3})
    assert whole.status_code == 422 and whole.json()["code"] == "invalid_request"
    types = detection_with_boxes(client, project, ids)
    none = client.post(f"{types}/accept-likely", json={"min_score": 0.95})
    assert none.status_code == 409 and none.json()["code"] == "no_likely_suggestion"


def test_accepting_the_likely_boxes_of_one_task_job_tells_the_job_which_task_and_job(client, project, ids):
    types = detection_with_boxes(client, project, ids)
    task = client.get(f"/api/projects/{project}/tasks").json()["tasks"][0]["id"]
    queued = client.post(f"{types}/accept-likely", json={"task": task, "job": 1})
    assert queued.status_code == 202
    assert (queued.json()["params"]["task"], queued.json()["params"]["job"]) == (task, 1)
    assert wait_for_job(client, queued.json()["id"])["state"] == "done"


def test_boxes_all_found_from_a_text_are_not_described_by_the_version(client, project, ids):
    assert client.post(f"/api/projects/{project}/types", json={"type": "detection"}).status_code == 201
    made = client.post(f"/api/projects/{project}/types/detection/classes", json={"name": "Dent"}).json()["id"]
    found = {"class": made, "bbox": [0.1, 0.1, 0.4, 0.4], "score": 0.3, "level": "uncertain"}
    prompt = {"component": "owlv2", "variant": "base", "text": "a dent"}
    labels = client.app.state.labels
    labels.add_text_boxes_many(
        project, [(ids[0], {"boxes": [{**found, "prompt": prompt}], "model": None, "run": "j5"})]
    )
    too_few = {"likely": {"status": "too_few_examples"}}
    write_card(client.app.state.projects.path_of(project), 1, {"type": "detection", "levels": too_few})
    types = f"/api/projects/{project}/types/detection/suggestions"
    summary = client.get(f"{types}/summary").json()
    assert (summary["model"], summary["likely"]["status"], summary["likely_from"]) == (
        None,
        "from_text",
        None,
    )
    assert client.get(f"{types}/{ids[0]}").json()["boxes"][0]["text"] == "a dent"
    labels.suggest_boxes_many(project, [(ids[1], {"boxes": [found], "model": 1, "run": "j9"})])
    summary = client.get(f"{types}/summary").json()
    assert (summary["model"], summary["likely"]["status"]) == (1, "too_few_examples")
    assert client.get(f"{types}/{ids[1]}").json()["boxes"][0]["text"] is None


def test_boxes_found_from_a_text_are_never_orphaned_and_clear_leaves_them(client, project, ids):
    assert client.post(f"/api/projects/{project}/types", json={"type": "detection"}).status_code == 201
    made = client.post(f"/api/projects/{project}/types/detection/classes", json={"name": "Dent"}).json()["id"]
    found = {"class": made, "bbox": [0.1, 0.1, 0.4, 0.4], "score": 0.3, "level": "uncertain"}
    prompt = {"component": "owlv2", "variant": "base", "text": "a dent"}
    labels = client.app.state.labels
    labels.add_text_boxes_many(
        project, [(ids[0], {"boxes": [{**found, "prompt": prompt}], "model": None, "run": "j5"})]
    )
    base = f"/api/projects/{project}/types/detection"
    summary = client.get(f"{base}/labels/summary").json()["suggestions"]
    assert (summary["to_review"], summary["orphaned"]) == (1, False)
    refused = client.post(f"{base}/suggestions/clear")
    assert refused.status_code == 409 and refused.json()["code"] == "suggestions_not_orphaned"
    labels.suggest_boxes_many(project, [(ids[1], {"boxes": [found], "model": 7, "run": "j9"})])
    assert client.get(f"{base}/labels/summary").json()["suggestions"]["orphaned"] is True
    assert client.post(f"{base}/suggestions/clear").json() == {"cleared": 1}
    after = client.get(f"{base}/labels/summary").json()["suggestions"]
    assert (after["to_review"], after["orphaned"]) == (1, False)
