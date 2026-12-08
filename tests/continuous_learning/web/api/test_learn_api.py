import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from continuous_learning.ml.anomaly import Threshold, map_values
from continuous_learning.ml.anomaly_learn import MAPS_FOLDER, NEED_NORMAL, NEED_NORMAL_FOR_SUGGESTIONS
from continuous_learning.ml.components import Components
from continuous_learning.ml.devices import Device, Probe
from continuous_learning.ml.families import Families
from continuous_learning.ml.models import card_path, read_card, version_dir, write_card
from continuous_learning.ml.versions import write_current

WAIT = 60
TYPE = "types/classification"
ANOMALY_TYPE = "types/anomaly"
FAKE_ANOMALY = Path(__file__).parents[2] / "ml" / "fake_anomaly.py"


class WithoutTimm:
    """A device probe whose ML Python lost the ``ml`` extra (no timm)."""

    python = "ml-python"

    def get(self, refresh=False):
        cpu = Device("cpu", "cpu", "x86", None, 8)
        return Probe(python=self.python, ok=True, devices=(cpu,), modules={"torch": "2.5", "timm": None})


def poll(client, job_id):
    deadline = time.monotonic() + WAIT
    while time.monotonic() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["state"] in ("done", "failed", "cancelled"):
            return job
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} did not end")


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
    assert poll(client, job["id"])["state"] == "done"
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
    body = {"component": "fakenet", **body}
    response = client.post(f"/api/projects/{project}/{TYPE}/learn", json=body)
    assert response.status_code == 202, response.json()
    job = poll(client, response.json()["id"])
    assert job["state"] == "done", job
    if job["kind"] == "ml_embed":
        job = poll(client, job["result"]["next_job"])
        assert job["kind"] == "learn_and_suggest" and job["state"] == "done", job
    return job


def test_it_is_refused_until_two_classes_have_two_examples(client, project, ids):
    state = client.get(f"/api/projects/{project}/{TYPE}/models").json()
    assert state["models"] == [] and state["state"]["can_learn"] is False and state["state"]["support"] == 0
    advice = state["state"]["advice"]  # the rule of fine-tuning, shown next to the family in Models > Train
    assert advice["family"] == "cls-finetune-dinov2" and advice["recommended"] is False
    assert (advice["smallest_class"], advice["verdict"]) == (0, "not_compared")
    refused = client.post(f"/api/projects/{project}/{TYPE}/learn", json={"component": "fakenet"})
    assert refused.status_code == 409 and refused.json()["code"] == "not_enough_examples"
    label(client, project, ids[:2], "c001")
    label(client, project, ids[2:3], "c002")
    state = client.get(f"/api/projects/{project}/{TYPE}/models").json()["state"]
    assert (state["can_learn"], state["classes_ready"], state["support"]) == (False, 1, 3)
    assert state["per_class"] == {"c001": 2, "c002": 1, "c003": 0}


def test_learn_embeds_then_suggests_and_lists_the_card(client, project, ids):
    teach(client, project, ids)
    first = client.post(f"/api/projects/{project}/{TYPE}/learn", json={"component": "fakenet"}).json()
    assert first["kind"] == "ml_embed"  # nothing has an embedding yet: it comes first
    embedded = poll(client, first["id"])
    follow = poll(client, embedded["result"]["next_job"])
    assert follow["kind"] == "learn_and_suggest" and follow["state"] == "done"
    assert follow["result"]["model"] == 1 and follow["result"]["suggested"] == 6
    models = client.get(f"/api/projects/{project}/{TYPE}/models").json()
    assert [card["number"] for card in models["models"]] == [1]
    card = models["models"][0]
    assert card["family"] == "cls-memory-dinov2" and card["support"]["n"] == 6
    assert card["measure"]["status"] == "none"
    assert models["state"] == {**models["state"], "latest": 1, "new_since_last": 0, "can_learn": True}
    second = learn(client, project)  # every image embedded now: the learning is queued at once
    assert second["result"]["model"] == 2
    newest_first = client.get(f"/api/projects/{project}/{TYPE}/models").json()["models"]
    assert [card["number"] for card in newest_first] == [2, 1]
    third = learn(client, project, family="cls-memory-siglip2")  # the family the Models picker chose
    assert third["result"]["family"] == "cls-memory-siglip2"
    assert client.get(f"/api/projects/{project}/{TYPE}/models").json()["models"][0]["family"] == (
        "cls-memory-siglip2"
    )


def test_images_carry_the_suggestion_and_can_be_filtered_by_level(client, project, ids):
    teach(client, project, ids)
    learn(client, project)
    page = client.get(f"/api/projects/{project}/images").json()["items"]
    taught, others = page[:6], page[6:]
    assert all(item["suggestion"] is None and item["label"] is not None for item in taught)
    assert all(item["suggestion"]["level"] in ("likely", "uncertain", "dont_know") for item in others)
    counted = 0
    for level in ("likely", "uncertain", "dont_know"):
        listed = client.get(f"/api/projects/{project}/images", params={"level": level}).json()
        counted += listed["total"]
        assert all(item["suggestion"]["level"] == level and item["label"] is None for item in listed["items"])
    assert counted == 6
    assert client.get(f"/api/projects/{project}/images", params={"level": "sure"}).status_code == 422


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
    assert len(body["near"]) == 3 and {item["image_id"] for item in body["near"]} <= set(ids[:6])
    assert all(item["class_id"] in ("c001", "c002", "c003") for item in body["near"])
    taught = client.get(f"/api/projects/{project}/{TYPE}/suggestions/{ids[0]}").json()
    assert taught["has_suggestion"] is False and taught["near"] == [] and taught["top"] == []


def test_the_suggestion_of_an_image_kept_to_measure_is_held_back_unless_asked(client, project, ids):
    teach(client, project, ids)
    client.app.state.labels.import_reference(project, ids[8], "c001", "measure_some")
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


def test_a_dont_know_answer_cannot_be_rejected(client, project, ids):
    teach(client, project, ids)
    learn(client, project)
    labels = client.app.state.labels
    record = labels.get(project, ids[10])
    labels.suggest_many(
        project,
        [(ids[10], {**record.suggestions[0], "level": "dont_know"})],
        annotation_type="classification",
    )
    refused = review(client, project, ids[10], 0, "reject")
    assert refused.status_code == 409 and refused.json()["code"] == "no_suggestion"
    # nothing was written: the guess is still there and no class was rejected
    kept = labels.get(project, ids[10])
    assert kept.rejected_suggestions == () and kept.suggestions[0]["level"] == "dont_know"


def test_a_correction_is_a_corrected_label_and_only_over_a_suggestion(client, project, ids):
    teach(client, project, ids)
    url = f"/api/projects/{project}/{TYPE}/labels/{ids[7]}"
    blind = client.put(url, json={"class_id": "c001", "rev": 0, "source": "corrected"})
    assert blind.status_code == 422 and blind.json()["code"] == "invalid_request"
    learn(client, project)
    corrected = client.put(url, json={"class_id": "c003", "rev": 0, "source": "corrected"})
    assert corrected.status_code == 200 and corrected.json()["source"] == "corrected"
    plain = client.put(f"/api/projects/{project}/{TYPE}/labels/{ids[8]}", json={"class_id": "c001", "rev": 0})
    assert plain.json()["source"] == "human"
    bad = client.put(url, json={"class_id": "c003", "rev": 1, "source": "model"})
    assert bad.status_code == 422


def test_choosing_the_class_the_model_guessed_counts_as_accepted_never_as_a_correction(client, project, ids):
    teach(client, project, ids)
    learn(client, project)
    labels = client.app.state.labels
    guessed = {image: labels.get(project, image).suggestions[0]["class"] for image in (ids[9], ids[10])}
    via_review = review(client, project, ids[9], 0, "correct", guessed[ids[9]])
    assert via_review.status_code == 200 and via_review.json()["source"] == "confirmed"
    assert via_review.json()["image_classes"][0]["from"]["class"] == guessed[ids[9]]
    url = f"/api/projects/{project}/{TYPE}/labels/{ids[10]}"
    via_put = client.put(url, json={"class_id": guessed[ids[10]], "rev": 0, "source": "corrected"})
    assert via_put.status_code == 200 and via_put.json()["source"] == "confirmed"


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
    before = client.get(summary).json()["suggestions"]["to_review"]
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
    listed = client.get(f"/api/projects/{project}/images", params={"suggested": True}).json()["items"]
    assert not {ids[6], ids[7], ids[8]} & {item["id"] for item in listed}
    for image, rev in ((ids[6], 1), (ids[7], 1), (ids[8], 1)):
        undone = client.post(f"/api/projects/{project}/{TYPE}/suggestions/{image}/undo", json={"rev": rev})
        assert undone.status_code == 200 and undone.json()["class_id"] is None
    assert client.get(summary).json()["suggestions"]["to_review"] == before
    again = client.post(f"/api/projects/{project}/{TYPE}/suggestions/{ids[8]}/undo", json={"rev": 2})
    assert again.status_code == 409 and again.json()["code"] == "nothing_to_undo"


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


def test_the_weights_consent_comes_back_with_the_size_and_the_licence(
    client, project, ids, tmp_path, component_kit
):
    weights = {
        "file": "m.bin",
        "repo": "o/n",
        "revision": "a" * 40,
        "sha256": "b" * 64,
        "bytes": 2_000_000,
        "licence": "Apache-2.0",
    }
    client.app.state.components = Components((component_kit.write(tmp_path / "heavy", weights),))
    teach(client, project, ids)
    refused = client.post(f"/api/projects/{project}/{TYPE}/learn", json={"component": "fakenet"})
    body = refused.json()
    assert refused.status_code == 409 and body["code"] == "weights_consent_required"
    assert (body["params"]["mb"], body["params"]["licence"]) == (2, "Apache-2.0")
    assert [job.kind for job in client.app.state.scheduler.list()] == ["import_images"]


def test_unknown_projects_types_and_bodies_are_refused(client, project):
    missing = client.post(f"/api/projects/p9999/{TYPE}/learn", json={})
    assert missing.status_code == 404 and missing.json()["code"] == "project_not_found"
    wrong_type = client.post(f"/api/projects/{project}/types/nothing/learn", json={})
    assert wrong_type.status_code == 404 and wrong_type.json()["code"] == "type_not_found"
    assert client.post(f"/api/projects/{project}/{TYPE}/learn", json={"head": "forest"}).status_code == 422
    assert client.post(f"/api/projects/{project}/{TYPE}/learn", json={"extra": 1}).status_code == 422
    finetune = client.post(f"/api/projects/{project}/{TYPE}/learn", json={"family": "cls-finetune-timm"})
    assert finetune.status_code == 422 and finetune.json()["code"] == "family_not_memory"
    unknown = client.post(f"/api/projects/{project}/{TYPE}/learn", json={"family": "cls-memory-nothing"})
    assert unknown.status_code == 404 and unknown.json()["code"] == "family_not_found"
    assert client.get(f"/api/projects/{project}/types/nothing/models").status_code == 404


def test_the_orientation_option_embeds_the_images_again_for_its_own_variant(client, project, ids):
    teach(client, project, ids)
    learn(client, project)
    plain = client.get(f"/api/projects/{project}/{TYPE}/models").json()["models"][0]
    assert plain["extractor"]["views"] == 1
    first = client.post(
        f"/api/projects/{project}/{TYPE}/learn", json={"component": "fakenet", "no_orientation": True}
    ).json()
    assert (
        first["kind"] == "ml_embed" and first["params"]["views"] == 4
    )  # a variant of its own: not cached yet
    follow = poll(client, poll(client, first["id"])["result"]["next_job"])
    assert follow["state"] == "done"
    card = client.get(f"/api/projects/{project}/{TYPE}/models").json()["models"][0]
    assert (
        card["extractor"]["views"] == 4
        and card["extractor"]["fingerprint"] != plain["extractor"]["fingerprint"]
    )
    eight = client.post(
        f"/api/projects/{project}/{TYPE}/learn",
        json={"component": "fakenet", "no_orientation": True, "symmetries": 8},
    ).json()
    assert eight["params"]["views"] == 8
    poll(client, poll(client, eight["id"])["result"]["next_job"])
    odd = client.post(f"/api/projects/{project}/{TYPE}/learn", json={"component": "fakenet", "symmetries": 5})
    assert odd.status_code == 422


def test_a_version_says_how_many_of_its_training_images_no_longer_exist(client, project, ids):
    teach(client, project, ids)
    learn(client, project)
    (card,) = client.get(f"/api/projects/{project}/{TYPE}/models").json()["models"]
    assert card["support_missing"] == 0
    gone = client.request(
        "DELETE", f"/api/projects/{project}/images", json={"ids": [ids[0], ids[2], ids[11]]}
    )
    assert gone.status_code == 200
    (card,) = client.get(f"/api/projects/{project}/{TYPE}/models").json()["models"]
    assert card["support"]["n"] == 6 and card["support_missing"] == 2  # ids[11] was not in the support


def test_a_version_made_before_the_list_was_kept_gives_none(client, project, ids, tmp_path):
    teach(client, project, ids)
    learn(client, project)
    (tmp_path / "ws" / "projects" / project / "models" / "m1" / "support.json").unlink()
    (card,) = client.get(f"/api/projects/{project}/{TYPE}/models").json()["models"]
    assert card["support_missing"] is None


def test_the_models_answer_says_which_version_is_current(client, project, ids, tmp_path):
    teach(client, project, ids)
    learn(client, project)
    learn(client, project)
    answer = client.get(f"/api/projects/{project}/{TYPE}/models").json()
    assert [card["number"] for card in answer["models"]] == [2, 1] and answer["current"] is None
    write_current(tmp_path / "ws" / "projects" / project, "classification", 1)  # a person chose the older one
    assert client.get(f"/api/projects/{project}/{TYPE}/models").json()["current"] == 1


def test_a_version_whose_family_lost_its_extra_needs_reinstall(client):
    pid = client.post("/api/projects", json={"name": "Bolts"}).json()["id"]
    folder = client.app.state.projects.path_of(pid)
    write_card(folder, 1, {"type": "classification", "family": "cls-finetune-timm", "support": {"n": 0}})
    write_card(folder, 2, {"type": "classification", "family": "fake-memory", "support": {"n": 0}})
    client.app.state.devices = WithoutTimm()
    models = client.get(f"/api/projects/{pid}/{TYPE}/models").json()["models"]
    assert {card["number"]: card["needs_reinstall"] for card in models} == {1: True, 2: False}
    assert card_path(folder, 1).is_file()


def anomaly_families():
    """The in-tree catalogue where ``ano-anomalydino`` runs the fake anomaly worker on the fake component."""
    families = Families()
    real = families.families["ano-anomalydino"]
    families.families[real.id] = replace(
        real,
        worker=FAKE_ANOMALY,
        requires=(),
        components=("fakenet",),
        variants=({"id": "tiny", "label": "Tiny", "default_for": ["cpu"]},),
    )
    return families


def write_part(path, seed, defect=False):
    rng = np.random.default_rng(seed)
    pixels = np.full((32, 32, 3), 120.0) + rng.normal(0, 4, size=(32, 32, 3))
    if defect:
        pixels[8:24, 8:24] = (240, 20, 20)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8)).save(path)


@pytest.fixture
def parts(client, tmp_path, fake_components):
    """An anomaly project: ten Normal views in five parts, three defects and four images nobody labelled."""
    client.app.state.components = fake_components
    client.app.state.families = anomaly_families()
    pid = client.post("/api/projects", json={"name": "Parts"}).json()["id"]
    classes = client.post(f"/api/projects/{pid}/types", json={"type": "anomaly"}).json()["classes"]
    for number in range(10):
        write_part(tmp_path / "parts" / f"p{number // 2}" / f"n{number}.png", number)
    for number in range(3):
        write_part(tmp_path / "parts" / f"d{number}" / f"d{number}.png", 100 + number, defect=True)
    for number in range(4):
        write_part(tmp_path / "parts" / f"u{number}" / f"u{number}.png", 200 + number, defect=number % 2 == 1)
    job = client.post(
        f"/api/projects/{pid}/images/import-folder", json={"path": str(tmp_path / "parts")}
    ).json()
    assert poll(client, job["id"])["state"] == "done"
    by_name = {item["name"]: item["id"] for item in client.get(f"/api/projects/{pid}/images").json()["items"]}
    return pid, by_name, classes[0]["id"], classes[1]["id"]


def label_anomaly(client, pid, image_ids, class_id):
    done = client.post(
        f"/api/projects/{pid}/{ANOMALY_TYPE}/labels/bulk", json={"image_ids": image_ids, "class_id": class_id}
    )
    assert done.status_code == 200 and done.json()["failed"] == []


def test_the_anomaly_models_say_how_many_normal_images_are_missing(client, parts):
    pid, by_name, normal, _ = parts
    state = client.get(f"/api/projects/{pid}/{ANOMALY_TYPE}/models").json()["state"]
    assert (state["can_learn"], state["reason"]) == (False, NEED_NORMAL)
    label_anomaly(client, pid, [by_name["n0.png"], by_name["n1.png"]], normal)
    state = client.get(f"/api/projects/{pid}/{ANOMALY_TYPE}/models").json()["state"]
    assert (state["can_learn"], state["reason"], state["needed"]) == (True, NEED_NORMAL_FOR_SUGGESTIONS, 3)


def test_the_anomaly_learn_is_refused_without_normal_images(client, parts):
    pid, _, _, _ = parts
    refused = client.post(f"/api/projects/{pid}/{ANOMALY_TYPE}/learn", json={"component": "fakenet"})
    assert (refused.status_code, refused.json()["code"]) == (409, "not_enough_normal")


def test_the_anomaly_learn_runs_at_the_size_asked_for_and_refuses_one_the_family_does_not_have(client, parts):
    pid, by_name, normal, _ = parts
    label_anomaly(client, pid, [by_name[f"n{number}.png"] for number in range(10)], normal)
    url = f"/api/projects/{pid}/{ANOMALY_TYPE}/learn"
    refused = client.post(url, json={"component": "fakenet", "size": 300})
    assert (refused.status_code, refused.json()["code"]) == (422, "family_params_invalid")
    asked = client.post(url, json={"component": "fakenet", "size": 224})
    assert asked.status_code == 202, asked.json()
    assert asked.json()["params"]["resolution"] == "224"
    poll(client, asked.json()["id"])
    default = client.post(url, json={"component": "fakenet"})
    assert default.json()["params"]["resolution"] == "448"
    poll(client, default.json()["id"])


def test_the_anomaly_learn_passes_the_parameters_the_person_changed(client, parts):
    pid, by_name, normal, _ = parts
    label_anomaly(client, pid, [by_name[f"n{number}.png"] for number in range(10)], normal)
    url = f"/api/projects/{pid}/{ANOMALY_TYPE}/learn"
    refused = client.post(url, json={"component": "fakenet", "params": {"k": 9}})
    assert (refused.status_code, refused.json()["code"]) == (422, "family_params_invalid")
    asked = client.post(url, json={"component": "fakenet", "params": {"k": 3}, "size": 224})
    assert asked.status_code == 202, asked.json()
    assert asked.json()["params"]["resolution"] == "224"
    poll(client, asked.json()["id"])
    card = client.get(f"/api/projects/{pid}/{ANOMALY_TYPE}/models").json()["models"][0]
    assert card["params"]["k"] == 3 and card["params"]["resolution"] == 224


def test_the_anomaly_learn_writes_a_version_and_the_maps_of_the_images_nobody_labelled(client, parts):
    pid, by_name, normal, defect = parts
    label_anomaly(client, pid, [by_name[f"n{number}.png"] for number in range(10)], normal)
    label_anomaly(client, pid, [by_name[f"d{number}.png"] for number in range(3)], defect)
    response = client.post(f"/api/projects/{pid}/{ANOMALY_TYPE}/learn", json={"component": "fakenet"})
    assert response.status_code == 202, response.json()
    job = poll(client, response.json()["id"])
    assert (job["kind"], job["state"]) == ("learn_and_suggest", "done"), job
    models = client.get(f"/api/projects/{pid}/{ANOMALY_TYPE}/models").json()
    assert models["models"][0]["artefact"]["kind"] == "bank" and models["state"]["reason"] is None
    shown = client.get(f"/api/projects/{pid}/{ANOMALY_TYPE}/maps/{by_name['u1.png']}")
    assert shown.status_code == 200
    answer = shown.json()
    rows, columns = answer["grid"]
    assert answer["image_id"] == by_name["u1.png"] and len(answer["values"]) == rows * columns
    assert all(0.0 <= value <= 1.0 for value in answer["values"])
    gone = client.get(f"/api/projects/{pid}/{ANOMALY_TYPE}/maps/{by_name['n0.png']}")
    assert (gone.status_code, gone.json()["code"]) == (404, "no_anomaly_map")


def test_the_map_of_an_image_kept_to_measure_is_never_shown(client, parts):
    pid, by_name, _, defect = parts
    client.app.state.labels.import_reference(
        pid, by_name["u1.png"], defect, "measure_some", annotation_type="anomaly"
    )
    refused = client.get(f"/api/projects/{pid}/{ANOMALY_TYPE}/maps/{by_name['u1.png']}")
    assert (refused.status_code, refused.json()["code"]) == (404, "no_anomaly_map")
    assert refused.json()["params"]["reason"] == "kept_to_measure"


def test_the_map_route_needs_a_version_and_the_anomaly_type(client, parts):
    pid, by_name, _, _ = parts
    none = client.get(f"/api/projects/{pid}/{ANOMALY_TYPE}/maps/{by_name['u0.png']}")
    assert (none.status_code, none.json()["params"]["reason"]) == (404, "no_version")
    client.post(f"/api/projects/{pid}/types", json={"type": "classification"})
    wrong = client.get(f"/api/projects/{pid}/{TYPE}/maps/{by_name['u0.png']}")
    assert wrong.status_code == 422


def learn_parts(client, pid, by_name, normal, defect):
    label_anomaly(client, pid, [by_name[f"n{number}.png"] for number in range(10)], normal)
    label_anomaly(client, pid, [by_name[f"d{number}.png"] for number in range(3)], defect)
    client.app.state.labels.import_reference(
        pid, by_name["u1.png"], defect, "measure_some", annotation_type="anomaly"
    )
    response = client.post(f"/api/projects/{pid}/{ANOMALY_TYPE}/learn", json={"component": "fakenet"})
    assert poll(client, response.json()["id"])["state"] == "done"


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


def test_the_map_of_an_image_is_on_the_scale_of_the_version_that_suggests(client, parts):
    pid, by_name, normal, defect = parts
    learn_parts(client, pid, by_name, normal, defect)
    shown = client.get(f"/api/projects/{pid}/{ANOMALY_TYPE}/maps/{by_name['u0.png']}").json()
    project_dir = client.app.state.projects.path_of(pid)
    levels = read_card(project_dir, shown["model"])["levels"]
    path = version_dir(project_dir, shown["model"]) / MAPS_FOLDER / f"{by_name['u0.png']}.npy"
    patches = np.load(path).astype(np.float64)
    threshold = Threshold(levels["threshold"], levels["median"], int(levels["normal_images"]))
    expected = map_values(patches, threshold)
    assert shown["values"] == [round(float(value), 3) for value in expected.reshape(-1)]
