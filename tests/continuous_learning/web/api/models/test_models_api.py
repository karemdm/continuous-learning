"""Tests of models_api."""

import threading
from dataclasses import replace
from functools import partial

from tests.conftest import answer_of, finetune_families, write_colour_image, write_fake_component
from tests.continuous_learning.web.api.models.conftest import (
    BOXES,
    SHAPES,
    TRIANGLE,
    boxes_project,
    project,
    train,
)
from tests.continuous_learning.web.conftest import wait_for_job

from continuous_learning.core.restart import Resume
from continuous_learning.labeling.boxes.boxes import BoxInput
from continuous_learning.labeling.classes.summaries import ObjectImport
from continuous_learning.labeling.shapes.shapes import POLYGON, ShapeInput
from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.detection import measure as detect_measure
from continuous_learning.ml.versions.models import write_card
from continuous_learning.ml.versions.versions import run_path, settle_runs, write_run
from continuous_learning.projects.image_records import Candidate
from continuous_learning.projects.project_models import ANOMALY
from continuous_learning.web.api.models import models_api

WAIT = 60

TYPE = "/types/classification"


def two_versions(client, folder):
    """The colour project with two versions learned from one epoch each."""
    components = Components((write_fake_component(folder / "components"),))
    pid = project(client, folder, finetune_families(), components, write_colour_image)
    train(client, pid, params={"epochs": 1})
    train(client, pid, params={"epochs": 1})
    return pid


def test_a_version_that_a_job_uses_is_refused_with_the_reason(seeded):
    client, pid = seeded("two-versions", two_versions)
    base = f"/api/projects/{pid}{TYPE}"
    release = threading.Event()
    job = client.app.state.scheduler.submit(
        "ml_predict",
        lambda _context: release.wait(WAIT) and {},
        pid,
        {"type": "classification", "model": 2},
    )
    try:
        assert client.get(f"{base}/models/2/impact").json()["busy"] == "ml_predict"
        refused = client.delete(f"{base}/models/2")
        assert refused.status_code == 409 and refused.json()["code"] == "model_in_use"
        assert refused.json()["params"]["reason"] == "ml_predict"
        assert client.get(f"{base}/models/1/impact").json()["busy"] is None
    finally:
        release.set()
        wait_for_job(client, job.id)
    assert client.delete(f"{base}/models/2").status_code == 200


def test_deleting_the_newest_version_takes_its_suggestions_and_leaves_the_labels(seeded):
    client, pid = seeded("two-versions", two_versions)
    base = f"/api/projects/{pid}{TYPE}"
    before = client.get(f"{base}/labels/summary").json()
    # the live loop: m2 suggested on the 24 unlabelled images; Label hides the 20 kept to measure
    assert before["suggestions"]["to_review"] == 4 and before["suggestions"]["model"] == 2
    assert client.get(f"{base}/models/2/impact").json()["suggestions"] == 4  # not the 20 kept
    assert client.get(f"{base}/models/1/impact").json()["suggestions"] == 0  # replaced by m2
    answer = client.delete(f"{base}/models/2").json()
    assert answer["deleted"] == 2 and answer["suggestions"] == 24
    after = client.get(f"{base}/labels/summary").json()
    assert after["suggestions"]["to_review"] == 0 and after["suggestions"]["model"] is None
    assert after["per_class"] == before["per_class"] and after["labeled"] == before["labeled"]
    runs = client.get(f"{base}/runs").json()["runs"]
    assert [(run["model"], run["model_exists"]) for run in runs] == [(2, False), (1, True)]
    assert client.delete(f"{base}/runs/deleted").json() == {"removed": 1}
    assert [run["model"] for run in client.get(f"{base}/runs").json()["runs"]] == [1]


def test_detection_learns_suggests_and_is_reviewed_box_by_box(client, tmp_path, make_image):
    pid, ids = boxes_project(client, tmp_path, make_image)
    base = f"/api/projects/{pid}{BOXES}"
    refused = client.post(f"{base}/train", json={"family": "cls-finetune-timm", "device": "cpu"})
    assert refused.status_code == 422 and refused.json()["code"] == "family_not_of_type"
    assert "det-matching-ntt" in refused.json()["params"]["families"]  # names the families of the type
    named = client.get(f"{base}/models").json()["state"]["default_family"]
    assert named.startswith("det-") and named != "det-derived-regions"  # a family that trains by itself
    default = client.post(f"{base}/train", json={"device": "cpu"}).json()
    assert default.get("code") not in ("family_not_of_type", "family_not_trainable"), default
    response = client.post(f"{base}/train", json={"family": "fake-detect", "device": "cpu"})
    assert response.status_code == 202, response.json()
    job = wait_for_job(client, response.json()["id"])
    assert job["state"] == "done", job
    card = client.get(f"{base}/models/1").json()
    assert card["type"] == "detection" and card["counts"]["instances"] == 16
    listed = client.get(f"{base}/models").json()
    assert [item["number"] for item in listed["models"]] == [1]
    assert listed["state"]["unit"] == "boxes" and listed["state"]["per_class"] == dict.fromkeys(
        listed["models"][0]["classes"], 8
    )
    assert card["measure"]["status"] == "measured" and card["measure"]["n"]["instances"] == 24
    made = client.post(f"{base}/models/1/current").json()
    assert card["suggested"]["n"] == 2  # the training wrote them: no version was current
    assert wait_for_job(client, made["job"]["id"])["result"]["suggested"] == 0
    alone = ids[20]
    label = client.get(f"{base}/labels/{alone}").json()
    assert label["suggestions"] and {item["kind"] for item in label["suggestions"]} == {"box"}
    assert all(item["level"] in ("likely", "uncertain") for item in label["suggestions"])
    held_image = client.get(f"{base}/labels/{ids[8]}").json()
    assert held_image["has_reference"] and held_image["suggestions"] == []  # kept to measure: still blind
    shown = client.get(f"{base}/suggestions/{ids[8]}", params={"include_reference": True}).json()
    assert shown["has_suggestion"]  # "Show suggestion" is the way to see it
    first = label["suggestions"][0]
    review = {"rev": label["rev"], "ops": [{"id": first["id"], "action": "accept"}]}
    accepted = client.post(f"{base}/suggestions/{alone}/review", json=review).json()
    assert accepted["objects"][0]["source"] == "confirmed" and accepted["objects"][0]["from"]["model"] == 1
    undone = client.post(f"{base}/suggestions/{alone}/undo", json={"rev": accepted["rev"]}).json()
    assert undone["objects"] == [] and undone["suggestions"][0]["id"] == first["id"]
    held = client.get(f"{base}/labels/summary").json()["suggestions"]
    assert held["held_back"] == 12  # the reference images stay blind
    predicted = client.post(f"{base}/predict", json={"device": "cpu"})
    assert predicted.status_code == 202 and wait_for_job(client, predicted.json()["id"])["state"] == "done"


MASKS = "/types/segmentation"


def masks_project(client, tmp_path, make_image):
    """A segmentation project: 6 images with a polygon of each class (complete), 2 alone."""
    state = client.app.state
    pid = client.post("/api/projects", json={"name": "Masks", "types": ["segmentation"]}).json()["id"]
    classes = [
        state.classes.add(pid, name, annotation_type="segmentation").id for name in ("Scratch", "Dent")
    ]
    paths = [make_image(tmp_path / "src" / f"{n}.jpg", seed=n, size=(80, 60)) for n in range(8)]
    state.images.ingest(
        pid, [Candidate(path, path.name, "src") for path in paths], lambda *_: None, lambda: False
    )
    names = {record.name: image_id for image_id, record in state.images.load(pid).items()}
    ids = [names[f"{n}.jpg"] for n in range(8)]
    shapes = [ShapeInput(None, class_id, POLYGON, points=TRIANGLE) for class_id in classes]
    for image_id in ids[:6]:
        state.labels.set_shapes(pid, image_id, shapes, 0, annotation_type="segmentation", complete=True)
    return pid, ids


def test_segmentation_learns_is_made_current_and_predicts_through_the_routes(client, tmp_path, make_image):
    pid, ids = masks_project(client, tmp_path, make_image)
    base = f"/api/projects/{pid}{MASKS}"
    before = client.get(f"{base}/models").json()
    assert before["models"] == [] and before["state"]["unit"] == "objects" and before["state"]["can_learn"]
    refused = client.post(f"{base}/train", json={"family": "fake-detect", "device": "cpu"})
    assert refused.status_code == 422 and refused.json()["code"] == "family_not_of_type"
    response = client.post(f"{base}/train", json={"family": "fake-instance", "device": "cpu"})
    assert response.status_code == 202, response.json()
    assert wait_for_job(client, response.json()["id"])["state"] == "done"
    listed = client.get(f"{base}/models").json()
    card = listed["models"][0]
    assert (card["output"], card["provides_scores"], card["type"]) == (
        "instance_masks",
        False,
        "segmentation",
    )
    assert listed["state"]["latest"] == 1 and listed["state"]["per_class"] == dict.fromkeys(
        card["classes"], 6
    )
    made = client.post(f"{base}/models/1/current").json()
    assert made["current"] == 1 and made["job"]["kind"] == "ml_predict"
    assert wait_for_job(client, made["job"]["id"])["result"]["suggested"] == 2
    label = client.get(f"{base}/labels/{ids[7]}").json()
    assert label["suggestions"] and {item["kind"] for item in label["suggestions"]} == {"mask"}
    predicted = client.post(f"{base}/predict", json={"device": "cpu"})
    assert predicted.status_code == 202 and wait_for_job(client, predicted.json()["id"])["state"] == "done"
    assert client.get(f"{base}/models/current").json()["current"] == 1


def test_measuring_a_segmentation_version_again_is_a_job_that_replaces_its_measure(
    client, tmp_path, make_image
):
    pid, ids = masks_project(client, tmp_path, make_image)
    base = f"/api/projects/{pid}{MASKS}"
    response = client.post(f"{base}/train", json={"family": "fake-instance", "device": "cpu"})
    assert wait_for_job(client, response.json()["id"])["state"] == "done"
    assert "measured_again" not in client.get(f"{base}/models/1").json()
    again = client.post(f"{base}/models/1/measure", json={"device": "cpu"})
    assert again.status_code == 202 and again.json()["kind"] == "ml_measure"
    assert wait_for_job(client, again.json()["id"])["state"] == "done"
    assert client.get(f"{base}/models/1").json()["measured_again"]
    assert client.post(f"{base}/models/9/measure").status_code == 404  # no body: the defaults
    assert client.post(f"{base}/models/1/measure", json={"model": 1}).status_code == 422  # the path names it
    assert client.get(f"{base}/models/0").status_code == 422  # versions count from 1


def test_the_errors_of_a_detection_version_are_read_only_and_never_go_under_the_saved_threshold(
    client, tmp_path, make_image
):
    pid, _ = boxes_project(client, tmp_path, make_image)
    base = f"/api/projects/{pid}{BOXES}"
    response = client.post(f"{base}/train", json={"family": "fake-detect", "device": "cpu"})
    assert wait_for_job(client, response.json()["id"])["state"] == "done"
    page = client.get(f"{base}/models/1/errors").json()
    assert page["saved_threshold"] == page["threshold"] == 0.3
    assert set(page["counts_by_kind"]) == {"extra", "duplicate", "wrong_class", "poor_fit", "missed"}
    assert page["total"] == len(page["images"]) <= 12 and "score" not in str(page)
    assert client.get(f"{base}/models/1/errors").json()["looked"] == page["looked"]  # recorded once
    looking = client.get(f"{base}/models/1/errors", params={"threshold": 0.1, "kind": "missed", "limit": 2})
    assert looking.json()["threshold"] == 0.3 and len(looking.json()["images"]) <= 2
    assert client.get(f"{base}/models/1/errors", params={"sort": "best"}).status_code == 422
    (client.app.state.projects.path_of(pid) / "models" / "m1" / "answers.json").unlink()
    gone = client.get(f"{base}/models/1/errors")
    assert gone.status_code == 409 and gone.json()["code"] == "errors_not_available"
    other = client.post("/api/projects", json={"name": "Classes", "types": ["classification"]}).json()["id"]
    assert client.get(f"/api/projects/{other}/types/classification/models/1/errors").status_code == 422


def test_runs_are_paged_by_number_and_a_version_links_back_to_its_run(client, tmp_path, make_image):
    pid, _ = boxes_project(client, tmp_path, make_image)
    base = f"/api/projects/{pid}{BOXES}"
    for _ in range(3):
        response = client.post(f"{base}/train", json={"family": "fake-detect", "device": "cpu"})
        assert wait_for_job(client, response.json()["id"])["state"] == "done"
    page = client.get(f"{base}/runs", params={"limit": 2}).json()
    assert page["total"] == 3 and [run["seq"] for run in page["runs"]] == [3, 2] and page["next"] == 2
    assert page["runs"][0]["kind"] == "finetune" and page["runs"][0]["measure"]["status"] == "measured"
    rest = client.get(f"{base}/runs", params={"limit": 2, "before": page["next"]}).json()
    assert [run["seq"] for run in rest["runs"]] == [1] and rest["next"] is None
    job = page["runs"][0]["job"]
    one = client.get(f"{base}/runs/{job}").json()
    assert one["seq"] == 3 and "history" in one and one["model_exists"] is True
    assert [run["resumed"] for run in page["runs"]] == [0, 0]
    client.app.state.scheduler._entry(job).job.resumed = 1  # the app restarted while it ran
    assert client.get(f"{base}/runs", params={"limit": 2}).json()["runs"][0]["resumed"] == 1
    assert client.get(f"{base}/runs/j9999").status_code == 404
    card = client.get(f"{base}/models/{one['model']}").json()
    assert card["run"] == {"job": job, "seq": 3}
    listed = client.get(f"{base}/models").json()["models"]
    assert {item["number"]: item["run"]["seq"] for item in listed} == {3: 3, 2: 2, 1: 1}


def test_a_training_that_went_on_after_a_stop_keeps_its_epochs_in_the_runs(client):
    pid = client.post("/api/projects", json={"name": "R", "types": ["classification"]}).json()["id"]
    base = f"/api/projects/{pid}{TYPE}"
    scheduler = client.app.state.scheduler
    release = threading.Event()
    params = {"type": "classification", "family": "fake", "variant": "s", "device": "cpu"}
    going = scheduler.submit("ml_train", lambda _context: release.wait(WAIT) and {}, pid, params, lane="cpu")
    project_dir = client.app.state.images.projects.path_of(pid)
    history = [{"epoch": 1, "loss": 0.9}, {"epoch": 2, "loss": 0.5}]
    log = {"type": "classification", "kind": "finetune", "seq": 1, "state": "running", "epochs": 6}
    write_run(project_dir, going.id, {**log, "started": "2026-01-01T10:00:00+00:00", "history": history})
    try:
        scheduler._entry(going.id).job.resumed = 1  # it began after its log: an attempt that went on
        row = client.get(f"{base}/runs").json()["runs"][0]
        one = client.get(f"{base}/runs/{going.id}").json()
        assert (row["history"], row["epochs"], row["resumed"]) == (history, 6, 1)
        assert (one["history"], one["epochs"]) == (history, 6)
    finally:
        release.set()
        wait_for_job(client, going.id)


def test_a_queued_learning_is_on_top_of_the_runs_and_can_be_removed_from_the_queue(client):
    pid = client.post("/api/projects", json={"name": "Q", "types": ["classification"]}).json()["id"]
    base = f"/api/projects/{pid}{TYPE}"
    scheduler = client.app.state.scheduler
    release = threading.Event()
    blocker = scheduler.submit("ml_predict", lambda _context: release.wait(WAIT) and {}, pid, {}, lane="cpu")
    params = {"type": "classification", "family": "fake", "variant": "s", "device": "cpu"}
    waiting = scheduler.submit("ml_train", lambda _context: {}, pid, params, lane="cpu")
    try:
        page = client.get(f"{base}/runs").json()
        assert page["total"] == 1 and page["runs"][0]["job"] == waiting.id
        assert page["runs"][0]["state"] == "queued" and page["runs"][0]["seq"] is None
        assert page["runs"][0]["place"] == 1
        assert client.post(f"/api/jobs/{waiting.id}/cancel").json()["state"] == "cancelled"
        assert client.get(f"{base}/runs").json() == {"runs": [], "total": 0, "next": None}
    finally:
        release.set()
        wait_for_job(client, blocker.id)


def test_measuring_a_detection_version_again_is_a_job_that_shows_the_new_numbers(
    client, tmp_path, make_image
):
    pid, ids = boxes_project(client, tmp_path, make_image)
    base = f"/api/projects/{pid}{BOXES}"
    response = client.post(f"{base}/train", json={"family": "fake-detect", "device": "cpu"})
    assert wait_for_job(client, response.json()["id"])["state"] == "done"
    assert client.get(f"{base}/models/1").json()["measure"]["n"]["images"] == 12
    again = client.post(f"{base}/models/1/measure", json={"device": "cpu"})
    assert again.status_code == 202 and again.json()["kind"] == "ml_measure"
    assert wait_for_job(client, again.json()["id"])["state"] == "done"
    card = client.get(f"{base}/models/1").json()
    assert card["measure"]["n"]["images"] == 12 and card["measured_again"]
    assert client.post(f"{base}/models/9/measure", json={"device": "cpu"}).status_code == 404
    other = client.post("/api/projects", json={"name": "Classes", "types": ["classification"]}).json()["id"]
    refused = client.post(f"/api/projects/{other}/types/classification/models/1/measure", json={})
    assert refused.status_code == 422
    assert refused.json()["params"] == {"type": "classification", "available": "detection, segmentation"}


def test_the_errors_are_cached_until_the_reference_or_the_answers_change(
    client, tmp_path, make_image, monkeypatch
):
    pid, ids = boxes_project(client, tmp_path, make_image)
    base = f"/api/projects/{pid}{BOXES}"
    response = client.post(f"{base}/train", json={"family": "fake-detect", "device": "cpu"})
    assert wait_for_job(client, response.json()["id"])["state"] == "done"
    reads = []
    original = detect_measure.reference_boxes
    monkeypatch.setattr(detect_measure, "reference_boxes", lambda *a: reads.append(1) or original(*a))
    first = client.get(f"{base}/models/1/errors").json()
    client.get(f"{base}/models/1/errors", params={"sort": "missed", "threshold": 0.9})
    assert len(reads) == 1  # filters and sort reuse the view
    inputs = [
        BoxInput(None, cid, bbox)
        for cid, bbox in zip(client.get(f"{base}/models/1").json()["classes"], SHAPES, strict=True)
    ]
    answer_of(
        client.app.state.labels.import_box_reference_batch(
            pid, [ObjectImport(ids[8], tuple(inputs[:1]), True)], "measure_all"
        )
    )
    assert client.get(f"{base}/models/1/errors").json()["total"] >= 0 and len(reads) == 2
    assert first["looked"]


def test_the_review_rounds_start_empty(client, tmp_path, fake_families, fake_components, colour_image):
    pid = project(client, tmp_path, fake_families, fake_components, colour_image)
    assert client.get(f"/api/projects/{pid}{TYPE}/review/rounds").json() == {"rounds": []}


def queue_export(client, pid, asked, *args):
    """Stands for ``submit_model_export``: notes the type, version and folder, and queues an empty job."""
    asked.append(args[-3:])
    return client.app.state.scheduler.submit("ml_export_model", lambda _context: {}, pid, {})


def test_the_review_rounds_of_a_type_whose_label_is_not_a_class_are_empty(client):
    pid = client.post("/api/projects", json={"name": "B", "types": ["detection"]}).json()["id"]
    assert client.get(f"/api/projects/{pid}/types/detection/review/rounds").json() == {"rounds": []}


def test_export_queues_the_job_of_the_folder(
    client, tmp_path, fake_families, fake_components, colour_image, monkeypatch
):
    pid = project(client, tmp_path, fake_families, fake_components, colour_image)
    asked = []
    monkeypatch.setattr(models_api, "submit_model_export", partial(queue_export, client, pid, asked))
    folder = str(tmp_path / "onnx")
    queued = client.post(f"/api/projects/{pid}{TYPE}/models/1/export", json={"folder": folder})
    assert queued.status_code == 202 and queued.json()["kind"] == "ml_export_model"
    assert asked == [("classification", 1, folder)]


def test_export_is_refused_without_onnx_or_for_a_version_that_does_not_exist(
    client, tmp_path, fake_families, fake_components, colour_image, monkeypatch
):
    pid = project(client, tmp_path, fake_families, fake_components, colour_image)
    base = f"/api/projects/{pid}{TYPE}"
    train(client, pid, params={"epochs": 1})
    devices = client.app.state.devices
    probe = devices.get()
    lacking = replace(probe, modules={**probe.modules, "onnx": None})
    monkeypatch.setattr(devices, "get", lambda refresh=False: lacking)
    refused = client.post(f"{base}/models/1/export", json={"folder": str(tmp_path / "onnx")})
    assert refused.status_code == 409 and refused.json()["code"] == "export_not_installed"
    assert "install" in refused.json()["detail"] and "pip" not in refused.json()["detail"]
    assert client.post(f"{base}/models/3/export", json={"folder": str(tmp_path / "x")}).status_code == 404


def test_the_anomaly_state_asks_the_normal_images_of_the_chosen_family(client):
    pid = client.post("/api/projects", json={"name": "N", "types": [ANOMALY]}).json()["id"]
    url = f"/api/projects/{pid}/types/{ANOMALY}/models"
    default = client.get(url).json()["state"]
    assert default["can_learn"] is False and default["reason"] == "need_normal" and default["needed"] == 1
    dino = client.get(url, params={"family": "ano-anomalydino"}).json()["state"]
    assert dino["can_learn"] is False and dino["min_classes"] == 1
    prompts = client.get(url, params={"family": "ano-winclip"}).json()["state"]
    assert prompts["can_learn"] is True and prompts["reason"] is None and prompts["min_classes"] == 0
    unknown = client.get(url, params={"family": "ano-nothing"}).json()["state"]
    assert unknown["can_learn"] is False and unknown["needed"] == 1


def test_the_state_of_boxes_says_whether_boxes_can_be_derived_and_a_derived_card_can_be_stale(client):
    state = client.app.state
    pid = client.post("/api/projects", json={"name": "D", "types": ["detection", "segmentation"]}).json()[
        "id"
    ]
    boxes = state.classes.add(pid, "Scratch", annotation_type="detection").id
    url = f"/api/projects/{pid}{BOXES}/models"
    assert client.get(url).json()["state"]["derived"] == {
        "available": False,
        "reason": "no_version",
        "model": None,
    }
    regions = state.classes.add(pid, "Stain", annotation_type="segmentation").id
    region_card = {
        "type": "segmentation",
        "family": "sem-memory-dense",
        "variant": "vits14",
        "params": {},
        "classes": [regions],
        "artefact": {"kind": "head", "files": ["weights/head.npz"]},
        "support": {"n": 0, "per_class": {}},
    }
    write_card(state.projects.path_of(pid), 1, region_card)
    assert client.get(url).json()["state"]["derived"]["reason"] == "no_common_class"
    renamed = state.classes.add(pid, "Scratch", annotation_type="segmentation").id
    assert renamed
    found = client.get(url).json()["state"]["derived"]
    assert found == {"available": True, "reason": None, "model": 1}
    card = {
        "type": "detection",
        "family": "det-derived-regions",
        "variant": "components",
        "params": {},
        "classes": [boxes],
        "artefact": {"kind": "none", "files": []},
        "support": {"n": 0, "per_class": {}},
        "source": {"type": "segmentation", "model": 1, "family": "sem-memory-dense"},
    }
    write_card(state.projects.path_of(pid), 2, card)
    listed = client.get(url).json()["models"]
    assert listed[0]["stale"] is False and listed[0]["source"]["model"] == 1
    write_card(state.projects.path_of(pid), 3, region_card)
    assert client.get(url).json()["models"][0]["stale"] is True


def test_a_version_and_its_run_show_the_warnings_kept_and_an_old_card_reads_without_them(client):
    state = client.app.state
    pid = client.post("/api/projects", json={"name": "W"}).json()["id"]
    project_dir = state.projects.path_of(pid)
    base = f"/api/projects/{pid}{TYPE}"
    common = {
        "type": "classification",
        "family": "cls-finetune-timm",
        "approach": "finetune",
        "variant": "tiny",
        "params": {"batch_size": 4, "epochs": 3},
        "support": {"n": 6, "per_class": {}},
    }
    write_card(project_dir, 1, {**common, "job": "j1", "warnings": 1})  # made before the warnings were kept
    warned = [{"code": "batch_reduced", "params": {"batch_size": 2, "asked": 4}, "count": 1}]
    write_card(project_dir, 2, {**common, "job": "j2", "warnings": 1, "warned": warned})
    run = {"type": "classification", "kind": "finetune", "seq": 1, "state": "done", "model": 2, "history": []}
    write_run(project_dir, "j2", {**run, "params": common["params"]})
    new = client.get(f"{base}/models/2").json()
    assert new["warned"] == warned and new["params_used"] == {"batch_size": 2}
    assert new["params"]["batch_size"] == 4  # the card keeps what was asked
    old = client.get(f"{base}/models/1").json()
    assert old["warnings"] == 1 and old["warned"] == [] and old["params_used"] == {}
    listed = {item["number"]: item for item in client.get(f"{base}/models").json()["models"]}
    assert listed[2]["warned"] == warned and listed[1]["warned"] == [] and listed[1]["params_used"] == {}
    one = client.get(f"{base}/runs/j2").json()
    assert one["warned"] == warned and one["params_used"] == {"batch_size": 2}
    assert "j1" not in {row["job"] for row in client.get(f"{base}/runs").json()["runs"]}
    assert not run_path(project_dir, "j1").exists()  # reading the runs never writes
    settle_runs(project_dir, (), "2026-12-01T00:00:00+00:00")  # what the start of the app does
    rows = {row["job"]: row for row in client.get(f"{base}/runs").json()["runs"]}
    assert rows["j2"]["params_used"] == {"batch_size": 2} and rows["j1"]["warned"] == []  # j1 rebuilt


def test_a_cancelled_or_failed_run_is_deleted_one_by_one_or_all_at_once(client):
    pid = client.post("/api/projects", json={"name": "D", "types": ["classification"]}).json()["id"]
    base = f"/api/projects/{pid}{TYPE}"
    state = client.app.state
    project_dir = state.projects.path_of(pid)
    release = threading.Event()
    blocker = state.scheduler.submit(
        "ml_predict", lambda _context: release.wait(WAIT) and {}, pid, {}, lane="cpu"
    )
    waiting = state.scheduler.submit("ml_train", lambda _context: {}, pid, {}, lane="cpu")
    for job, run_state, seq in ((waiting.id, "cancelled", 1), ("j9001", "failed", 2), ("j9002", "done", 3)):
        write_run(project_dir, job, {"type": "classification", "state": run_state, "seq": seq})
    (state.workspace.root / "runs" / "j9001").mkdir(parents=True)
    (state.workspace.root / "runs" / "j9001" / "checkpoint.pt").write_bytes(b"c" * 500)
    rows = {run["job"]: run for run in client.get(f"{base}/runs").json()["runs"]}
    assert rows["j9001"]["kept_bytes"] > 500 and "kept_bytes" not in rows["j9002"]
    refused = client.delete(f"{base}/runs/{waiting.id}")
    assert refused.status_code == 409 and refused.json()["code"] == "job_active"
    done = client.delete(f"{base}/runs/j9002")
    assert done.status_code == 409 and done.json()["code"] == "run_not_deletable"
    assert client.delete(f"{base}/runs/stopped").json() == {
        "removed": 1,
        "freed": rows["j9001"]["kept_bytes"],
    }
    assert not (state.workspace.root / "runs" / "j9001").exists()
    client.post(f"/api/jobs/{waiting.id}/cancel")
    release.set()
    wait_for_job(client, blocker.id)
    assert client.delete(f"{base}/runs/{waiting.id}").json()["removed"] == 1
    assert client.get(f"/api/jobs/{waiting.id}").status_code == 404
    assert client.delete(f"{base}/runs/{waiting.id}").status_code == 404
    assert [run["job"] for run in client.get(f"{base}/runs").json()["runs"]] == ["j9002"]


def test_a_paused_run_that_can_go_on_says_so_in_the_list_and_on_its_own(client):
    pid = client.post("/api/projects", json={"name": "P", "types": ["classification"]}).json()["id"]
    base = f"/api/projects/{pid}{TYPE}"
    state = client.app.state
    with state.scheduler.hold():
        kept = state.scheduler.submit("ml_train", lambda _context: {}, pid, {}, resume=Resume("ml_train", {}))
        plain = state.scheduler.submit("ml_train", lambda _context: {}, pid, {})
        for job in (kept, plain):
            state.scheduler.cancel(job.id)
    for seq, job in enumerate((kept, plain), start=1):
        record = {"type": "classification", "state": "cancelled", "seq": seq}
        write_run(state.projects.path_of(pid), job.id, record)
    rows = {run["job"]: run["resumable"] for run in client.get(f"{base}/runs").json()["runs"]}
    assert rows == {kept.id: True, plain.id: False}
    assert client.get(f"{base}/runs/{kept.id}").json()["resumable"] is True


def test_the_impact_and_the_deletions_of_versions_have_a_response_model(client):
    paths = client.get("/api/openapi.json").json()["paths"]
    base = "/api/projects/{project_id}/types/{annotation_type}"
    routes = [
        ("/runs/deleted", "delete"),
        ("/runs/stopped", "delete"),
        ("/runs/{job}", "delete"),
        ("/models/{number}/impact", "get"),
        ("/models/{number}", "delete"),
    ]
    for path, method in routes:
        answer = paths[base + path][method]["responses"]["200"]["content"]["application/json"]
        assert "$ref" in answer["schema"]
