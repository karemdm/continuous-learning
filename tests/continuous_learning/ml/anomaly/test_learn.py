"""Tests of anomaly.learn."""

import json
from dataclasses import replace
from functools import partial

import numpy as np
import pytest
from tests.continuous_learning.ml.anomaly.conftest import (
    TYPE,
    populate,
    reject,
)

from continuous_learning.core.errors_ml import FamilyNotTrainable, NotEnoughNormal
from continuous_learning.ml.anomaly import learn as anomaly_learn
from continuous_learning.ml.anomaly import scores as anomaly_scores
from continuous_learning.ml.anomaly.anomaly import Levels, Threshold
from continuous_learning.ml.anomaly.choice import choose
from continuous_learning.ml.anomaly.compare_anomaly import read_reference_scores
from continuous_learning.ml.anomaly.learn import submit_learn
from continuous_learning.ml.anomaly.threshold_choice import write_choice
from continuous_learning.ml.versions.models import list_cards
from continuous_learning.ml.versions.versions import list_runs, read_answers, read_order


def test_submit_refuses_without_a_normal_image_and_a_family_that_is_not_anomaly(kit):
    with pytest.raises(NotEnoughNormal):
        submit_learn(
            kit.scheduler, kit.images, kit.labels, kit.families, kit.devices, kit.components, kit.pid
        )
    with pytest.raises(FamilyNotTrainable):
        choose(kit.families, kit.devices, kit.components, "cls-memory-dinov2")


def test_the_consent_of_a_research_only_family_carries_its_terms_page(kit, monkeypatch):
    family = kit.families.families["ano-anomalydino"]
    licence = {**family.licence, "research_only": True, "source": "https://terms.example/page"}
    kit.families.families[family.id] = replace(family, licence=licence)
    asked = []
    monkeypatch.setattr(anomaly_learn, "require_consent_all", lambda *args: asked.append(args[-1]))
    populate(kit)
    kit.learn()
    assert asked == ["https://terms.example/page"]


def test_below_five_normal_images_the_bank_is_learned_but_nothing_is_suggested(kit, monkeypatch):
    monkeypatch.setattr(anomaly_learn, "WRITES_ORDER", True)
    made = populate(kit, normal=3, defects=1, kept=0)
    assert kit.learn().state == "done"
    card = list_cards(kit.project_dir, TYPE)[-1]
    assert card["levels"]["threshold"] is None and card["suggested"]["n"] == 0
    assert read_answers(kit.project_dir, card["number"]) == {}
    assert not kit.labels.get(kit.pid, made["open"][0], annotation_type=TYPE).suggestions
    order = read_order(kit.project_dir, card["number"])
    assert sorted(image_id for image_id, _ in order) == sorted(made["open"])
    assert {reason for _, reason in order} == {"variety"}  # no threshold: farthest first only


def test_two_learnings_asked_at_once_queue_one_job_that_both_follow(kit, at_once):
    populate(kit, kept=0)
    args = (kit.scheduler, kit.images, kit.labels, kit.families, kit.devices, kit.components, kit.pid)
    with kit.scheduler.hold():
        first, second = at_once(kit.scheduler, partial(submit_learn, *args, params={"delay_ms": 200}))
    assert first.id == second.id
    kit.scheduler.cancel(first.id)
    ended = kit.scheduler.wait(first.id, timeout=60)
    assert ended.state in ("cancelled", "done")
    if ended.state == "cancelled":
        assert list_cards(kit.project_dir, TYPE) == []
        runs = list_runs(kit.project_dir, TYPE)
        assert (
            runs == [] or runs[0]["state"] == "cancelled"
        )  # a job cancelled while queued never starts a run


def test_a_rejection_flips_the_side_of_its_image_only(kit):
    made = populate(kit)
    assert kit.learn().state == "done"
    abnormal, normal = made["open"][4], made["open"][0]
    reject(kit, abnormal)
    reject(kit, normal)
    assert kit.learn().state == "done"
    card = list_cards(kit.project_dir, TYPE)[-1]
    shown = {
        image_id: kit.labels.get(kit.pid, image_id, annotation_type=TYPE).suggestions[0]
        for image_id in made["open"]
    }
    assert (shown[abnormal]["class"], shown[abnormal]["level"]) == (kit.normal, "uncertain")
    assert (shown[normal]["class"], shown[normal]["level"]) == (kit.defect, "uncertain")
    assert shown[made["open"][5]]["class"] == kit.defect  # an image nobody rejected is still flagged
    assert card["rejections"] == 2
    levels = sum(card["suggested"][level] for level in ("likely", "uncertain", "dont_know"))
    assert levels == card["suggested"]["n"]


def test_rejections_never_change_the_measure(kit):
    made = populate(kit)
    assert kit.learn().state == "done"
    first = list_cards(kit.project_dir, TYPE)[-1]
    for image_id in made["open"]:
        reject(kit, image_id)
    assert kit.learn().state == "done"
    second = list_cards(kit.project_dir, TYPE)[-1]
    assert second["measure"] == first["measure"] and second["levels"] == first["levels"]
    assert read_reference_scores(kit.project_dir, second["number"]) == read_reference_scores(
        kit.project_dir, first["number"]
    )


def test_nearest_defects_uses_the_global_embeddings_of_the_worker():
    vectors = {
        name: np.asarray(row, dtype=np.float32)
        for name, row in {"a": [1.0, 0.0], "b": [0.0, 1.0], "x": [0.9, 0.1], "y": [0.1, 0.9]}.items()
    }
    found = anomaly_learn.nearest_defects(vectors, ["x", "y", "z"], {"a": "d1", "b": "d2"})
    assert found == {"x": "d1", "y": "d2"}
    assert anomaly_learn.nearest_defects(vectors, ["z"], {"a": "d1"}) == {}
    assert anomaly_scores.stack(vectors, []).shape == (0, 0)


def test_read_vectors_normalises_and_refuses_a_file_that_does_not_match(tmp_path):
    assert anomaly_learn.read_vectors(tmp_path, "v.npy", ["a"]) == {}
    np.save(tmp_path / "v.npy", np.asarray([[3.0, 4.0], [0.0, 0.0]], dtype=np.float16))
    found = anomaly_learn.read_vectors(tmp_path, "v.npy", ["a", "b"])
    assert np.allclose(found["a"], [0.6, 0.8]) and np.allclose(found["b"], [0.0, 0.0])
    assert anomaly_learn.read_vectors(tmp_path, "v.npy", ["a"]) == {}


def test_bank_ids_reads_the_ids_of_the_bank(tmp_path):
    assert anomaly_learn.bank_ids(tmp_path) == []
    np.savez(tmp_path / "bank.npz", tokens=np.zeros((2, 3)), ids=np.asarray(["n1", "n2"]))
    assert anomaly_learn.bank_ids(tmp_path) == ["n1", "n2"]
    np.savez(tmp_path / "bank.npz", tokens=np.zeros((2, 3)))
    assert anomaly_learn.bank_ids(tmp_path) == []


def test_order_of_leaves_out_images_without_an_embedding_and_gives_reasons():
    rng = np.random.default_rng(0)
    rows = rng.standard_normal((12, 4)).astype(np.float32)
    rows /= np.linalg.norm(rows, axis=1, keepdims=True)
    vectors = {f"i{index}": row for index, row in enumerate(rows)}
    candidates = [f"i{index}" for index in range(6, 12)] + ["no_vector"]
    scores = {image_id: 0.1 * index for index, image_id in enumerate(candidates)}
    levels = Levels(Threshold(0.3, 0.1, 6), 0.5, 0.05, {}, {}, None, None)
    guesses = {image_id: {"level": "uncertain"} for image_id in candidates}
    order = anomaly_learn.order_of(
        candidates, scores, guesses, levels, vectors, (["i0", "i1", "i2"], ["i3"]), {}, 1
    )
    assert sorted(image_id for image_id, _ in order) == sorted(candidates[:-1])
    assert {reason for _, reason in order} <= {"unsure", "variety", "looks_new"}
    assert anomaly_learn.order_of(["no_vector"], scores, {}, levels, vectors, ([], []), {}, 1) == []


def test_read_scores_without_the_files_is_empty(tmp_path):
    assert anomaly_learn.read_scores(tmp_path, "s.npy", "ids.json") == {}
    np.save(tmp_path / "s.npy", np.zeros(1))
    (tmp_path / "ids.json").write_text(json.dumps({"no": "list"}), encoding="utf-8")
    assert anomaly_learn.read_scores(tmp_path, "s.npy", "ids.json") == {}


def test_the_goal_chosen_last_sets_the_threshold_of_the_next_version(kit):
    populate(kit, kept=20)
    assert kit.learn().state == "done"
    first = list_cards(kit.project_dir, TYPE)[-1]
    assert first["threshold_level"] is None
    goal = {"goal": "false_alarms", "target": 0.0, "chosen_at": "2026-01-01T00:00:00Z"}
    write_choice(kit.project_dir, first["number"], goal)
    assert kit.learn().state == "done"
    second = list_cards(kit.project_dir, TYPE)[-1]
    assert second["threshold_level"] == {
        "goal": "false_alarms",
        "target": 0.0,
        "model": 1,
        "source": "target",
    }
    at = second["measure"]["at_threshold"]
    assert at["counted"] == "cross_fitted"  # each image counted by a threshold chosen without it
    assert at["normal_flagged"]["hits"] <= at["normal_flagged"]["n"] // 4


def test_a_learning_cancelled_after_its_bank_goes_on_without_learning_the_bank_again(kit, monkeypatch):
    populate(kit, kept=0)
    args = (kit.scheduler, kit.images, kit.labels, kit.families, kit.devices, kit.components)
    kit.scheduler.remakes.add(anomaly_learn.RESUME_LEARN, partial(submit_learn, *args))
    started = []
    monkeypatch.setattr(
        anomaly_learn,
        "run_worker",
        partial(run_worker_then_cancel, kit.scheduler, started, anomaly_learn.run_worker),
    )
    job = submit_learn(*args, kit.pid)
    cancelled = kit.scheduler.wait(job.id, timeout=60)
    assert cancelled.state == "cancelled" and cancelled.resumable
    kit.scheduler.resume(job.id)
    done = kit.scheduler.wait(job.id, timeout=60)
    assert done.state == "done", (done.error_code, done.error_params)
    assert started == [
        ("fit", True),
        ("fit", False),
        ("predict", True),
    ]  # the bank is kept, not learned again


def run_worker_then_cancel(scheduler, started, real, python, spec, folder, context, limits=None, *rest):
    """Run a worker and note whether a process started; the first ``fit`` that ends cancels its job."""
    outcome = real(python, spec, folder, context, limits, *rest)
    started.append((spec["op"], bool(outcome.hello)))
    if started == [("fit", True)]:
        scheduler.cancel(context.job_id)
    return outcome
