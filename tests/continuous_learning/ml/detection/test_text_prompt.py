"""Tests of the ``text_prompt`` job: box suggestions from a text per class, with no version."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from tests.continuous_learning.ml.detection.conftest import DetectKit

from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.core.errors_ml import WeightsConsentRequired
from continuous_learning.core.storage import write_json
from continuous_learning.core.workspace import Workspace
from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.core.run_folder import run_dir
from continuous_learning.ml.core.runner import Outcome
from continuous_learning.ml.detection import text_prompt
from continuous_learning.ml.detection.box_predictions import PredictedBox
from continuous_learning.ml.detection.text_files import default_owl_text, text_parts
from continuous_learning.ml.envs.devices import Probe, core_cpu

WAIT = 60
MODULES = {"numpy": "2", "torch": "2", "transformers": "5"}


@pytest.fixture
def kit(tmp_path, make_image, monkeypatch):
    with Workspace.open(tmp_path / "ws") as workspace:
        made = DetectKit(workspace, tmp_path / "src", make_image)
        probe = Probe(python=str(Path(sys.executable)), ok=True, devices=(core_cpu(),), modules=MODULES)
        monkeypatch.setattr(made.devices, "get", lambda refresh=False: probe)
        yield made
        made.scheduler.shutdown()


def fake_worker(python, spec, folder, context, *rest):
    """Stand in for ``owl_text.py``: one box of the first class per image, one under the least score."""
    out = Path(spec["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    first = spec["inputs"]["classes"][0]
    lines = [
        {
            "image_id": item["id"],
            "boxes": [
                {"bbox": [0.1, 0.1, 0.4, 0.4], "class": first, "score": 0.42},
                {"bbox": [0.6, 0.6, 0.3, 0.3], "class": first, "score": 0.05},
            ],
        }
        for item in spec["inputs"]["predict"]
    ]
    (out / "boxes.jsonl").write_text("\n".join(json.dumps(line) for line in lines), encoding="utf-8")
    return Outcome(result={}, cancelled=False)


def fake_worker_first_only(python, spec, folder, context, *rest):
    """Stand in for ``owl_text.py``: a box on the first image, none on the others."""
    out = Path(spec["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    first = spec["inputs"]["classes"][0]
    found = {"bbox": [0.1, 0.1, 0.4, 0.4], "class": first, "score": 0.42}
    lines = [
        {"image_id": item["id"], "boxes": [found] if index == 0 else []}
        for index, item in enumerate(spec["inputs"]["predict"])
    ]
    (out / "boxes.jsonl").write_text("\n".join(json.dumps(line) for line in lines), encoding="utf-8")
    return Outcome(result={}, cancelled=False)


@pytest.fixture
def no_downloads(monkeypatch, tmp_path):
    monkeypatch.setattr(
        text_prompt, "ensure_weights", lambda root, component, variant, *rest: tmp_path / variant.id
    )
    monkeypatch.setattr(text_prompt, "require_consent_all", lambda *args: None)
    monkeypatch.setattr(text_prompt, "run_worker", fake_worker)


def submit(kit, image_ids, texts, **options):
    return text_prompt.submit_text_prompt(
        kit.scheduler,
        kit.images,
        kit.labels,
        Components(),
        kit.devices,
        kit.pid,
        "detection",
        image_ids=image_ids,
        texts=texts,
        device="cpu",
        **options,
    )


def test_the_chosen_images_nobody_labelled_get_uncertain_suggestions_with_their_text(kit, no_downloads):
    found = kit.populate(teach=1, references=0, unlabelled=3)
    chosen = [*found["taught"], *found["unlabelled"][:2]]
    scratch, dent = kit.class_ids
    job = submit(kit, chosen, {scratch: "  a scratch ", dent: ""})
    done = kit.scheduler.wait(job.id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    assert done.result == {
        "status": "done",
        "chosen": 3,
        "predicted": 2,
        "suggested": 2,
        "empty": 0,
        "labeled": 1,
    }
    (stored,) = kit.labels.get(kit.pid, found["unlabelled"][0], annotation_type="detection").suggestions
    assert (stored["class"], stored["level"], stored["score"], stored["model"]) == (
        scratch,
        "uncertain",
        0.42,
        None,
    )
    assert stored["prompt"] == {"component": "owlv2", "variant": "base", "text": "a scratch"}
    assert kit.labels.get(kit.pid, found["unlabelled"][2], annotation_type="detection").suggestions == ()
    assert {key: job.params[key] for key in ("type", "variant", "device", "images")} == {
        "type": "detection",
        "variant": "base",
        "device": "cpu",
        "images": 3,
    }


def test_the_boxes_from_a_text_join_the_version_and_an_image_with_none_is_left_as_it_was(
    kit, no_downloads, monkeypatch
):
    monkeypatch.setattr(text_prompt, "run_worker", fake_worker_first_only)
    found = kit.populate(teach=0, references=0, unlabelled=2)
    scratch, dent = kit.class_ids
    version = {"class": dent, "bbox": [0.5, 0.5, 0.3, 0.3], "score": 0.9, "level": "likely"}
    answer = {"boxes": [version], "model": 2, "run": "j1"}
    kit.labels.suggest_boxes_many(kit.pid, [(image_id, answer) for image_id in found["unlabelled"]])
    before = [kit.labels.get(kit.pid, item, annotation_type="detection") for item in found["unlabelled"]]
    done = kit.scheduler.wait(submit(kit, found["unlabelled"], {scratch: "a scratch"}).id, WAIT)
    assert done.result == {
        "status": "done",
        "chosen": 2,
        "predicted": 2,
        "suggested": 1,
        "empty": 1,
        "labeled": 0,
    }
    hit, missed = (kit.labels.get(kit.pid, item, annotation_type="detection") for item in found["unlabelled"])
    assert [(item["id"], item["class"], item["model"]) for item in hit.suggestions] == [
        ("s2", scratch, None),
        ("s1", dent, 2),
    ]
    assert missed.suggestions == before[1].suggestions


def test_only_the_same_ask_follows_the_job_of_the_project(kit, no_downloads):
    found = kit.populate(teach=0, references=0, unlabelled=2)
    one, two = found["unlabelled"]
    scratch, dent = kit.class_ids
    with kit.scheduler.hold():
        first = submit(kit, [one], {scratch: "scratch"})
        again = submit(kit, [one], {scratch: " scratch", dent: ""})
        other_image = submit(kit, [two], {scratch: "scratch"})
        other_text = submit(kit, [one], {dent: "a dent"})
    assert first.id == again.id and first.kind == text_prompt.TEXT_PROMPT
    assert len({first.id, other_image.id, other_text.id}) == 3
    for job in (first, other_image, other_text):
        kit.scheduler.wait(job.id, WAIT)


def fake_worker_stopped(python, spec, folder, context, *rest):
    """Stand in for ``owl_text.py`` stopped by the app: the first image done, then the stop."""
    out = Path(spec["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    line = {"image_id": spec["inputs"]["predict"][0]["id"], "boxes": []}
    (out / "boxes.jsonl").write_text(json.dumps(line) + "\n", encoding="utf-8")
    return Outcome(result={}, cancelled=True)


@pytest.mark.parametrize("goes_on", [True, False])
def test_a_stopped_job_keeps_its_finished_images_only_when_it_goes_on(
    kit, no_downloads, monkeypatch, goes_on
):
    monkeypatch.setattr(text_prompt, "run_worker", fake_worker_stopped)
    found = kit.populate(teach=0, references=0, unlabelled=2)
    parts = text_parts(Components(), default_owl_text(), None, "cpu")
    request = {
        "image_ids": found["unlabelled"],
        "texts": {kit.class_ids[0]: "a"},
        "device": "cpu",
        "consent": True,
    }
    context = SimpleNamespace(
        job_id="j0042", keeps_files=lambda: goes_on, cancelled=lambda: False, progress=lambda *a, **k: None
    )
    done = text_prompt.run_text_prompt(
        kit.images, kit.labels, Path(sys.executable), kit.pid, "detection", parts, request, context
    )
    assert done["status"] == "cancelled"
    kept = run_dir(kit.images.projects.workspace.root, "j0042") / "out" / "boxes.jsonl"
    assert kept.is_file() is goes_on


def test_boxes_from_a_text_on_consecutive_frames_of_a_video_share_a_track(kit, no_downloads):
    frames = kit.populate(teach=0, references=0, unlabelled=2)["unlabelled"]
    path = kit.projects.path_of(kit.pid) / "images.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    for number, image_id in enumerate(frames, start=1):
        data["images"][image_id].update({"video": "v1", "frame": number, "time": number / 10})
    write_json(path, data)
    done = kit.scheduler.wait(submit(kit, frames, {kit.class_ids[0]: "a scratch"}).id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    labels = [kit.labels.get(kit.pid, image_id, annotation_type="detection") for image_id in frames]
    tracks = [[item.get("track") for item in label.suggestions] for label in labels]
    assert tracks[0] == tracks[1] and tracks[0][0] is not None


def test_a_job_whose_chosen_images_were_all_labelled_looks_at_nothing(kit, no_downloads):
    found = kit.populate(teach=1, references=0, unlabelled=0)
    done = kit.scheduler.wait(submit(kit, found["taught"], {kit.class_ids[0]: "scratch"}).id, WAIT)
    assert done.result == {
        "status": "done",
        "chosen": 1,
        "predicted": 0,
        "suggested": 0,
        "empty": 0,
        "labeled": 1,
    }


def test_files_to_download_need_consent(kit):
    found = kit.populate(teach=0, references=0, unlabelled=1)
    with pytest.raises(WeightsConsentRequired):
        submit(kit, found["unlabelled"], {kit.class_ids[0]: "scratch"})


@pytest.mark.parametrize(
    "texts",
    [{}, {"c999": "cat"}, {"c001": "   "}, {"c001": "x" * (text_prompt.TEXT_MAX + 1)}],
)
def test_chosen_texts_refuses_a_request_without_a_valid_text(texts):
    with pytest.raises(InvalidRequest):
        text_prompt.chosen_texts(["c001", "c002"], texts)


def test_chosen_texts_keeps_the_order_of_the_classes_and_trims():
    assert text_prompt.chosen_texts(["c001", "c002"], {"c002": " dent ", "c001": "scratch"}) == {
        "c001": "scratch",
        "c002": "dent",
    }


def test_no_chosen_image_is_refused(kit):
    with pytest.raises(InvalidRequest):
        submit(kit, [], {kit.class_ids[0]: "scratch"})


def test_the_answers_keep_the_boxes_from_the_least_score_as_uncertain_with_no_version():
    boxes = {
        "i1": [
            PredictedBox("c001", (0.1, 0.1, 0.2, 0.2), 0.3),
            PredictedBox("c001", (0.5, 0.5, 0.2, 0.2), 0.02),
        ]
    }
    answers = text_prompt.prompt_answers(boxes, {"c001": "cat"}, "large", "j3")
    assert answers == {
        "i1": {
            "boxes": [
                {
                    "class": "c001",
                    "bbox": [0.1, 0.1, 0.2, 0.2],
                    "score": 0.3,
                    "level": "uncertain",
                    "prompt": {"component": "owlv2", "variant": "large", "text": "cat"},
                }
            ],
            "model": None,
            "run": "j3",
        }
    }
