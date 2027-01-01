import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from tests.continuous_learning.ml.versions.conftest import write_card_with_files

from continuous_learning import __version__
from continuous_learning.core.errors_data import ExportFolderNotEmpty, PathInsideWorkspace
from continuous_learning.core.errors_install import ExportNotInstalled
from continuous_learning.core.errors_ml import (
    AnomalyNotExportable,
    FamilyNotExportable,
    MlPythonUnavailable,
    ModelFilesMissing,
    ModelNotExportable,
    MultiLabelNotExportable,
    WeightsConsentRequired,
)
from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.core.runner import Limits
from continuous_learning.ml.embeddings.head_fit import fit
from continuous_learning.ml.embeddings.heads import head_arrays
from continuous_learning.ml.learning import finetune as ft
from continuous_learning.ml.versions import model_export as me
from continuous_learning.ml.versions.models import HEAD_FILE, version_dir, write_card, write_head

WAIT = 60
FAST = Limits(heartbeat=20.0, cancel_grace=5.0, exit_grace=5.0, poll=0.02)


class ProbeWith:
    """A device probe whose answer lists the export modules (or failed)."""

    def __init__(self, devices, modules, ok=True):
        self.python = devices.python
        self.probe = replace(devices.get(), modules=modules, ok=ok)

    def get(self, refresh=False):
        return self.probe


def trained(kit):
    kit.populate(per_class=8, teach=6, references=0)
    job = ft.submit_train(
        kit.scheduler,
        kit.images,
        kit.labels,
        kit.families,
        kit.components,
        kit.devices,
        kit.pid,
        device="cpu",
        params={"epochs": 1},
        limits=FAST,
    )
    assert kit.scheduler.wait(job.id, WAIT).state == "done"


def export(kit, folder, devices, number=1):
    return me.submit_model_export(
        kit.scheduler,
        kit.images,
        kit.families,
        kit.components,
        devices,
        kit.pid,
        "classification",
        number,
        str(folder),
        limits=FAST,
    )


def test_a_fine_tuned_version_is_exported_with_its_description(train_kit, tmp_path):
    trained(train_kit)
    devices = ProbeWith(train_kit.devices, {"onnx": "1.17"})
    job = export(train_kit, tmp_path / "model", devices)
    assert (job.kind, job.lane) == (me.EXPORT, "cpu")
    done = train_kit.scheduler.wait(job.id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    assert done.result["files"] == ["model.onnx", "model.json"] and done.result["check"] == "skipped"
    described = json.loads((tmp_path / "model" / "model.json").read_text(encoding="utf-8"))
    assert [item["name"] for item in described["classes"]] == ["Red", "Green", "Blue"]
    assert described["input"]["shape"] == ["batch", 3, 56, 56] and described["card"]["number"] == 1
    assert described["check"]["status"] == "skipped"
    model_file = tmp_path / "model" / "model.onnx"
    assert described["sha256"] == hashlib.sha256(model_file.read_bytes()).hexdigest() == done.result["sha256"]
    assert described["bytes"] == model_file.stat().st_size and described["app_version"] == __version__
    with pytest.raises(ExportFolderNotEmpty):
        export(train_kit, tmp_path / "model", devices)


def test_refusals_before_queueing(train_kit, tmp_path):
    trained(train_kit)
    with pytest.raises(ExportNotInstalled):
        export(train_kit, tmp_path / "new", ProbeWith(train_kit.devices, {}))
    with pytest.raises(MlPythonUnavailable):
        export(train_kit, tmp_path / "new", ProbeWith(train_kit.devices, {}, ok=False))
    with pytest.raises(PathInsideWorkspace):
        export(
            train_kit, train_kit.scheduler.workspace.root / "x", ProbeWith(train_kit.devices, {"onnx": "1"})
        )
    write_card(train_kit.images.projects.path_of(train_kit.pid), 2, {"type": "classification", "family": "x"})
    with pytest.raises(ModelNotExportable):  # a memory version learned before the head was kept
        export(train_kit, tmp_path / "m", train_kit.devices, number=2)
    project_dir = train_kit.images.projects.path_of(train_kit.pid)
    detector = {"type": "classification", "approach": "finetune", "variant": "mean"}
    write_card(project_dir, 3, {**detector, "family": "fake-detect", "artefact": {"files": ["w/a.npz"]}})
    with pytest.raises(FamilyNotExportable):  # a detector whose family does not export
        export(train_kit, tmp_path / "m", train_kit.devices, number=3)
    write_card(project_dir, 4, {**detector, "family": "det-finetune-rfdetr", "variant": "nano"})
    with pytest.raises(ModelNotExportable):  # a detector without weights
        export(train_kit, tmp_path / "m", train_kit.devices, number=4)
    files = {"files": ["weights/m.json"]}
    imported = {**detector, "family": "det-finetune-rfdetr", "params": {}, "artefact": files}
    write_card(project_dir, 6, imported)  # an archive imported without the files of its model
    with pytest.raises(ModelFilesMissing):
        export(train_kit, tmp_path / "m", train_kit.devices, number=6)
    card = {"type": "classification", "approach": "matching", "family": "det-matching-ntt"}
    write_card(project_dir, 5, card)
    with pytest.raises(FamilyNotExportable) as raised:  # by example: learning again would not help
        export(train_kit, tmp_path / "m", train_kit.devices, number=5)
    assert raised.value.params == {"model": 5, "family": "det-matching-ntt"}
    for lang in ("en", "pt"):
        text = raised.value.translate(lang)
        assert "det-matching-ntt" in text and "D-FINE" in text and "head" not in text


def test_an_anomaly_version_says_the_type_has_no_export_instead_of_asking_to_learn_again(train_kit, tmp_path):
    """A bank has no head, so learning again never made it exportable."""
    train_kit.images.projects.add_type(train_kit.pid, "anomaly")
    project_dir = train_kit.images.projects.path_of(train_kit.pid)
    artefact = {"kind": "bank", "files": ["bank.npz"]}
    write_card(project_dir, 1, {"type": "anomaly", "family": "ano-anomalydino", "artefact": artefact})
    with pytest.raises(AnomalyNotExportable) as raised:
        me.submit_model_export(
            train_kit.scheduler,
            train_kit.images,
            train_kit.families,
            train_kit.components,
            train_kit.devices,
            train_kit.pid,
            "anomaly",
            1,
            str(tmp_path / "out"),
            limits=FAST,
        )
    assert raised.value.code == "anomaly_not_exportable"
    assert "ONNX" in raised.value.translate("en") and "learn again" not in raised.value.translate("en")


def test_a_detector_that_exports_is_queued_without_its_pretrained_weights(train_kit, tmp_path, monkeypatch):
    project_dir = train_kit.images.projects.path_of(train_kit.pid)
    card = {"type": "classification", "approach": "finetune", "family": "det-finetune-rfdetr", "params": {}}
    write_card_with_files(
        project_dir, 1, {**card, "variant": "nano", "artefact": {"files": ["weights/model.json"]}}
    )
    monkeypatch.setattr(me, "run_detector_export", lambda *_: {"cancelled": True})
    with train_kit.scheduler.hold():
        job = me.submit_model_export(  # the weights cache is empty: a fine-tuned version has its own
            train_kit.scheduler,
            train_kit.images,
            train_kit.families,
            Components(),
            ProbeWith(train_kit.devices, {"onnx": "1.17"}),
            train_kit.pid,
            "classification",
            1,
            str(tmp_path / "d"),
        )
        queued = json.loads((train_kit.scheduler.workspace.root / "queue.json").read_text(encoding="utf-8"))
    assert job.kind == me.EXPORT
    resume = next(item["resume"] for item in queued["jobs"] if item["id"] == job.id)
    args = {"project_id": train_kit.pid, "annotation_type": "classification", "number": 1}
    assert resume == {  # still waiting at a restart, it is queued again by the same call
        "name": me.RESUME_EXPORT,
        "args": {**args, "folder": str(tmp_path / "d")},
    }


def detector_card():
    return {
        "number": 2,
        "classes": ["c1", "c2"],
        "family": "det-finetune-rfdetr",
        "variant": "nano",
        "params": {"score_threshold": 0.4, "nms_iou": 0.6},
        "levels": {"likely_from": 0.8},
        "artefact": {"files": ["weights/model.safetensors", "weights/model.json"]},
    }


def test_the_choice_of_a_detector_comes_back_from_its_card():
    choice = me.detector_choice(Families(), Components(), detector_card())
    assert (choice.family.id, choice.variant["id"], choice.device) == ("det-finetune-rfdetr", "nano", "cpu")
    assert [(component.id, variant.id) for component, variant in choice.parts] == [("rfdetr", "nano")]
    with pytest.raises(FamilyNotExportable):  # a family that finds by example
        me.detector_choice(Families(), Components(), {**detector_card(), "family": "det-matching-ntt"})


class Context:
    """The job context the export reads: its id."""

    job_id = "j1"


seen_exports: list[dict] = []


def finish_spy(python, spec, root, context, limits, folder, typed, number, describe):
    """Stand in for ``finish_export``: keep the spec and describe what a worker would answer."""
    seen_exports.append({"spec": spec, "number": number})
    return describe({"size": 320, "opset": 17, "check": "skipped", "check_reason": "why"})


def test_the_detector_export_runs_the_worker_and_describes_scores_and_boxes(train_kit, tmp_path, monkeypatch):
    component = {"detector": {"size": 384, "mean": [0.5] * 3, "std": [0.2] * 3, "interpolation": "bilinear"}}
    monkeypatch.setattr(me, "component_specs", lambda *_: component)
    monkeypatch.setattr(me, "finish_export", finish_spy)
    seen_exports.clear()
    card = detector_card()
    choice = me.detector_choice(Families(), Components(), card)
    described = me.run_detector_export(
        train_kit.images,
        Path("py"),
        train_kit.pid,
        choice,
        card,
        {"c1": "Cat"},
        tmp_path,
        "x",
        None,
        Context(),
    )
    seen = seen_exports[0]
    assert seen["spec"]["op"] == "export" and seen["number"] == 2
    assert seen["spec"]["inputs"]["weights"].endswith("model.safetensors")
    assert described["input"]["shape"] == ["batch", 3, 320, 320]
    assert [item["name"] for item in described["outputs"]] == ["scores", "boxes"]
    assert described["outputs"][0]["shape"] == ["batch", "queries", 2]
    assert [item["name"] for item in described["classes"]] == ["Cat", "c2"]
    assert described["postprocessing"]["score_threshold"] == 0.4
    assert described["postprocessing"]["likely_from"] == 0.8


def test_a_folder_filled_while_the_job_ran_is_never_overwritten(train_kit, tmp_path):
    trained(train_kit)
    target = tmp_path / "late"
    target.mkdir()
    job = export(train_kit, target, ProbeWith(train_kit.devices, {"onnx": "1"}))
    (target / "someone.txt").write_text("mine")
    done = train_kit.scheduler.wait(job.id, WAIT)
    assert done.state == "failed" and done.error_code == "export_folder_not_empty"
    assert sorted(item.name for item in target.iterdir()) == ["someone.txt"]


def memory_version(kit, number=1):
    """Write a memory version of the fake backbone: its card and the head the learning keeps."""
    project_dir = kit.images.projects.path_of(kit.pid)
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(12, 48)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    model = fit(vectors, [kit.class_ids[index % 3] for index in range(12)], "knn")
    write_head(project_dir, number, head_arrays(model))
    size = kit.components.get("fakenet").size_of(None)
    extractor = {"component": "fakenet", "variant": "tiny", "size": size, "views": 1}
    card = {"type": "classification", "family": "fake-memory", "approach": "memory", "extractor": extractor}
    write_card(project_dir, number, {**card, "head": model.describe()})
    return model


def test_a_memory_version_is_exported_with_its_head_and_levels(train_kit, tmp_path):
    model = memory_version(train_kit)
    assert (version_dir(train_kit.images.projects.path_of(train_kit.pid), 1) / HEAD_FILE).is_file()
    job = export(train_kit, tmp_path / "memory", ProbeWith(train_kit.devices, {"onnx": "1.17"}))
    done = train_kit.scheduler.wait(job.id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    assert done.result["files"] == ["model.onnx", "model.json"]
    described = json.loads((tmp_path / "memory" / "model.json").read_text(encoding="utf-8"))
    assert [item["name"] for item in described["classes"]] == ["Red", "Green", "Blue"]
    assert [item["name"] for item in described["outputs"]] == ["scores", "distance"]
    assert described["head"] == "knn" and described["preprocessing"]["views"] == 1
    assert described["levels"]["margin_threshold"] == model.describe()["margin_threshold"]
    assert described["card"]["approach"] == "memory" and described["check"]["status"] == "skipped"


def region_card(number=1, **changes):
    """The card of a version of ``sem-memory-dense``: its dense head is the artefact."""
    card = {
        "number": number,
        "type": "segmentation",
        "family": "sem-memory-dense",
        "approach": "memory",
        "variant": "vitb14",
        "classes": ["c1", "c2"],
        "params": {"resolution": 448, "head": "logistic"},
        "artefact": {"kind": "head", "files": ["weights/head.npz"]},
    }
    return {**card, **changes}


def export_regions(kit, folder, devices, number=1):
    return me.submit_model_export(
        kit.scheduler,
        kit.images,
        kit.families,
        Components(),
        devices,
        kit.pid,
        "segmentation",
        number,
        str(folder),
        limits=FAST,
    )


queued_regions: list[dict] = []


def region_spy(
    scheduler, images, devices, project_id, choice, card, names, target, typed, limits, params, resume
):
    """Stand in for ``submit_region_export``: keep what the export of regions was given."""
    queued_regions.append({"choice": choice, "card": card, "params": params})
    return "queued"


def test_the_choice_of_a_version_of_regions_comes_back_from_its_card():
    card = region_card()
    choice = me.region_choice(Families(), Components(), card)
    assert (choice.family.id, choice.variant["id"], choice.device) == ("sem-memory-dense", "vitb14", "cpu")
    assert [(component.id, variant.id) for component, variant in choice.parts] == [("dinov2", "vitb14")]
    assert choice.params == card["params"] and choice.params is not card["params"]


FAMILY_REFUSED = {  # the family keeps or exports no network; the others were learned before it was kept
    "matching-with-a-head",
    "objects-by-example",
    "fine-tuned-objects",
    "fine-tuned-without-export",
    "approach-not-the-family",
    "family-gone",
}
FINETUNED = {"approach": "finetune", "artefact": {"kind": "weights", "files": ["weights/model.json"]}}


@pytest.mark.parametrize(
    "changes",
    [
        {"family": "sem-matching-patchknn", "variant": "vits14", "artefact": {}},
        {
            "family": "sem-matching-insid3",
            "approach": "matching",
            "artefact": {"kind": "head", "files": ["h"]},
        },
        {
            "family": "ins-matching-ntt",
            "approach": "matching",
            "artefact": {"kind": "references", "files": []},
        },
        {**FINETUNED, "family": "ins-finetune-maskrcnn"},
        {**FINETUNED, "family": "fake-semantic"},
        {**FINETUNED, "family": "sem-finetune-unet", "artefact": {"kind": "weights", "files": []}},
        {**FINETUNED, "family": "sem-finetune-unet", "artefact": {"files": ["weights/model.json"]}},
        {"family": "sem-finetune-unet", "approach": "memory"},
        {"artefact": {"kind": "head", "files": []}},
        {"family": "sem-matching-retired", "approach": "matching", "artefact": {}},
    ],
    ids=[
        "matching",
        "matching-with-a-head",
        "objects-by-example",
        "fine-tuned-objects",
        "fine-tuned-without-export",
        "fine-tuned-without-weights",
        "fine-tuned-without-kind",
        "approach-not-the-family",
        "without-head",
        "family-gone",
    ],
)
def test_a_version_of_regions_without_a_dense_head_or_an_exported_network_is_not_exportable(changes, request):
    refused = FamilyNotExportable if request.node.callspec.id in FAMILY_REFUSED else ModelNotExportable
    with pytest.raises(refused):
        me.region_choice(Families(), Components(), region_card(**changes))


def unet_card(number=1, **params):
    """The card of a version of ``sem-finetune-unet``: the weights of its network are the artefact."""
    card = {
        "number": number,
        "type": "segmentation",
        "family": "sem-finetune-unet",
        "approach": "finetune",
        "output": "region_probs",
        "variant": "resnet34",
        "classes": ["c1", "c2"],
        "params": {"resolution": 320, "tile_size": 0, "region_threshold": 0.5, **params},
        "artefact": {"kind": "weights", "files": ["weights/model.json", "weights/model.safetensors"]},
    }
    return card


def test_the_choice_of_a_fine_tuned_version_of_regions_comes_back_from_its_card():
    """The manifest of the U-Net declares an export in its worker, so its versions export."""
    card = unet_card()
    assert me.exports_regions(Families().get("sem-finetune-unet"))
    choice = me.region_choice(Families(), Components(), card)
    assert (choice.family.id, choice.variant["id"], choice.device) == ("sem-finetune-unet", "resnet34", "cpu")
    assert [(component.id, variant.id) for component, variant in choice.parts] == [("resnet", "r34")]
    assert choice.params == card["params"] and choice.params is not card["params"]


RESNET = {
    "size": 448,
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
    "interpolation": "bicubic",
}


def test_a_fine_tuned_version_of_regions_is_queued_with_the_spec_of_its_worker(
    train_kit, tmp_path, monkeypatch
):
    """The export of a U-Net version runs the ``export`` of ``sem_finetune.py`` on it."""
    train_kit.images.projects.add_type(train_kit.pid, "segmentation")
    project_dir = train_kit.images.projects.path_of(train_kit.pid)
    write_card_with_files(project_dir, 1, unet_card())
    devices = ProbeWith(train_kit.devices, {"onnx": "1.17"})
    monkeypatch.setattr(me, "component_specs", lambda *_: {"dino": RESNET})
    monkeypatch.setattr(me, "finish_export", finish_spy)
    seen_exports.clear()
    job = export_regions(train_kit, tmp_path / "unet", devices)
    assert (job.kind, job.lane, job.params) == (
        me.EXPORT,
        "cpu",
        {"type": "segmentation", "model": 1, "folder": str(tmp_path / "unet")},
    )
    done = train_kit.scheduler.wait(job.id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    spec = seen_exports[0]["spec"]
    assert (spec["op"], spec["family"], spec["variant"], spec["device"]) == (
        "export",
        "sem-finetune-unet",
        "resnet34",
        "cpu",
    )
    assert Path(spec["worker"]).name == "sem_finetune.py" and spec["component"] == {"dino": RESNET}
    weights = version_dir(project_dir, 1) / "weights" / "model.json"
    assert spec["inputs"] == {"classes": ["c1", "c2"], "weights": str(weights)}
    assert spec["params"]["resolution"] == 320 and spec["params"]["tile_size"] == 0
    assert done.result["outputs"][0]["shape"] == ["batch", 3, 320, 320] and done.result["card"]["number"] == 1


def test_a_matching_version_of_regions_or_of_objects_is_still_refused(train_kit, tmp_path):
    train_kit.images.projects.add_type(train_kit.pid, "segmentation")
    project_dir = train_kit.images.projects.path_of(train_kit.pid)
    devices = ProbeWith(train_kit.devices, {"onnx": "1.17"})
    write_card(
        project_dir, 1, region_card(1, family="sem-matching-patchknn", approach="matching", artefact={})
    )
    artefact = {"kind": "references", "files": ["weights/references.json"]}
    write_card(
        project_dir, 2, region_card(2, family="ins-matching-ntt", approach="matching", artefact=artefact)
    )
    for number in (1, 2):
        with pytest.raises(FamilyNotExportable):
            export_regions(train_kit, tmp_path / "m", devices, number=number)
    assert not (tmp_path / "m").exists()


def test_a_version_of_regions_is_never_read_as_a_memory_version(train_kit, tmp_path, monkeypatch):
    train_kit.images.projects.add_type(train_kit.pid, "segmentation")
    project_dir = train_kit.images.projects.path_of(train_kit.pid)
    write_card_with_files(project_dir, 1, region_card())
    (version_dir(project_dir, 1) / HEAD_FILE).write_bytes(b"not the head of a memory version")
    devices = ProbeWith(train_kit.devices, {"onnx": "1.17"})
    with pytest.raises(WeightsConsentRequired):  # the backbone of the regions, not the memory head
        export_regions(train_kit, tmp_path / "r", devices)
    monkeypatch.setattr(me, "submit_region_export", region_spy)
    queued_regions.clear()
    assert export_regions(train_kit, tmp_path / "r", devices) == "queued"
    queued = queued_regions[0]
    assert queued["choice"].family.id == "sem-memory-dense" and queued["card"]["number"] == 1
    assert queued["params"] == {"type": "segmentation", "model": 1, "folder": str(tmp_path / "r")}
    write_card(project_dir, 2, region_card(2, family="sem-matching-patchknn", variant="vits14", artefact={}))
    with pytest.raises(ModelNotExportable):
        export_regions(train_kit, tmp_path / "r", devices, number=2)


def test_the_region_export_runs_the_worker_and_describes_the_planes(train_kit, tmp_path, monkeypatch):
    dino = {
        "size": 448,
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "interpolation": "bicubic",
    }
    monkeypatch.setattr(me, "component_specs", lambda *_: {"dino": dino})
    monkeypatch.setattr(me, "finish_export", finish_spy)
    seen_exports.clear()
    card = region_card(3)
    choice = me.region_choice(Families(), Components(), card)
    described = me.run_region_export(
        train_kit.images,
        Path("py"),
        train_kit.pid,
        choice,
        card,
        {"c1": "Rust"},
        tmp_path,
        "x",
        None,
        Context(),
    )
    seen = seen_exports[0]
    assert seen["spec"]["op"] == "export" and seen["number"] == 3
    assert seen["spec"]["inputs"]["weights"].endswith("head.npz")
    assert seen["spec"]["inputs"]["classes"] == ["c1", "c2"]
    assert described["input"]["shape"] == ["batch", 3, 320, 320]
    assert described["outputs"][0]["name"] == "probs" and described["outputs"][0]["shape"][:2] == ["batch", 2]
    assert [item["name"] for item in described["classes"]] == ["Rust", "c2"]
    assert "bicubic" in described["preprocessing"]["resize"]
    assert described["check"] == {"status": "skipped", "reason": "why", "max_difference": None}


def test_the_export_of_a_fine_tuned_version_of_regions_describes_the_planes_with_the_background(
    train_kit, tmp_path, monkeypatch
):
    monkeypatch.setattr(me, "component_specs", lambda *_: {"dino": RESNET})
    monkeypatch.setattr(me, "finish_export", finish_spy)
    seen_exports.clear()
    card = unet_card(4)
    choice = me.region_choice(Families(), Components(), card)
    described = me.run_region_export(
        train_kit.images,
        Path("py"),
        train_kit.pid,
        choice,
        card,
        {"c1": "Rust"},
        tmp_path,
        "x",
        None,
        Context(),
    )
    assert seen_exports[0]["spec"]["inputs"]["weights"].endswith("model.json")
    assert described["input"]["shape"] == ["batch", 3, 320, 320]
    assert described["outputs"][0]["name"] == "probs" and described["outputs"][0]["shape"] == [
        "batch",
        3,
        320,
        320,
    ]
    assert "plane 0 is the background" in described["outputs"][0]["meaning"]
    assert [item["name"] for item in described["classes"]] == ["Rust", "c2"]
    assert described["preprocessing"]["resize"] == "the whole image to size x size (squash), bilinear"
    assert described["preprocessing"]["mean"] == RESNET["mean"] and described["tiles"] is None
    assert "background, is left out" in described["postprocessing"]["planes"]
    assert "head" not in described and "refine_edges" not in described["postprocessing"]


def test_a_file_that_does_not_give_the_answers_of_the_model_is_never_delivered(
    train_kit, tmp_path, monkeypatch
):
    trained(train_kit)
    passed = me.run_worker

    def mismatch(python, spec, work, context, limits):
        outcome = passed(python, spec, work, context, limits)
        return replace(outcome, result={**outcome.result, "check": "failed", "max_difference": 0.5})

    monkeypatch.setattr(me, "run_worker", mismatch)
    job = export(train_kit, tmp_path / "model", ProbeWith(train_kit.devices, {"onnx": "1"}))
    done = train_kit.scheduler.wait(job.id, WAIT)
    assert done.state == "failed" and done.error_code == "export_check_failed"
    assert done.error_params == {"model": 1, "difference": 0.5}
    assert not (tmp_path / "model").exists()
    assert not me.run_dir(train_kit.projects.workspace.root, job.id).exists()


def test_a_cancelled_export_leaves_nothing_behind(train_kit, tmp_path, monkeypatch):
    trained(train_kit)
    passed = me.run_worker

    def cancelled(python, spec, work, context, limits):
        outcome = passed(python, spec, work, context, limits)
        return replace(outcome, cancelled=True)

    monkeypatch.setattr(me, "run_worker", cancelled)
    job = export(train_kit, tmp_path / "model", ProbeWith(train_kit.devices, {"onnx": "1"}))
    done = train_kit.scheduler.wait(job.id, WAIT)
    assert done.result == {"cancelled": True, "model": 1}
    assert not (tmp_path / "model").exists()
    assert not me.run_dir(train_kit.projects.workspace.root, job.id).exists()


@pytest.mark.parametrize(
    ("annotation_type", "card", "offered"),
    [
        ("segmentation", unet_card(), True),
        ("segmentation", region_card(), True),
        ("segmentation", region_card(family="sem-matching-patchknn", approach="matching"), False),
        ("segmentation", region_card(artefact={"kind": "head", "files": []}), False),
        ("detection", {"number": 1, "approach": "matching", "family": "det-matching-ntt"}, False),
        ("detection", {"number": 1, "approach": "finetune", "family": "fake-detect", "variant": "x"}, False),
        ("classification", {"number": 1, "approach": "finetune", "component": {"id": "c"}}, True),
        (
            "classification",
            {
                "number": 1,
                "approach": "finetune",
                "component": {"id": "c"},
                "artefact": {"file": "weights/m.pt"},
            },
            False,
        ),
        ("classification", {"number": 1, "approach": "memory"}, False),
        ("classification", {"number": 1, "approach": "memory", "head": True}, True),
        ("classification", {"number": 1, "approach": "memory", "head": True, "multi_label": True}, False),
        ("anomaly", {"number": 1, "approach": "bank", "artefact": {"kind": "bank", "files": ["b"]}}, False),
    ],
    ids=[
        "fine-tuned-regions",
        "dense-head",
        "regions-by-example",
        "head-not-kept",
        "detector-by-example",
        "detector-family-gone",
        "fine-tuned-classes",
        "model-files-missing",
        "memory-without-head",
        "memory-with-head",
        "several-classes-per-image",
        "anomaly",
    ],
)
def test_the_card_says_whether_a_version_exports(tmp_path, annotation_type, card, offered):
    if offered:  # a version that exports has the files of its model
        write_card_with_files(tmp_path, 1, card)
    if card.pop("head", False):
        (version_dir(tmp_path, 1) / HEAD_FILE).parent.mkdir(parents=True, exist_ok=True)
        (version_dir(tmp_path, 1) / HEAD_FILE).write_bytes(b"")
    assert me.is_exportable(Families(), Components(), tmp_path, annotation_type, card) is offered


def test_a_version_of_several_classes_per_image_says_it_has_no_export(tmp_path):
    card = {"number": 2, "approach": "memory", "multi_label": True}
    with pytest.raises(MultiLabelNotExportable) as raised:
        me.export_choices(Families(), Components(), tmp_path, "classification", card)
    assert raised.value.params == {"model": 2} and "ONNX" in raised.value.translate("pt")
