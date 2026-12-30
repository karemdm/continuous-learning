"""The export of the fine-tuned versions of separate objects: the choice from the card, the routing of the
export of polygons and masks, and what ``model.json`` says for RF-DETR and Mask R-CNN."""

from dataclasses import replace
from pathlib import Path

import pytest
from tests.continuous_learning.ml.versions.conftest import write_card_with_files

from continuous_learning.core.errors_ml import FamilyNotExportable, ModelNotExportable
from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.core.runner import Limits
from continuous_learning.ml.versions import instance_export as ie
from continuous_learning.ml.versions import model_export as me
from continuous_learning.ml.versions.models import version_dir

WAIT = 60
FAST = Limits(heartbeat=20.0, cancel_grace=5.0, exit_grace=5.0, poll=0.02)
DETECTOR = {"size": 312, "mean": [0.5] * 3, "std": [0.2] * 3, "interpolation": "bilinear"}


class Context:
    """The job context the export reads: its id."""

    job_id = "j1"


class ProbeWith:
    """A device probe whose answer lists the export modules."""

    def __init__(self, devices, modules):
        self.python = devices.python
        self.probe = replace(devices.get(), modules=modules, ok=True)

    def get(self, refresh=False):
        return self.probe


seen: list[dict] = []


def finish_spy(python, spec, root, context, limits, folder, typed, number, describe):
    """Stand in for ``finish_export``: keep the spec and describe what the worker answers."""
    seen.append({"spec": spec, "number": number})
    layout = "queries" if spec["family"] == "ins-finetune-rfdetr" else "objects"
    answer = {
        "layout": layout,
        "size": 312,
        "grid": 78,
        "opset": 17,
        "check": "passed",
        "max_difference": 1e-5,
    }
    return describe(answer)


def instance_card(family="ins-finetune-rfdetr", variant="seg_nano", number=1, **changes):
    """The card of a fine-tuned version of separate objects."""
    card = {
        "number": number,
        "type": "segmentation",
        "family": family,
        "approach": "finetune",
        "output": "instance_masks",
        "variant": variant,
        "classes": ["c1", "c2"],
        "params": {"score_threshold": 0.5, "nms_iou": 0.5},
        "levels": {"likely_from": 0.7},
        "artefact": {"kind": "weights", "files": ["weights/model.json", "weights/model.safetensors"]},
    }
    return {**card, **changes}


def test_both_instance_fine_tunes_export_and_the_others_do_not():
    families = Families()
    assert ie.exports_instances(families.get("ins-finetune-rfdetr"))
    assert ie.exports_instances(families.get("ins-finetune-maskrcnn"))
    for other in ("fake-instance", "ins-matching-ntt", "ins-derived-boxsam", "sem-finetune-unet"):
        assert not ie.exports_instances(families.get(other)), other


@pytest.mark.parametrize(
    ("family", "variant", "component"),
    [
        ("ins-finetune-rfdetr", "seg_nano", ("rfdetr-seg", "seg_nano")),
        ("ins-finetune-maskrcnn", "r50fpn", None),
    ],
)
def test_the_choice_of_an_instance_version_comes_back_from_its_card(family, variant, component):
    card = instance_card(family, variant)
    choice = me.region_choice(Families(), Components(), card)
    assert (choice.family.id, choice.variant["id"], choice.device) == (family, variant, "cpu")
    assert choice.params == card["params"] and choice.params is not card["params"]
    if component is not None:
        assert [(part.id, chosen.id) for part, chosen in choice.parts] == [component]


@pytest.mark.parametrize(
    ("changes", "refused"),
    [
        ({"artefact": {"kind": "weights", "files": []}}, ModelNotExportable),
        ({"artefact": {"files": ["weights/model.json"]}}, ModelNotExportable),
        ({"family": "fake-instance", "variant": "mean"}, FamilyNotExportable),
    ],
    ids=["without-weights", "without-kind", "family-without-export"],
)
def test_an_instance_version_that_keeps_nothing_or_whose_family_does_not_export_is_refused(changes, refused):
    with pytest.raises(refused):
        me.region_choice(Families(), Components(), instance_card(**changes))


def run(train_kit, tmp_path, card):
    choice = me.region_choice(Families(), Components(), card)
    return me.run_region_export(
        train_kit.images,
        Path("py"),
        train_kit.pid,
        choice,
        card,
        {"c1": "Bolt"},
        tmp_path,
        "x",
        None,
        Context(),
    )


def test_the_rfdetr_file_is_described_with_scores_boxes_and_mask_logits(train_kit, tmp_path, monkeypatch):
    monkeypatch.setattr(me, "component_specs", lambda *_: {"detector": DETECTOR})
    monkeypatch.setattr(me, "finish_export", finish_spy)
    seen.clear()
    described = run(train_kit, tmp_path, instance_card())
    assert (
        seen[0]["spec"]["op"] == "export" and Path(seen[0]["spec"]["worker"]).name == "ins_finetune_rfdetr.py"
    )
    assert seen[0]["spec"]["inputs"]["weights"].endswith("model.json")
    assert described["input"]["shape"] == ["batch", 3, 312, 312]
    assert [item["name"] for item in described["outputs"]] == ["scores", "boxes", "masks"]
    assert described["outputs"][2]["shape"] == ["batch", "queries", 78, 78]
    assert described["outputs"][0]["shape"] == ["batch", "queries", 2]
    assert [item["name"] for item in described["classes"]] == ["Bolt", "c2"]
    assert (
        "above 0" in described["postprocessing"]["masks"]
        and "bilinear" in described["preprocessing"]["resize"]
    )
    assert (
        described["postprocessing"]["likely_from"] == 0.7
        and described["postprocessing"]["mask_threshold"] is None
    )
    assert described["check"] == {
        "status": "passed",
        "reason": "",
        "max_difference": 1e-5,
        "mask_difference": None,
    }


def test_the_maskrcnn_file_is_described_with_objects_and_pasted_masks(train_kit, tmp_path, monkeypatch):
    monkeypatch.setattr(me, "component_specs", lambda *_: {"detector": DETECTOR})
    monkeypatch.setattr(me, "finish_export", finish_spy)
    seen.clear()
    described = run(train_kit, tmp_path, instance_card("ins-finetune-maskrcnn", "r50fpn"))
    assert Path(seen[0]["spec"]["worker"]).name == "ins_finetune.py"
    assert described["input"]["shape"] == [3, "height", "width"]
    assert [item["name"] for item in described["outputs"]] == ["scores", "labels", "boxes", "masks"]
    assert described["preprocessing"]["mean"] is None and described["preprocessing"]["size"] == 312
    assert (
        described["postprocessing"]["mask_threshold"] == 0.5
        and "pasted" in described["postprocessing"]["masks"]
    )
    assert described["postprocessing"]["score_threshold"] == 0.5


def test_an_instance_version_is_queued_as_an_export_of_its_worker(train_kit, tmp_path, monkeypatch):
    train_kit.images.projects.add_type(train_kit.pid, "segmentation")
    project_dir = train_kit.images.projects.path_of(train_kit.pid)
    write_card_with_files(project_dir, 1, instance_card("ins-finetune-maskrcnn", "r50fpn"))
    monkeypatch.setattr(me, "component_specs", lambda *_: {"detector": DETECTOR})
    monkeypatch.setattr(me, "finish_export", finish_spy)
    monkeypatch.setattr(me, "require_consent_to_run", lambda *_: None)
    seen.clear()
    devices = ProbeWith(train_kit.devices, {"onnx": "1.17"})
    job = me.submit_model_export(
        train_kit.scheduler,
        train_kit.images,
        train_kit.families,
        Components(),
        devices,
        train_kit.pid,
        "segmentation",
        1,
        str(tmp_path / "out"),
        limits=FAST,
    )
    assert (job.kind, job.lane) == (me.EXPORT, "cpu")
    done = train_kit.scheduler.wait(job.id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    spec = seen[0]["spec"]
    assert (spec["op"], spec["family"], spec["variant"], spec["device"]) == (
        "export",
        "ins-finetune-maskrcnn",
        "r50fpn",
        "cpu",
    )
    weights = version_dir(project_dir, 1) / "weights" / "model.json"
    assert spec["inputs"] == {"classes": ["c1", "c2"], "weights": str(weights)}
    assert done.result["outputs"][3]["name"] == "masks" and done.result["card"]["number"] == 1
