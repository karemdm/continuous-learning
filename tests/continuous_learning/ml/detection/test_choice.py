"""Tests of detection.choice."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from continuous_learning.core.errors_ml import WeightsConsentRequired
from continuous_learning.ml.catalog.components import Components, variant_parts
from continuous_learning.ml.catalog.families import Families, resolve_params
from continuous_learning.ml.detection import choice as detect_choice
from continuous_learning.ml.detection import detect, inputs
from continuous_learning.ml.detection.box_predictions import (
    PredictedBox,
)


def test_only_detectors_that_train_in_a_worker_are_detectors():
    families = Families()
    assert detect_choice.is_detector(families.get("fake-detect"))
    assert not detect_choice.is_detector(families.get("fake-memory"))
    assert not detect_choice.is_detector(families.get("cls-finetune-timm"))
    assert json.dumps(detect.to_suggest({"a": None})) == '["a"]'


def matching_choice(params=None):
    """The choice of a det-matching-ntt training on the CPU, without probing the ML Python."""
    family = Families().get("det-matching-ntt")
    variant = family.variants[0]
    values = resolve_params(family, params or {}, "cpu")
    return detect.DetectChoice(family, variant, "cpu", values, variant_parts(Components(), variant))


def test_a_matching_worker_gets_both_networks_and_its_cache_folders(tmp_path, monkeypatch):
    choice = matching_choice()
    monkeypatch.setattr(
        detect_choice, "ensure_weights", lambda root, component, variant, *rest: root / variant.id
    )
    context = type("Context", (), {"progress": None, "cancelled": None})()
    specs = detect.component_specs(tmp_path, choice, False, context)
    assert specs["sam"]["model"].endswith("sam2.1_hiera_t.yaml") and specs["sam"]["size"] == 1024
    assert (
        specs["dino"]["model"].startswith("vit_small") and specs["dino"]["size"] == detect_choice.DENSE_SIZE
    )
    assert specs["dino"]["weights"] == str(tmp_path / "vits14")
    folders = detect.cache_inputs(tmp_path, choice)
    assert Path(folders["cache"]).name == "sam21-tiny_p16_dinov2-vits14-448"
    assert Path(folders["sam_cache"]) == tmp_path / "cache" / "sam" / "sam21" / "tiny"
    detect.keep_sam_cache(tmp_path, choice, [])
    plain = replace(choice, parts=())
    assert (
        detect.cache_inputs(tmp_path, plain) == {}
        and detect.component_specs(tmp_path, plain, False, context) == {}
    )


def test_the_weights_of_every_component_download_in_bytes_in_the_download_phase(tmp_path, monkeypatch):
    calls = []

    def ensure(root, component, variant, consent, progress, cancelled):
        progress(10, 100)
        return root / variant.id

    monkeypatch.setattr(detect_choice, "ensure_weights", ensure)

    class Context:
        cancelled = None

        def progress(self, done, total, unit="items", phase=None):
            calls.append((done, total, unit, phase))

    detect.component_specs(tmp_path, matching_choice(), False, Context())
    assert calls and set(calls) == {(10, 100, "bytes", "download")}


def test_a_detector_worker_gets_its_architecture_and_the_input_size_of_its_variant(tmp_path, monkeypatch):
    family = Families().get("det-finetune-rfdetr")
    variant = next(item for item in family.variants if item["id"] == "base")
    choice = detect.DetectChoice(family, variant, "cpu", {}, variant_parts(Components(), variant))
    monkeypatch.setattr(
        detect_choice, "ensure_weights", lambda root, component, variant, *rest: root / variant.id
    )
    context = type("Context", (), {"progress": None, "cancelled": None})()
    (spec,) = detect.component_specs(tmp_path, choice, False, context).values()
    assert set(detect.component_specs(tmp_path, choice, False, context)) == {detect_choice.DETECTOR_ROLE}
    assert spec["size"] == 560 and "resolution" not in spec["config"]
    assert spec["config"]["backbone_config"]["patch_size"] == 14 and spec["weights"] == str(tmp_path / "base")
    assert detect.cache_inputs(tmp_path, choice) == {}


def test_clean_all_applies_the_threshold_and_the_suppression_of_the_choice():
    choice = detect.DetectChoice(
        Families().get("fake-detect"), {"id": "mean"}, "cpu", {"score_threshold": 0.5, "nms_iou": 0.5}
    )
    boxes = {
        "a": [
            PredictedBox("c1", (0.1, 0.1, 0.2, 0.2), 0.9),
            PredictedBox("c1", (0.1, 0.1, 0.2, 0.21), 0.8),
            PredictedBox("c1", (0.6, 0.6, 0.2, 0.2), 0.4),
        ],
        "b": [],
    }
    assert detect.clean_all(boxes, choice) == {"a": [boxes["a"][0]], "b": []}


def test_a_deimv2_worker_gets_its_component_id_and_the_size_of_its_variant(tmp_path, monkeypatch):
    family = Families().get("det-finetune-deimv2")
    variant = next(item for item in family.variants if item["id"] == "atto")
    choice = detect.DetectChoice(family, variant, "cpu", {}, variant_parts(Components(), variant))
    monkeypatch.setattr(
        detect_choice, "ensure_weights", lambda root, component, variant, *rest: root / variant.id
    )
    monkeypatch.setattr(detect_choice, "ensure_code", lambda root, component, *rest: root / "code")
    context = type("Context", (), {"progress": None, "cancelled": None})()
    spec = detect.component_specs(tmp_path, choice, False, context)[detect_choice.DETECTOR_ROLE]
    assert (spec["id"], spec["size"], spec["std"]) == ("deimv2", 320, [1.0, 1.0, 1.0])
    assert spec["config"]["HGNetv2"]["name"] == "Atto" and "resolution" not in spec["config"]
    assert spec["code"]["root"] == str(tmp_path / "code")  # the model code downloaded on demand
    assert "engine/deim/deim_decoder.py" in spec["code"]["files"]


def test_a_finetuned_deimv2_version_still_asks_for_its_model_code_when_it_is_missing(tmp_path):
    family = Families().get("det-finetune-deimv2")
    variant = next(item for item in family.variants if item["id"] == "atto")
    parts = variant_parts(Components(), variant)
    with pytest.raises(WeightsConsentRequired) as raised:
        detect_choice.require_consent_to_run(tmp_path, family, parts)
    assert raised.value.params["non_commercial"] is True
    assert raised.value.params["bytes"] == Components().get("deimv2").code.bytes


def test_a_finetuned_version_runs_without_its_pretrained_weights(tmp_path, monkeypatch):
    family = Families().get("det-finetune-dfine")
    variant = next(item for item in family.variants if item["id"] == "nano")
    choice = detect.DetectChoice(family, variant, "cpu", {}, variant_parts(Components(), variant))
    asked = []
    monkeypatch.setattr(detect_choice, "ensure_weights", lambda *args: asked.append(args))
    context = type("Context", (), {"progress": None, "cancelled": None})()
    spec = detect_choice.component_specs(tmp_path, choice, False, context, True)[detect_choice.DETECTOR_ROLE]
    assert spec["weights"] is None and spec["id"] == "dfine" and spec["config"] and asked == []
    detect_choice.require_consent_to_run(
        tmp_path, family, choice.parts
    )  # nothing downloaded, no consent asked
    assert detect_choice.uses_own_weights(family)
    assert not detect_choice.uses_own_weights(Families().get("det-matching-ntt"))
    with pytest.raises(WeightsConsentRequired):
        detect_choice.require_consent_to_run(tmp_path, Families().get("det-matching-ntt"), choice.parts)


def test_a_dfine_worker_gets_its_component_id_and_640_px(tmp_path, monkeypatch):
    family = Families().get("det-finetune-dfine")
    variant = next(item for item in family.variants if item["id"] == "nano")
    choice = detect.DetectChoice(family, variant, "cpu", {}, variant_parts(Components(), variant))
    monkeypatch.setattr(
        detect_choice, "ensure_weights", lambda root, component, variant, *rest: root / variant.id
    )
    context = type("Context", (), {"progress": None, "cancelled": None})()
    spec = detect.component_specs(tmp_path, choice, False, context)[detect_choice.DETECTOR_ROLE]
    assert (spec["id"], spec["size"], spec["std"]) == ("dfine", 640, [1.0, 1.0, 1.0])
    assert spec["config"]["feat_strides"] == [16, 32] and "resolution" not in spec["config"]


def test_an_owlv2_worker_gets_its_architecture_and_a_region_cache_named_after_variant_and_size(
    tmp_path, monkeypatch
):
    family = Families().get("det-matching-owlv2")
    variant = next(item for item in family.variants if item["id"] == "large")
    choice = detect.DetectChoice(family, variant, "cpu", {}, variant_parts(Components(), variant))
    monkeypatch.setattr(
        detect_choice, "ensure_weights", lambda root, component, variant, *rest: root / variant.id
    )
    context = type("Context", (), {"progress": None, "cancelled": None})()
    spec = detect.component_specs(tmp_path, choice, False, context)[detect_choice.DETECTOR_ROLE]
    assert (spec["id"], spec["size"], spec["weights"]) == ("owlv2", 1008, str(tmp_path / "large"))
    assert spec["config"]["vision_config"]["patch_size"] == 14 and "resolution" not in spec["config"]
    assert detect.cache_inputs(tmp_path, choice) == {
        "cache": str(tmp_path / inputs.MATCHING_CACHE / "owlv2-large-1008")
    }
