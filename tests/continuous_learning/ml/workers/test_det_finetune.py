"""The worker of the DETR fine-tuning families with the NumPy engine and the real networks (marked ``ml``):
random weights on two images, and the pretrained weights of the component when they are in the cache."""

import io
import json
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from tests.continuous_learning.ml.workers.conftest import load_worker, rising

from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.core.runner import RUN_SCRIPT
from continuous_learning.ml.workers._common import read_lines
from continuous_learning.ml.workers._protocol import Session

WORKERS = Path(RUN_SCRIPT).parent
FAKE = {"test": {"fake": True}}
FAST = {"epochs": 3, "batch_size": 2, "patience": 0}

worker = load_worker("det_finetune")


def picture(path: Path, shade: int) -> dict:
    """A flat picture of one shade, as ``{id, path}``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((24, 32, 3), shade, dtype=np.uint8)).save(path)
    return {"id": path.stem.rjust(16, "0"), "path": str(path)}


def view(path: Path, items: list[dict], shades: list[int]) -> Path:
    """Write a dataset view: dark images have a box of c001 on the left, bright ones of c002 on the right."""
    lines = [
        {
            "image_id": item["id"],
            "path": item["path"],
            "w": 32,
            "h": 24,
            "objects": [
                {"kind": "box", "class": "c001", "bbox": [0.1, 0.2, 0.3, 0.4]}
                if shade < 128
                else {"kind": "box", "class": "c002", "bbox": [0.6, 0.2, 0.3, 0.4]}
            ],
            "absent": [],
            "complete": True,
        }
        for item, shade in zip(items, shades, strict=True)
    ]
    path.write_text("\n".join(json.dumps(line) for line in lines), encoding="utf-8")
    return path


def spec_of(folder: Path, **params) -> dict:
    shades = [20, 40, 220, 240]
    train = [picture(folder / "t" / f"{n}.png", shade) for n, shade in enumerate(shades)]
    check = [picture(folder / "v" / f"{n + 10}.png", shade) for n, shade in enumerate([30, 230])]
    targets = [picture(folder / "p" / f"{n + 20}.png", shade) for n, shade in enumerate([25, 235])]
    return {
        **FAKE,
        "seed": 3,
        "params": {**FAST, **params},
        "out_dir": str(folder / "out"),
        "inputs": {
            "classes": ["c001", "c002"],
            "dataset": str(view(folder / "dataset.jsonl", train, shades)),
            "validation_dataset": str(view(folder / "validation.jsonl", check, [30, 230])),
            "validation": check,
            "predict": targets,
        },
    }


def session() -> tuple[Session, io.StringIO]:
    out = io.StringIO()
    return Session("j1", out), out


def read_boxes(path: Path) -> dict[str, list[dict]]:
    lines = [json.loads(text) for text in path.read_text(encoding="utf-8").splitlines() if text.strip()]
    return {line["image_id"]: line["boxes"] for line in lines}


def test_det_finetune_passes_the_detection_contract(detection_contract, tmp_path, monkeypatch):
    detection_contract.check_family("det-finetune-rfdetr", tmp_path, monkeypatch, extra=FAKE, params=FAST)


def test_the_manifest_declares_a_finetune_detector_on_the_rfdetr_component():
    family = Families().get("det-finetune-rfdetr")
    assert (family.functionality, family.approach, family.artefact) == ("detection", "finetune", "weights")
    assert family.components == ("rfdetr",) and family.extra == "rfdetr"
    assert [variant["id"] for variant in family.variants] == ["nano", "small", "medium", "base", "large"]
    component = Components().get("rfdetr")
    assert {variant.id for variant in component.variants} == {variant["id"] for variant in family.variants}


def test_fit_reports_every_epoch_keeps_the_best_and_finds_the_class_by_shade(tmp_path):
    spec = spec_of(tmp_path)
    live, out = session()
    result = worker.Family(spec).fit(live)
    assert result["trained"] is True and result["epochs_run"] == 3
    epochs = [json.loads(line) for line in out.getvalue().splitlines() if '"epoch"' in line]
    assert [item["epoch"] for item in epochs] == [1, 2, 3]
    assert all("val_map50" in item["metrics"] for item in epochs)
    assert 1 <= result["best_epoch"] <= 3 and result["validation"]["map50"] == pytest.approx(1.0)
    found = read_boxes(tmp_path / "out" / "boxes.jsonl")
    dark, bright = (found[item["id"]] for item in spec["inputs"]["predict"])
    assert max(dark, key=lambda box: box["score"])["class"] == "c001"
    assert max(bright, key=lambda box: box["score"])["class"] == "c002"
    description = json.loads((tmp_path / "out" / "weights" / "model.json").read_text(encoding="utf-8"))
    assert description["classes"] == ["c001", "c002"] and description["file"] == "model.npz"


def test_without_validation_boxes_the_last_epoch_is_kept(finetune_checks):
    finetune_checks(worker, spec_of, session).without_validation_keeps_the_last_epoch()


def test_a_tied_map50_keeps_the_epoch_whose_boxes_overlap_the_truth_best(finetune_checks, monkeypatch):
    patches = [
        (worker._det_metrics, "map50", lambda *args: 1.0),
        (worker._det_metrics, "mean_iou", rising()),
    ]
    finetune_checks(worker, spec_of, session).a_tie_goes_to_the_epoch_the_tie_breaker_prefers(
        monkeypatch, patches
    )


def test_patience_stops_when_the_validation_does_not_improve(finetune_checks, monkeypatch):
    monkeypatch.setattr(
        worker._det_metrics, "mean_iou", lambda *args: 0.5
    )  # the tie-breaker does not improve either
    finetune_checks(worker, spec_of, session).patience_stops_without_improvement()


def test_an_unreadable_training_image_is_warned_and_skipped(finetune_checks):
    finetune_checks(worker, spec_of, session).unreadable_image_is_warned_and_skipped(delete_files=True)


def test_a_large_training_image_is_shrunk_before_its_view_and_its_boxes_stay_as_drawn(tmp_path, make_image):
    family = worker.Family(spec_of(tmp_path))
    side = family.engine.size
    photo = make_image(tmp_path / "big.jpg", size=(side * 16, side * 8))
    seen = []
    family.prepare = lambda image: seen.append(image.size) or np.zeros((3, side, side), np.float32)
    boxes = np.asarray([[0.1, 0.2, 0.3, 0.4]], np.float32)
    rng = np.random.default_rng(0)
    _, centres, kept = family.training_view(str(photo), boxes, np.zeros(1, np.int64), rng)
    assert seen == [(side * 4, side * 2)]  # read at 1/4, the shorter side twice the input
    assert centres[0].tolist() == pytest.approx([0.25, 0.4, 0.3, 0.4]) and kept.tolist() == [0]


class RecordingEngine(worker._det_engine.FakeEngine):
    """The NumPy engine, keeping the row examples each ``build`` got."""

    def build(self, classes, pretrained, start=None, examples=None):
        self.given = list(examples or [])
        super().build(classes, pretrained, start, examples)


def test_the_row_examples_are_the_first_readable_training_images_with_their_centre_boxes(tmp_path):
    family = worker.Family(spec_of(tmp_path))
    samples = family.samples(read_lines(Path(family.inputs["dataset"])))
    Path(samples[0][0]["path"]).unlink()  # unreadable: skipped
    samples.append(
        ({"path": str(tmp_path / "none.png")}, np.zeros((0, 4), np.float32), np.zeros(0, np.int64))
    )
    examples = family.row_examples(samples)
    assert len(examples) == 3 and examples[0][0].shape == (3, family.engine.size, family.engine.size)
    centres, labels = examples[0][1]
    assert centres[0].tolist() == pytest.approx([0.25, 0.4, 0.3, 0.4]) and labels.tolist() == [0]
    assert len(family.row_examples(samples[1:3] * 10)) == worker.ROW_EXAMPLES


def test_fit_gives_the_network_the_row_examples_of_the_training_images(tmp_path):
    spec = spec_of(tmp_path)
    family = worker.Family(spec)
    family.engine = RecordingEngine(spec)
    live, _ = session()
    family.fit(live)
    assert len(family.engine.given) == 4


@pytest.mark.ml
def test_the_real_network_with_random_weights_keeps_the_contract():
    for name in ("torch", "transformers", "scipy"):
        pytest.importorskip(name)
    component = Components().get("rfdetr")
    config = component.variant_config(component.variant("nano"))
    config.pop("resolution")
    spec = {
        "test": {"random_weights": True},
        "seed": 0,
        "params": {"batch_size": 2},
        "component": {"detector": {"config": config, "size": 384}},
    }
    assert worker.Family(spec).self_check(session()[0])["ok"] is True


@pytest.mark.ml
def test_the_pretrained_nano_learns_two_shades_on_a_few_epochs(tmp_path):
    for name in ("torch", "transformers", "scipy"):
        pytest.importorskip(name)
    weights = os.environ.get("CL_RFDETR_NANO_WEIGHTS")  # the model.safetensors of the component, once cached
    if not weights or not Path(weights).is_file():
        pytest.skip("the pretrained weights of rfdetr:nano are not in the cache")
    component = Components().get("rfdetr")
    config = component.variant_config(component.variant("nano"))
    spec = spec_of(tmp_path, epochs=4, batch_size=2, learning_rate=0.0002)
    spec.pop("test")
    spec["component"] = {"detector": {"config": config, "size": config.pop("resolution"), "weights": weights}}
    result = worker.Family(spec).fit(session()[0])
    assert result["trained"] is True and np.isfinite(result["history"][-1]["loss"])
    assert set(read_boxes(tmp_path / "out" / "boxes.jsonl")) == {
        item["id"] for item in spec["inputs"]["predict"]
    }


def test_a_warm_start_begins_from_an_earlier_version_with_the_same_classes(finetune_checks):
    finetune_checks(worker, spec_of, session).warm_start_begins_from_the_earlier_version("boxes")


def test_export_writes_the_file_and_skips_the_check_with_the_numpy_engine(tmp_path):
    worker.Family(spec_of(tmp_path / "a")).fit(session()[0])
    spec = {
        **FAKE,
        "out_dir": str(tmp_path / "x"),
        "inputs": {"weights": str(tmp_path / "a" / "out" / "weights" / "model.npz")},
    }
    family = worker.Family(spec)
    result = family.export(session()[0])
    assert (result["file"], result["size"], result["check"]) == (
        "model.onnx",
        worker._det_engine.FAKE_SIZE,
        "skipped",
    )
    assert (tmp_path / "x" / "model.onnx").is_file() and result["check_reason"] == "fake engine"
    scores, boxes = family.engine.export(tmp_path / "x" / "again.onnx", np.zeros((1, 3, 16, 16), np.float32))
    assert scores.shape == (1, 2, 2) and boxes.shape == (1, 2, 4)


@pytest.mark.ml
def test_the_real_network_exports_scores_and_boxes_that_onnx_runtime_reproduces(tmp_path):
    for name in ("torch", "transformers", "scipy", "onnx", "onnxruntime"):
        pytest.importorskip(name)
    component = Components().get("rfdetr")
    config = component.variant_config(component.variant("nano"))
    config.pop("resolution")
    detector = {"config": config, "size": worker._rfdetr.smallest_resolution(config)}
    made = worker.Family(
        {
            "test": {"random_weights": True},
            "out_dir": str(tmp_path / "v"),
            "inputs": {"classes": ["a", "b"]},
            "component": {"detector": detector},
        }
    )
    made.engine.build(made.classes, pretrained=False)
    made.write_model()
    spec = {
        "out_dir": str(tmp_path / "x"),
        "inputs": {"weights": str(tmp_path / "v" / "weights" / "model.safetensors")},
        "component": {"detector": detector},
    }
    result = worker.Family(spec).export(session()[0])
    assert result["check"] == "passed", result


def tamper_scores(target: Path, proposals: int, lift: float | None) -> None:
    """Change the proposal scores the file's ``TopK`` sees: ``lift`` added to proposal 1, or all negated."""
    onnx = pytest.importorskip("onnx")
    model = onnx.load(str(target))
    node = next(item for item in model.graph.node if item.op_type == "TopK")
    scores, changed = node.input[0], node.input[0] + "_tampered"
    if lift is None:
        model.graph.node.append(onnx.helper.make_node("Neg", [scores], [changed]))
    else:
        delta = np.zeros(proposals, np.float32)
        delta[1] = lift
        model.graph.initializer.append(onnx.numpy_helper.from_array(delta, "tamper_delta"))
        model.graph.node.append(onnx.helper.make_node("Add", [scores, "tamper_delta"], [changed]))
    node.input[0] = changed
    onnx.save(model, str(target))


@pytest.mark.ml
@pytest.mark.parametrize(("equal", "lift", "check"), [(True, 1e-6, "passed"), (False, None, "failed")])
def test_a_file_taking_equal_proposals_in_another_order_passes_its_check_and_worse_ones_fail(
    tmp_path, equal, lift, check
):
    for name in ("transformers", "scipy", "onnx", "onnxruntime"):
        pytest.importorskip(name)
    torch = pytest.importorskip("torch")
    component = Components().get("rfdetr")
    config = component.variant_config(component.variant("nano"))
    config.pop("resolution")
    detector = {"config": config, "size": worker._rfdetr.smallest_resolution(config)}
    made = worker.Family(
        {
            "test": {"random_weights": True},
            "out_dir": str(tmp_path / "v"),
            "inputs": {"classes": ["a", "b"]},
            "component": {"detector": detector},
        }
    )
    made.engine.build(made.classes, pretrained=False)
    if equal:  # every proposal scores the same: any order of them is a top-k of the network
        head = made.engine.model.model.enc_out_class_embed[0]
        with torch.no_grad():
            head.weight.zero_()
            head.bias.zero_()
    made.write_model()
    family = worker.Family(
        {
            "out_dir": str(tmp_path / "x"),
            "inputs": {"weights": str(tmp_path / "v" / "weights" / "model.safetensors")},
            "component": {"detector": detector},
        }
    )
    export = family.engine.export

    proposals = (detector["size"] // config["backbone_config"]["patch_size"]) ** 2

    def export_tampered(target: Path, example: np.ndarray) -> tuple[np.ndarray, ...]:
        expected = export(target, example)
        tamper_scores(target, proposals, lift)  # lifted by a millionth: proposal 1 before proposal 0
        return expected

    family.engine.export = export_tampered
    result = family.export(session()[0])
    assert result["check"] == check, result
    if equal:  # two ranks moved in each of the two images
        assert result["max_difference"] <= worker.ONNX_TOLERANCE and result["check_reason"].startswith("4 ")


def test_dfine_passes_the_detection_contract(detection_contract, tmp_path, monkeypatch):
    detection_contract.check_family("det-finetune-dfine", tmp_path, monkeypatch, extra=FAKE, params=FAST)


def test_deimv2_passes_the_detection_contract(detection_contract, tmp_path, monkeypatch):
    detection_contract.check_family("det-finetune-deimv2", tmp_path, monkeypatch, extra=FAKE, params=FAST)


def test_the_manifest_declares_a_research_only_finetune_detector_on_the_deimv2_component():
    family = Families().get("det-finetune-deimv2")
    assert (family.functionality, family.approach, family.artefact) == ("detection", "finetune", "weights")
    assert family.components == ("deimv2",) and family.extra == "deimv2" and family.devices["cpu"] == "slow"
    assert [variant["id"] for variant in family.variants] == ["atto", "femto", "pico", "n"]
    assert family.licence["kind"] == "research_only" and family.licence["gated"] is False
    component = Components().get("deimv2")
    assert {variant.id for variant in component.variants} == {variant["id"] for variant in family.variants}


def test_the_family_builds_the_deimv2_engine_for_its_component():
    made = worker.Family({"component": {"detector": {"id": "deimv2", "config": {}, "size": 320}}})
    assert isinstance(made.engine, worker._det_engine._deimv2.DeimEngine) and made.engine.size == 320


def deimv2_detector(variant: str, code: dict) -> dict:
    """The ``component.detector`` of a DEIMv2 variant for a spec, with its downloaded model code."""
    component = Components().get("deimv2")
    config = component.variant_config(component.variant(variant))
    size = config.pop("resolution")
    return {"id": "deimv2", "config": config, "size": size, "mean": [0.0] * 3, "std": [1.0] * 3, "code": code}


@pytest.mark.ml
def test_the_real_deimv2_with_random_weights_keeps_the_contract(monkeypatch, deimv2_code):
    monkeypatch.syspath_prepend(str(WORKERS))  # the engine imports its sibling modules when it builds
    for name in ("torch", "torchvision", "scipy"):
        pytest.importorskip(name)
    spec = {
        "test": {"random_weights": True},
        "seed": 0,
        "params": {"batch_size": 2},
        "component": {"detector": deimv2_detector("atto", deimv2_code)},
    }
    assert worker.Family(spec).self_check(session()[0])["ok"] is True


def export_deimv2(tmp_path, code: dict):
    """Write a DEIMv2 Atto version with random weights, then export it to ONNX."""
    detector = deimv2_detector("atto", code)
    first = {
        "out_dir": str(tmp_path / "v"),
        "inputs": {"classes": ["a", "b"]},
        "component": {"detector": detector},
    }
    made = worker.Family({**first, "test": {"random_weights": True}})
    made.engine.build(made.classes, pretrained=False)
    made.write_model()
    spec = {
        "out_dir": str(tmp_path / "x"),
        "inputs": {"weights": str(tmp_path / "v" / "weights" / "model.safetensors")},
        "component": {"detector": detector},
    }
    return worker.Family(spec).export(session()[0])


@pytest.mark.ml
def test_the_real_deimv2_exports_an_onnx_file_with_scores_and_boxes(tmp_path, monkeypatch, deimv2_code):
    for name in ("torch", "torchvision", "scipy", "safetensors", "onnx", "onnxruntime"):
        pytest.importorskip(name)
    monkeypatch.syspath_prepend(str(WORKERS))
    result = export_deimv2(tmp_path, deimv2_code)
    # random weights give a degenerate network (its queries tie), so only the file is checked here; the
    # match with ONNX Runtime is checked on the pretrained weights below
    assert result["file"] == "model.onnx" and result["size"] == 320 and result["bytes"] > 0
    runtime = pytest.importorskip("onnxruntime").InferenceSession(
        str(tmp_path / "x" / "model.onnx"), providers=["CPUExecutionProvider"]
    )
    scores, boxes = runtime.run(["scores", "boxes"], {"image": np.zeros((1, 3, 320, 320), np.float32)})
    assert scores.shape == (1, 100, 2) and boxes.shape == (1, 100, 4)


@pytest.mark.ml
def test_the_pretrained_deimv2_atto_learns_and_its_onnx_export_matches_onnx_runtime(
    tmp_path, monkeypatch, deimv2_code
):
    for name in ("torch", "torchvision", "scipy", "safetensors", "onnx", "onnxruntime"):
        pytest.importorskip(name)
    weights = os.environ.get("CL_DEIMV2_ATTO_WEIGHTS")  # the model.safetensors of the component, once cached
    if not weights or not Path(weights).is_file():
        pytest.skip("the pretrained weights of deimv2:atto are not in the cache")
    monkeypatch.syspath_prepend(str(WORKERS))
    spec = spec_of(tmp_path, epochs=2, batch_size=2, resolution="320")
    spec.pop("test")
    spec["component"] = {"detector": {**deimv2_detector("atto", deimv2_code), "weights": weights}}
    result = worker.Family(spec).fit(session()[0])
    assert result["trained"] is True and np.isfinite(result["history"][-1]["loss"])
    exported = worker.Family(
        {
            "out_dir": str(tmp_path / "x"),
            "inputs": {
                "weights": str(tmp_path / "out" / "weights" / "model.safetensors"),
                "classes": spec["inputs"]["classes"],
            },
            "component": spec["component"],
        }
    ).export(session()[0])
    assert exported["check"] == "passed", exported


def test_the_manifest_declares_a_finetune_detector_on_the_dfine_component():
    family = Families().get("det-finetune-dfine")
    assert (family.functionality, family.approach, family.artefact) == ("detection", "finetune", "weights")
    assert family.components == ("dfine",) and family.extra == "dfine" and family.devices["cpu"] == "slow"
    assert [variant["id"] for variant in family.variants] == ["nano", "small", "medium", "large", "xlarge"]
    component = Components().get("dfine")
    assert {variant.id for variant in component.variants} == {variant["id"] for variant in family.variants}


def test_the_family_builds_the_engine_of_the_component_of_the_job():
    made = worker.Family({"component": {"detector": {"id": "dfine", "config": {}, "size": 640}}})
    assert isinstance(made.engine, worker._det_engine._dfine.DFineEngine) and made.engine.size == 640


def dfine_detector(size: int) -> dict:
    """The ``component.detector`` of the D-FINE Nano for a spec, at an input side."""
    component = Components().get("dfine")
    config = component.variant_config(component.variant("nano"))
    config.pop("resolution")
    return {"id": "dfine", "config": config, "size": size, "mean": [0.0] * 3, "std": [1.0] * 3}


@pytest.mark.ml
def test_the_real_dfine_with_random_weights_keeps_the_contract():
    for name in ("torch", "transformers", "scipy"):
        pytest.importorskip(name)
    spec = {
        "test": {"random_weights": True},
        "seed": 0,
        "params": {"batch_size": 2},
        "component": {"detector": dfine_detector(640)},
    }
    assert worker.Family(spec).self_check(session()[0])["ok"] is True


@pytest.mark.ml
def test_the_pretrained_dfine_nano_learns_two_shades_on_a_few_epochs(tmp_path):
    for name in ("torch", "transformers", "scipy"):
        pytest.importorskip(name)
    weights = os.environ.get("CL_DFINE_NANO_WEIGHTS")  # the model.safetensors of the component, once cached
    if not weights or not Path(weights).is_file():
        pytest.skip("the pretrained weights of dfine:nano are not in the cache")
    spec = spec_of(tmp_path, epochs=3, batch_size=2, resolution="320")
    spec.pop("test")
    spec["component"] = {"detector": {**dfine_detector(640), "weights": weights}}
    result = worker.Family(spec).fit(session()[0])
    assert result["trained"] is True and np.isfinite(result["history"][-1]["loss"])
    assert set(read_boxes(tmp_path / "out" / "boxes.jsonl")) == {
        item["id"] for item in spec["inputs"]["predict"]
    }


@pytest.mark.ml
def test_the_real_dfine_exports_scores_and_boxes_that_onnx_runtime_reproduces(tmp_path):
    for name in ("torch", "transformers", "scipy", "onnx", "onnxruntime"):
        pytest.importorskip(name)
    detector = dfine_detector(320)
    made = worker.Family(
        {
            "test": {"random_weights": True},
            "out_dir": str(tmp_path / "v"),
            "inputs": {"classes": ["a", "b"]},
            "component": {"detector": detector},
        }
    )
    made.engine.build(made.classes, pretrained=False)
    made.write_model()
    spec = {
        "out_dir": str(tmp_path / "x"),
        "inputs": {"weights": str(tmp_path / "v" / "weights" / "model.safetensors")},
        "component": {"detector": detector},
    }
    result = worker.Family(spec).export(session()[0])
    assert result["check"] == "passed", result


def test_a_small_set_steps_the_optimiser_several_times_an_epoch_and_a_large_one_every_16_images():
    assert worker.accumulation(14, 2) == 1  # 14 images: a step every batch, 7 steps an epoch
    assert worker.accumulation(40, 2) == 5  # 10 images a step: 4 steps an epoch
    assert worker.accumulation(1000, 2) == 8 and worker.accumulation(1000, 4) == 4  # 16 images a step
    assert worker.accumulation(3, 4) == 1


def test_a_training_runs_more_epochs_than_asked_to_make_the_minimum_of_steps():
    assert worker.planned_epochs(20, 14, 2, 300) == (43, 43)  # 7 steps an epoch
    assert worker.planned_epochs(20, 1000, 2, 300) == (20, 5)  # 63 steps an epoch: as asked
    assert worker.planned_epochs(3, 4, 2, 0) == (3, 0)


def test_fit_raises_the_epochs_to_the_minimum_of_steps_and_does_not_stop_early_before_it(tmp_path):
    spec = spec_of(tmp_path, epochs=2, patience=1)
    spec["test"] = {**spec["test"], "min_steps": 10}  # 4 images, batches of 2: 2 steps an epoch, 5 epochs
    family = worker.Family(spec)
    result = family.fit(session()[0])
    assert result["epochs_run"] == 5
    assert family.engine.planned == (1, 5)
