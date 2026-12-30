"""The fine-tuning worker end to end through ``run.py``: the fake trainer always, the real one
(EfficientNet-B0 and DINOv2 ViT-S/14 through timm, random weights: nothing is downloaded) when the ML Python
has torch and timm.

The ML Python is ``CONTINUOUS_LEARNING_ML_PYTHON`` when set, else the Python running the tests; the real cases
are marked ``ml``: a tiny training (2 epochs, 12 generated images, CPU), a prediction with the saved weights,
and an export that either writes the ONNX file or fails with a clear message when ``onnx`` is missing.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from tests.continuous_learning.ml.workers.conftest import has_modules, load_worker, ml_python

from continuous_learning.ml.core.runner import RUN_SCRIPT
from continuous_learning.ml.workers import _protocol

FINETUNE = Path(RUN_SCRIPT).parent / "finetune.py"
FAKE = Path(__file__).resolve().parents[1] / "fake_trainer.py"


def images(folder, count=12):
    items = []
    for number in range(count):
        label = "red" if number % 2 else "blue"
        colour = (200, 40, 40) if label == "red" else (40, 40, 200)
        pixels = np.asarray(colour, float) + np.random.default_rng(number).normal(0, 30, size=(40, 40, 3))
        path = folder / f"{number}.png"
        Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8)).save(path)
        items.append({"id": f"i{number}", "path": str(path), "label": label})
    return items


def spec(worker, model, op, inputs, size):
    return {
        "protocol": _protocol.PROTOCOL_VERSION,
        "job": "j1",
        "op": op,
        "family": "cls-finetune-timm",
        "family_version": 1,
        "worker": str(worker),
        "variant": "v",
        "device": "cpu",
        "threads": 2,
        "seed": 0,
        "params": {
            "epochs": 2,
            "batch_size": 4,
            "learning_rate": 0.001,
            "unfrozen_blocks": 1,
            "image_size": size,
            "augmentation": "strong",
            "rotations": True,
            "balanced_sampling": True,
            "patience": 1,
            "validation_share": 0.2,
            "seed": 0,
        },
        "component": {"model": model, "size": size, "mean": [0.5] * 3, "std": [0.25] * 3, "weights": None},
        "inputs": inputs,
        "out_dir": "out",
        "test": {"random_weights": True},
    }


def run(python, folder, data):
    path = folder / f"{data['op']}.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    done = subprocess.run(
        [python, "-u", str(RUN_SCRIPT), str(path)], cwd=folder, capture_output=True, text=True, timeout=900
    )
    lines = [json.loads(line) for line in done.stdout.splitlines() if line.strip()]
    # a heartbeat may come at any time, even before hello when imports are slow
    lines = [line for line in lines if line["type"] != _protocol.HEARTBEAT]
    return done.returncode, lines


@pytest.fixture(
    params=[
        pytest.param(("fake", FAKE, "fake", 32), id="fake"),
        pytest.param(
            ("real", FINETUNE, "efficientnet_b0", 64), id="efficientnet-random", marks=pytest.mark.ml
        ),
        pytest.param(
            ("real", FINETUNE, "vit_small_patch14_dinov2", 56), id="dinov2-random", marks=pytest.mark.ml
        ),
    ]
)
def worker(request):
    kind, path, model, size = request.param
    if kind == "fake":
        return sys.executable, path, model, size
    python = ml_python()
    if not has_modules(python, "torch, timm"):
        pytest.skip("the ML Python has no torch or timm")
    return python, path, model, size


@pytest.mark.slow
def test_fit_reports_each_epoch_keeps_weights_and_scores_then_predict_and_export(worker, tmp_path):
    python, path, model, size = worker
    items = images(tmp_path)
    inputs = {
        "classes": ["blue", "red"],
        "train": items[:8],
        "validation": items[8:],
        "predict": [{"id": item["id"], "path": item["path"]} for item in items],
    }
    code, lines = run(python, tmp_path, spec(path, model, "fit", inputs, size))
    kinds = [line["type"] for line in lines]
    assert code == 0, lines[-1]
    assert kinds[0] == "hello" and kinds[-1] == "done" and 1 <= kinds.count("epoch") <= 2
    epoch = next(line for line in lines if line["type"] == "epoch")
    assert epoch["epochs"] == 2 and {"loss", "val_macro_f1"} <= set(epoch["metrics"])
    result = lines[-1]["result"]
    assert result["trained"] is True and result["best_epoch"] in (1, 2)
    scores = np.load(tmp_path / "out" / "scores.npy")
    assert scores.shape == (12, 2) and np.allclose(scores.sum(axis=1), 1.0, atol=1e-4)
    assert json.loads((tmp_path / "out" / "validation.ids.json").read_text()) == ["i8", "i9", "i10", "i11"]
    weights = tmp_path / "out" / "weights" / "model.pt"
    assert weights.is_file()
    again = {"classes": ["blue", "red"], "weights": str(weights), "predict": inputs["predict"][:3]}
    (tmp_path / "out" / "scores.npy").unlink()
    code, lines = run(python, tmp_path, spec(path, model, "predict", again, size))
    assert code == 0 and np.load(tmp_path / "out" / "scores.npy").shape == (3, 2)
    code, lines = run(python, tmp_path, spec(path, model, "export", again, size))
    if code == 0:
        assert (
            lines[-1]["result"]["check"] in ("passed", "skipped")
            and (tmp_path / "out" / "model.onnx").is_file()
        )
    else:  # the onnx package is missing from the ML Python: the error says so
        assert lines[-1]["type"] == "error" and "onnx" in lines[-1]["message"].lower()


@pytest.mark.ml
@pytest.mark.slow
def test_lora_trains_the_updates_and_saves_a_plain_network_that_predicts_the_same(tmp_path):
    python = ml_python()
    if not has_modules(python, "torch, timm"):
        pytest.skip("the ML Python has no torch or timm")
    items = images(tmp_path)
    inputs = {
        "classes": ["blue", "red"],
        "train": items[:8],
        "validation": items[8:],
        "predict": [{"id": item["id"], "path": item["path"]} for item in items],
    }
    model = "vit_small_patch14_dinov2"
    data = spec(FINETUNE, model, "fit", inputs, 56)
    data["params"].update(method="lora", lora_rank=4, augmentation="none", rotations=False)
    code, lines = run(python, tmp_path, data)
    assert code == 0, lines[-1]
    result = lines[-1]["result"]
    # the updates (two per attention layer: qkv and proj), the head and the final norm; no block whole
    assert result["trained"] is True and result["trained_tensors"] == 12 * 2 * 2 + 2 + 2
    fitted = np.load(tmp_path / "out" / "scores.npy")
    weights = tmp_path / "out" / "weights" / "model.pt"
    again = {"classes": ["blue", "red"], "weights": str(weights), "predict": inputs["predict"]}
    (tmp_path / "out" / "scores.npy").unlink()
    code, lines = run(python, tmp_path, spec(FINETUNE, model, "predict", again, 56))
    assert code == 0, lines[-1]  # the plain timm network loads the folded weights
    assert np.allclose(np.load(tmp_path / "out" / "scores.npy"), fitted, atol=1e-4)
    data = spec(FINETUNE, model, "self_check", {}, 56)
    data["params"]["method"] = "lora"
    code, lines = run(python, tmp_path, data)
    assert code == 0 and lines[-1]["result"]["ok"] is True


@pytest.mark.ml
@pytest.mark.slow
def test_a_stop_request_ends_the_training_and_keeps_the_best_epoch_so_far(tmp_path):
    python = ml_python()
    if not has_modules(python, "torch, timm"):
        pytest.skip("the ML Python has no torch or timm")
    items = images(tmp_path)
    inputs = {
        "classes": ["blue", "red"],
        "train": items[:8],
        "validation": items[8:],
        "predict": [{"id": item["id"], "path": item["path"]} for item in items],
    }
    data = spec(FINETUNE, "efficientnet_b0", "fit", inputs, 64)
    data["params"].update(epochs=6, patience=0)
    data["stop_file"] = str(tmp_path / "stop")
    path = tmp_path / "fit.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    process = subprocess.Popen(
        [python, "-u", str(RUN_SCRIPT), str(path)], cwd=tmp_path, stdout=subprocess.PIPE, text=True
    )
    lines = []
    for raw in process.stdout:
        line = json.loads(raw)
        lines.append(line)
        if line["type"] == "epoch":
            (tmp_path / "stop").touch()  # asked while the first epoch is the only one checked
    assert process.wait(timeout=900) == 0, lines[-1]
    result = lines[-1]["result"]
    assert result["trained"] is True and 1 <= result["best_epoch"] <= result["epochs_run"] < 6
    assert (tmp_path / "out" / "weights" / "model.pt").is_file() and (
        tmp_path / "out" / "scores.npy"
    ).is_file()


@pytest.mark.gpu
def test_on_a_gpu_fine_tuning_trains_and_its_weights_answer_the_same_on_the_cpu(cuda_python, tmp_path):
    if not has_modules(cuda_python, "torch, timm"):
        pytest.skip("the ML Python has no torch or timm")
    items = images(tmp_path)
    inputs = {
        "classes": ["blue", "red"],
        "train": items[:8],
        "validation": items[8:],
        "predict": [{"id": item["id"], "path": item["path"]} for item in items],
    }
    model = "efficientnet_b0"
    data = spec(FINETUNE, model, "fit", inputs, 64)
    data["device"] = "cuda:0"
    code, lines = run(cuda_python, tmp_path, data)
    assert code == 0, lines[-1]
    assert lines[-1]["result"]["trained"] is True and lines[-1]["result"]["device"] == "cuda:0"
    fitted = np.load(tmp_path / "out" / "scores.npy")
    weights = tmp_path / "out" / "weights" / "model.pt"
    again = {"classes": ["blue", "red"], "weights": str(weights), "predict": inputs["predict"]}
    (tmp_path / "out" / "scores.npy").unlink()
    code, lines = run(cuda_python, tmp_path, spec(FINETUNE, model, "predict", again, 64))
    assert code == 0, lines[-1]  # the weights saved on the GPU load on the CPU
    assert lines[-1]["result"]["device"] == "cpu"
    assert np.allclose(np.load(tmp_path / "out" / "scores.npy"), fitted, atol=1e-3)


def test_a_tie_on_the_macro_f1_goes_to_the_epoch_with_the_lower_validation_loss():
    pytest.importorskip("timm")
    finetune = load_worker("finetune")
    assert finetune.improves(1.0, 0.3, None)
    assert finetune.improves(1.0, 0.3, (1.0, 0.6)) and not finetune.improves(1.0, 0.6, (1.0, 0.3))
    assert not finetune.improves(1.0, 0.3, (1.0, 0.3))  # the same on both: the earlier epoch stays
    assert finetune.improves(0.9, 9.0, (0.8, 0.1)) and not finetune.improves(0.8, 0.01, (0.9, 9.0))
    history = [{"epoch": 1, "val_loss": 0.6}, {"epoch": 2}]
    assert finetune.best_of((1.0, 1, None), history) == (1.0, 0.6)
    assert finetune.best_of((1.0, 2, None), history) == (1.0, float("inf"))  # an epoch of an older run
    assert finetune.best_of(None, history) is None


def test_the_validation_loss_is_the_mean_cross_entropy_of_the_right_class():
    pytest.importorskip("timm")
    finetune = load_worker("finetune")
    scores = np.array([[0.9, 0.1], [0.5, 0.5], [0.0, 1.0]])
    expected = (-np.log(0.9) - np.log(0.5) - np.log(1e-7)) / 3
    assert finetune.validation_loss(np.array([0, 1, 0]), scores) == pytest.approx(expected)
    assert finetune.validation_loss(np.array([], dtype=np.int64), np.zeros((0, 2))) == 0.0
