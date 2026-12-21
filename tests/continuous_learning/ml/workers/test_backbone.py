"""One contract for every backbone worker, run end to end through ``run.py``: the fake one always, the real
ones (DINOv2 ViT-S/14 with its class token, SigLIP 2 ViT-B/16 and PE-Core ViT-S/16 with their attention
pooling, ConvNeXt-T and EfficientNet-B0 with their global average, through timm, random weights: nothing is
downloaded) when the ML Python has torch and timm.

The ML Python is ``CONTINUOUS_LEARNING_ML_PYTHON`` when set, else the Python running the tests; the real case
is marked ``ml`` and skipped when that Python lacks torch or timm.
"""

import json
import os
import signal
import subprocess
import sys
from functools import cache
from pathlib import Path

import numpy as np
import pytest

from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.core.runner import RUN_SCRIPT
from continuous_learning.ml.embeddings.head_fit import fit
from continuous_learning.ml.embeddings.heads import head_arrays
from continuous_learning.ml.workers import _embedding


def ml_python():
    return os.environ.get("CONTINUOUS_LEARNING_ML_PYTHON") or sys.executable


@cache
def has_torch(python):
    try:
        found = subprocess.run(
            [python, "-c", "import torch, timm"], capture_output=True, timeout=300, check=False
        )
    except OSError:
        return False
    return found.returncode == 0


@cache
def has_open_clip(python):
    try:
        found = subprocess.run(
            [python, "-c", "import open_clip"], capture_output=True, timeout=300, check=False
        )
    except OSError:
        return False
    return found.returncode == 0


@pytest.fixture(
    params=[
        pytest.param("fake", id="fake"),
        pytest.param("dinov2", id="dinov2-random-weights", marks=pytest.mark.ml),
        pytest.param("dinov3", id="dinov3-random-weights", marks=pytest.mark.ml),
        pytest.param("siglip2", id="siglip2-random-weights", marks=pytest.mark.ml),
        pytest.param("pe", id="pe-random-weights", marks=pytest.mark.ml),
        pytest.param("bioclip", id="bioclip-random-weights", marks=pytest.mark.ml),
        pytest.param("tips", id="tips-random-weights", marks=pytest.mark.ml),
        pytest.param("convnext", id="convnext-random-weights", marks=pytest.mark.ml),
        pytest.param("efficientnet", id="efficientnet-random-weights", marks=pytest.mark.ml),
    ]
)
def worker(request, fake_components):
    if request.param == "fake":
        return sys.executable, fake_components.get("fakenet"), {}
    python = ml_python()
    if not has_torch(python):
        pytest.skip("the ML Python has no torch or timm")
    if request.param == "bioclip" and not has_open_clip(python):
        pytest.skip("the ML Python has no open_clip")
    return python, Components().get(request.param), {"random_weights": True}


def worker_spec(component, images, device="cpu"):
    """The spec the embed job writes (``ml/embeddings/embed.py``), built here from the component file
    alone (the variant of the CPU on every device, so two devices run the same network)."""
    variant = component.default_variant("cpu")
    preprocessing = component.preprocessing
    return {
        "protocol": 1,
        "job": "j1",
        "family": component.id,
        "family_version": component.version,
        "worker": str(component.worker),
        "device": device,
        "threads": 2,
        "seed": 0,
        "params": {"batch_size": 2, "segment_size": 2},
        "component": {
            "id": component.id,
            "model": variant.model,
            "dim": variant.dim,
            "size": preprocessing["size"],
            "mean": preprocessing["mean"],
            "std": preprocessing["std"],
            "interpolation": preprocessing["interpolation"],
            "token": component.output["token"],
            "config": component.variant_config(variant),
            "weights": None,
        },
        "inputs": {"images": images},
        "out_dir": "out",
    }


def run(worker, tmp_path, images, op="embed", cancel=False, inputs=None, views=1, device="cpu"):
    python, component, test = worker
    folder = tmp_path / f"run-{len(list(tmp_path.glob('run-*')))}"
    folder.mkdir()
    spec = worker_spec(component, images, device)
    spec.update(op=op, test=test, cancel_file=str(folder / "cancel"))
    spec["params"]["views"] = views
    if inputs is not None:
        spec["inputs"] = inputs
    if cancel:
        (folder / "cancel").touch()
    (folder / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    completed = subprocess.run(
        [python, "-u", str(RUN_SCRIPT), str(folder / "spec.json")],
        capture_output=True,
        text=True,
        cwd=folder,
        timeout=600,
        check=False,
    )
    # a heartbeat may come at any time, even before hello when imports are slow
    lines = [line for line in map(json.loads, completed.stdout.splitlines()) if line["type"] != "heartbeat"]
    ended = completed.returncode == 0 or after_done_crash(completed.returncode, lines)
    assert ended, completed.stderr[-2000:]
    return folder, lines


def after_done_crash(returncode, lines):
    """Whether the process died of a segmentation fault at interpreter exit, after its ``done`` line.

    The macOS runner now and then crashes this way while the native libraries unload. The server decides by
    the ``done`` line (``ml/core/runner.py``), not by the exit code, so the run itself is complete.

    Args:
        returncode: the exit code of the worker process.
        lines: its protocol lines.

    Returns:
        True on macOS for a SIGSEGV that came after the ``done`` line.
    """
    return (
        sys.platform == "darwin"
        and returncode == -signal.SIGSEGV
        and bool(lines)
        and lines[-1]["type"] == "done"
    )


def vectors_of(folder, lines):
    ids, rows = [], []
    for line in lines:
        if line["type"] == "segment":
            ids += json.loads((folder / line["ids_path"]).read_text(encoding="utf-8"))
            rows.append(np.load(folder / line["path"]))
    return ids, np.concatenate(rows) if rows else np.zeros((0, 0), dtype=np.float32)


@pytest.fixture
def four_images(tmp_path, make_image):
    return [
        {"id": f"i{n}", "path": str(make_image(tmp_path / "img" / f"{n}.jpg", seed=n, size=(90, 70)))}
        for n in range(4)
    ]


def test_embed_gives_one_normalised_float32_row_per_image(worker, tmp_path, four_images):
    folder, lines = run(worker, tmp_path, four_images)
    assert lines[0]["type"] == "hello" and lines[-1]["type"] == "done"
    ids, matrix = vectors_of(folder, lines)
    dim = worker[1].default_variant("cpu").dim
    assert ids == ["i0", "i1", "i2", "i3"]
    assert matrix.shape == (4, dim) and matrix.dtype == np.float32
    assert np.allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=1e-4)
    assert lines[-1]["result"]["embedded"] == 4 and lines[-1]["result"]["cancelled"] is False


def test_embed_is_deterministic(worker, tmp_path, four_images):
    first = vectors_of(*run(worker, tmp_path, four_images))[1]
    again = vectors_of(*run(worker, tmp_path, four_images))[1]
    assert np.allclose(first, again, atol=1e-5)


def test_a_bad_image_is_a_warning_not_a_failure(worker, tmp_path, four_images):
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"not an image")
    folder, lines = run(worker, tmp_path, [*four_images[:2], {"id": "bad", "path": str(bad)}])
    assert [line["code"] for line in lines if line["type"] == "warning"] == ["bad_image"]
    assert lines[-1]["result"]["skipped"] == ["bad"]
    assert vectors_of(folder, lines)[0] == ["i0", "i1"]


def test_a_cancel_before_the_first_batch_embeds_nothing(worker, tmp_path, four_images):
    folder, lines = run(worker, tmp_path, four_images, cancel=True)
    assert lines[-1]["result"]["embedded"] == 0 and lines[-1]["result"]["cancelled"] is True
    assert not list(Path(folder).glob("out/*.npy"))


def test_self_check_passes(worker, tmp_path):
    _, lines = run(worker, tmp_path, [], op="self_check")
    assert lines[-1]["result"]["ok"] is True


@pytest.fixture
def real_worker():
    python = ml_python()
    if not has_torch(python):
        pytest.skip("the ML Python has no torch or timm")
    # ConvNeXt-T: with random weights its vectors still differ from image to image (those of a random ViT are
    # almost the same vector), so the k nearest examples are not decided by rounding
    return python, Components().get("convnext"), {"random_weights": True}


@pytest.mark.ml
@pytest.mark.parametrize(("head", "views"), [("prototype", 1), ("ridge", 1), ("knn", 1), ("ridge", 4)])
def test_the_onnx_export_of_a_memory_version_answers_like_the_app(
    real_worker, head, views, tmp_path, make_image
):
    onnxruntime = pytest.importorskip("onnxruntime")
    images = [
        {"id": f"i{n}", "path": str(make_image(tmp_path / "img" / f"{n}.jpg", seed=n, size=(90, 70)))}
        for n in range(6)
    ]
    ids, vectors = vectors_of(*run(real_worker, tmp_path, images, views=views))
    model = fit(vectors, ["a", "a", "a", "b", "b", "b"], head)
    np.savez(tmp_path / "head.npz", **head_arrays(model))
    head_file = {"head": str(tmp_path / "head.npz")}
    folder, lines = run(real_worker, tmp_path, [], op="export", inputs=head_file, views=views)
    result = lines[-1]["result"]
    assert result["classes"] == ["a", "b"] and result["check"] == "passed"
    component = real_worker[1]
    preprocessing = component.preprocessing
    batch = np.stack(
        [
            _embedding.prepare(
                item["path"], preprocessing["size"], preprocessing["mean"], preprocessing["std"], "bicubic"
            )
            for item in images
        ]
    )
    session = onnxruntime.InferenceSession(
        str(folder / "out" / "model.onnx"), providers=["CPUExecutionProvider"]
    )
    scores, distance = session.run(["scores", "distance"], {"image": batch})
    expected = model.predict(vectors)  # what the app answers from the cached embeddings
    assert ids == [item["id"] for item in images]
    assert np.allclose(scores, expected.scores, atol=1e-3)
    assert np.allclose(distance, expected.distance, atol=1e-3)
    assert list(np.argmax(scores, axis=1)) == list(expected.top)


@pytest.mark.gpu
@pytest.mark.parametrize("component", ["convnext", "dinov2"])
def test_on_a_gpu_the_vectors_are_those_of_the_cpu(cuda_python, component, tmp_path, four_images):
    if not has_torch(cuda_python):
        pytest.skip("the ML Python has no torch or timm")
    worker = cuda_python, Components().get(component), {"random_weights": True}
    on_cpu = vectors_of(*run(worker, tmp_path, four_images))
    folder, lines = run(worker, tmp_path, four_images, device="cuda:0")
    on_gpu = vectors_of(folder, lines)
    assert lines[-1]["result"]["device"] == "cuda:0" and lines[-1]["result"]["embedded"] == 4
    assert on_gpu[0] == on_cpu[0] == ["i0", "i1", "i2", "i3"]
    assert on_gpu[1].dtype == np.float32 and on_gpu[1].shape == on_cpu[1].shape
    assert np.allclose(np.linalg.norm(on_gpu[1], axis=1), 1.0, atol=1e-4)
    assert np.min(np.sum(on_gpu[1] * on_cpu[1], axis=1)) > 0.999  # the same direction, within TF32 rounding
