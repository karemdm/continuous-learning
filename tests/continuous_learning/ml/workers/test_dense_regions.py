"""The worker of ``sem-memory-dense`` in-process: DINOv2 ViT-S/14 with random weights (nothing is downloaded)
at 56 px, so a patch grid of 4 x 4. Marked ``ml``: skipped when the Python of the tests lacks torch or timm.
"""

import importlib.util
import io
import os
import shutil
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.core.runner import RUN_SCRIPT
from continuous_learning.ml.segmentation.mask_predictions import read_regions
from continuous_learning.ml.workers._protocol import Session

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
pytestmark = pytest.mark.ml

WORKERS = Path(RUN_SCRIPT).parent
TEST = {"test": {"random_weights": True}}
SMALL = {"resolution": 56}
OLD = 1_000_000_000  # a modification time no file written by the test has


def load_worker():
    """Import the worker the way run.py does: its neighbours are on the path."""
    sys.path.insert(0, str(WORKERS))
    try:
        spec = importlib.util.spec_from_file_location(
            "dense_regions_under_test", WORKERS / "dense_regions.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(WORKERS))
    return module


worker = load_worker()


def picture(path, value):
    pixels = np.random.default_rng(value).integers(0, 255, (28, 42, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(path)
    return str(path)


def mask(path, left):
    pixels = np.zeros((28, 42), dtype=bool)
    pixels[:, left : left + 14] = True
    Image.fromarray(pixels).save(path)
    return str(path)


def dataset(tmp_path, count=3):
    lines = []
    for number in range(count):
        lines.append(
            {
                "image_id": f"i{number}",
                "path": picture(tmp_path / f"i{number}.png", number),
                "w": 42,
                "h": 28,
                "objects": [
                    {"kind": "mask", "class": "a", "png": mask(tmp_path / f"m{number}.png", number * 7)}
                ],
                "absent": [],
                "complete": True,
            }
        )
    view = tmp_path / "dataset.jsonl"
    view.write_text("\n".join(__import__("json").dumps(line) for line in lines), encoding="utf-8")
    return view, [{"id": line["image_id"], "path": line["path"]} for line in lines]


def spec(tmp_path, params=None, **inputs):
    return {
        **TEST,
        "seed": 3,
        "device": "cpu",
        "params": {**SMALL, **(params or {})},
        "out_dir": str(tmp_path / "out"),
        "inputs": {"classes": ["a"], **inputs},
    }


def test_sem_memory_dense_passes_the_segmentation_contract(mask_contract, tmp_path, monkeypatch):
    mask_contract.check_family("sem-memory-dense", tmp_path, monkeypatch, params=SMALL, extra=TEST)


def test_the_mlp_head_fits_and_predicts_probabilities(tmp_path):
    view, items = dataset(tmp_path)
    found = worker.Family(spec(tmp_path, {"head": "mlp"}, dataset=str(view), predict=items[:1])).fit(
        Session("j1", io.StringIO())
    )
    assert found["trained"] is True and found["patches"] > 0 and set(found["thresholds"]) == {"a"}
    probs = read_regions(tmp_path / "out" / "regions" / "i0.npz", ["a"]).probs
    assert probs.shape == (1, 4, 4) and 0.0 <= float(probs.min()) and float(probs.max()) <= 1.0
    assert not (tmp_path / "out" / "support.regions").exists()  # a fitted head scores no support image


def test_the_manifest_declares_regions_with_real_scores_and_a_head():
    family = Families().get("sem-memory-dense")
    assert (family.functionality, family.produces, family.artefact) == (
        "segmentation",
        ("region_probs",),
        "head",
    )
    assert family.provides_scores is True and family.approach == "memory"
    assert family.operations["export"]["lane"] == "cpu"


def random_head(kind, dim, rng):
    """A head with random layers and a threshold on each side of 0.5, so the remap uses both of its lines."""
    count = 4  # the background and three classes
    shapes = [(dim, count), (count,)] if kind == "logistic" else [(dim, 16), (16,), (16, count), (count,)]
    return worker._dense_head.Head(
        rng.normal(0.0, 1.0, dim).astype(np.float32),
        rng.uniform(0.5, 2.0, dim).astype(np.float32),
        tuple(rng.normal(0.0, 1.0, shape).astype(np.float32) for shape in shapes),
        np.array([0.15, 0.5, 0.8], np.float32),
    )


def run_onnx(path, name, array):
    onnxruntime = pytest.importorskip("onnxruntime")
    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return np.asarray(session.run(["probs"], {name: array})[0])


@pytest.mark.parametrize("kind", ["logistic", "mlp"])
def test_the_onnx_graph_of_the_head_gives_the_probabilities_of_the_worker(kind, tmp_path):
    """The contract of the export: the graph of the head is the NumPy head of the worker, to rounding."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    rng = np.random.default_rng(5)
    head, grid = random_head(kind, 24, rng), (3, 5)
    tokens = rng.normal(0.0, 3.0, (2, grid[0] * grid[1], 24)).astype(np.float32)
    target = tmp_path / "head.onnx"
    torch.onnx.export(
        worker.RegionHead(head, grid).eval(),
        (torch.from_numpy(tokens),),
        str(target),
        input_names=["tokens"],
        output_names=["probs"],
        dynamic_axes={"tokens": {0: "batch"}, "probs": {0: "batch"}},
        opset_version=worker.ONNX_OPSET,
        dynamo=False,
    )
    exported = run_onnx(target, "tokens", tokens)
    rounded = tokens.astype(np.float16).astype(np.float32)  # the worker keeps the tokens in half precision
    family = worker.Family(spec(tmp_path))
    expected = np.stack([family.planes(head, item.reshape(grid[0], grid[1], -1)) for item in rounded])
    assert exported.shape == (2, 3, 3, 5) and exported.dtype == np.float32
    assert float(np.max(np.abs(exported - expected))) <= 1e-5
    assert (expected < 0.5).any() and (expected > 0.5).any()


@pytest.mark.parametrize("kind", ["logistic", "mlp"])
def test_the_export_writes_one_graph_that_answers_like_the_predictions(kind, tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    view, items = dataset(tmp_path)
    worker.Family(spec(tmp_path, {"head": kind}, dataset=str(view), predict=items)).fit(
        Session("j1", io.StringIO())
    )
    head_file = tmp_path / "out" / "weights" / "head.npz"
    exporting = worker.Family(spec(tmp_path / "e", {"resolution": 448}, weights=str(head_file)))
    result = exporting.export(Session("j1", io.StringIO()))
    assert (result["classes"], result["size"], result["grid"], result["opset"]) == (["a"], 56, [4, 4], 17)
    assert result["check"] == "passed" and result["max_difference"] <= worker.ONNX_TOLERANCE
    pictures = [Image.open(item["path"]).convert("RGB") for item in items]
    batch = np.stack(
        [
            worker._embedding.preprocess(image, 56, exporting.mean, exporting.std, "bicubic")
            for image in pictures
        ]
    )
    exported = run_onnx(tmp_path / "e" / "out" / "model.onnx", "image", batch)
    head = exporting.read_head()
    expected = np.stack([exporting.planes(head, exporting.encode(image)) for image in pictures])
    assert exported.shape == (3, 1, 4, 4)
    assert float(np.max(np.abs(exported - expected))) <= worker.ONNX_TOLERANCE
    for item, planes in zip(items, exported, strict=True):  # the files the application reads
        written = read_regions(tmp_path / "out" / "regions" / f"{item['id']}.npz", ["a"]).probs
        assert float(np.max(np.abs(planes - written.astype(np.float32)))) <= worker.ONNX_TOLERANCE


def test_a_second_fit_reads_every_image_from_the_cache_and_gives_the_same_files(tmp_path):
    view, items = dataset(tmp_path)
    cache = tmp_path / "cache"
    results = []
    for run in ("one", "two"):
        live = Session("j1", io.StringIO())
        found = worker.Family(spec(tmp_path / run, dataset=str(view), predict=items, cache=str(cache))).fit(
            live
        )
        results.append((found, read_regions(tmp_path / run / "out" / "regions" / "i0.npz", ["a"]).probs))
    assert results[0][0]["cache_hits"] == len(items) and results[1][0]["cache_hits"] == 2 * len(items)
    assert np.array_equal(results[0][1], results[1][1])
    assert sorted(path.name for path in cache.iterdir()) == ["i0.npz", "i1.npz", "i2.npz"]


def test_refined_edges_give_a_grid_four_times_finer(tmp_path):
    view, items = dataset(tmp_path)
    worker.Family(spec(tmp_path, {"refine_edges": True}, dataset=str(view), predict=items[:1])).fit(
        Session("j1", io.StringIO())
    )
    assert read_regions(tmp_path / "out" / "regions" / "i0.npz", ["a"]).probs.shape == (1, 16, 16)


def test_predict_reads_the_classes_and_the_size_from_the_head(tmp_path):
    view, items = dataset(tmp_path)
    worker.Family(spec(tmp_path, dataset=str(view), predict=[])).fit(Session("j1", io.StringIO()))
    head = tmp_path / "out" / "weights" / "head.npz"
    other = {**spec(tmp_path / "p", {"resolution": 448}, weights=str(head), predict=items[:1])}
    other["inputs"]["classes"] = []
    result = worker.Family(other).predict(Session("j1", io.StringIO()))
    assert result["predicted"] == 1
    assert read_regions(tmp_path / "p" / "out" / "regions" / "i0.npz", ["a"]).probs.shape == (1, 4, 4)


def test_a_support_without_any_labelled_patch_is_refused(tmp_path):
    view, items = dataset(tmp_path)
    with pytest.raises(ValueError, match="no patch"):
        worker.Family(spec(tmp_path, {"patch_label_threshold": 1.5}, dataset=str(view), predict=[])).fit(
            Session("j1", io.StringIO())
        )


def test_a_broken_cache_file_is_encoded_again(tmp_path):
    view, items = dataset(tmp_path, 1)
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "i0.npz").write_bytes(b"broken")
    found = worker.Family(spec(tmp_path, dataset=str(view), predict=[], cache=str(cache))).fit(
        Session("j1", io.StringIO())
    )
    assert found["cache_hits"] == 0
    with np.load(cache / "i0.npz") as stored:
        assert stored["tokens"].dtype == np.float16 and stored["tokens"].shape[:2] == (4, 4)


def test_self_check_needs_the_weights_file_without_random_weights():
    with pytest.raises(FileNotFoundError):
        worker.Family({"params": {}}).self_check(Session("j1", io.StringIO()))


def test_a_fit_on_cached_images_never_builds_the_network(tmp_path, monkeypatch):
    view, items = dataset(tmp_path)
    cache = tmp_path / "cache"
    worker.Family(spec(tmp_path / "one", dataset=str(view), predict=items, cache=str(cache))).fit(
        Session("j1", io.StringIO())
    )
    again = worker.Family(spec(tmp_path / "two", dataset=str(view), predict=items, cache=str(cache)))
    monkeypatch.setattr(again, "load", lambda: pytest.fail("the network was built"))
    assert again.fit(Session("j1", io.StringIO()))["trained"] is True


def record_open(opened, open_image, item, *args, **options):
    opened.append(item["id"])
    return open_image(item, *args, **options)


def test_a_prediction_that_resumes_opens_only_the_images_without_a_whole_file(tmp_path, monkeypatch):
    view, items = dataset(tmp_path)
    worker.Family(spec(tmp_path / "one", dataset=str(view), predict=items)).fit(Session("j1", io.StringIO()))
    regions = tmp_path / "two" / "out" / "regions"
    regions.mkdir(parents=True)
    shutil.copy(tmp_path / "one" / "out" / "regions" / "i0.npz", regions / "i0.npz")  # done before the stop
    os.utime(regions / "i0.npz", (OLD, OLD))
    (regions / "i1.npz").write_bytes(b"cut")  # being written when the app stopped
    again = worker.Family(
        spec(tmp_path / "two", weights=str(tmp_path / "one" / "out" / "weights" / "head.npz"), predict=items)
    )
    opened, open_image = [], worker._region_files.open_image
    monkeypatch.setattr(worker._region_files, "open_image", partial(record_open, opened, open_image))
    assert again.predict(Session("j1", io.StringIO()))["predicted"] == len(items)
    assert opened == ["i1", "i2"] and (regions / "i0.npz").stat().st_mtime == OLD
    for item in items:
        mine = read_regions(regions / f"{item['id']}.npz", ["a"]).probs
        theirs = read_regions(tmp_path / "one" / "out" / "regions" / f"{item['id']}.npz", ["a"]).probs
        assert np.array_equal(mine, theirs)  # as if predicted in one go
