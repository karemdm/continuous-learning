"""The contract of the ``sam21`` worker through ``run.py``: the fake network always; the real SAM 2.1 (random
weights, and the real smallest weights downloaded into a temporary home) when the ML Python has ``sam2``."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from tests.continuous_learning.ml.workers.conftest import has_modules, load_worker, ml_python

from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.catalog.weights import ensure_weights
from continuous_learning.ml.core.runner import RUN_SCRIPT
from continuous_learning.ml.segmentation.sam_cache import SamCache

FAKE = {"fake": True}

sam = load_worker("sam")


def has_sam2(python):
    return has_modules(python, "torch, sam2")


def write_spec(tmp_path, op, inputs, test, weights=None, params=None, cancel=False):
    component = Components().get("sam21")
    folder = tmp_path / f"run-{len(list(tmp_path.glob('run-*')))}"
    folder.mkdir()
    spec = {
        "protocol": 1,
        "job": "j1",
        "op": op,
        "family": "sam21",
        "family_version": component.version,
        "worker": str(component.worker),
        "device": "cpu",
        "threads": 2,
        "seed": 0,
        "params": params or {},
        "component": {
            "id": "sam21",
            "model": component.variant("tiny").model,
            "size": 1024,
            "weights": weights,
        },
        "inputs": inputs,
        "out_dir": str(folder / "out"),
        "test": test,
        "cancel_file": str(folder / "cancel"),
    }
    if cancel:
        (folder / "cancel").touch()
    path = folder / "spec.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    return path


def execute(path, python=None):
    return subprocess.run(
        [python or sys.executable, "-u", str(RUN_SCRIPT), str(path)],
        capture_output=True,
        text=True,
        cwd=path.parent,
        timeout=1800,
        check=False,
    )


def start(tmp_path, op, inputs, test, python=None, **options):
    done = execute(write_spec(tmp_path, op, inputs, test, **options), python)
    assert done.returncode == 0, done.stderr[-2000:]
    lines = [line for line in map(json.loads, done.stdout.splitlines()) if line["type"] != "heartbeat"]
    return lines[-1]["result"], lines


@pytest.fixture
def picture(tmp_path):
    """A 60 x 40 picture: a dark left half and a bright right half."""
    pixels = np.zeros((40, 60, 3), dtype=np.uint8)
    pixels[:, 30:] = 230
    pixels[:, :30] = 20
    path = tmp_path / "pic.png"
    Image.fromarray(pixels).save(path)
    return path


def encode_inputs(tmp_path, picture, name="e"):
    return {"images": [{"id": "pic", "path": str(picture), "out": str(tmp_path / "cache" / f"{name}.npz")}]}


def encoded(tmp_path, picture):
    start(tmp_path, "encode", encode_inputs(tmp_path, picture), FAKE)
    return tmp_path / "cache" / "e.npz"


def test_encode_writes_one_embedding_file_per_image_in_the_asked_precision(tmp_path, picture):
    result, lines = start(tmp_path, "encode", encode_inputs(tmp_path, picture), FAKE)
    assert (result["encoded"], result["skipped"], result["precision"]) == (1, [], "f16")
    target = tmp_path / "cache" / "e.npz"
    assert result["bytes"] == target.stat().st_size and not list(target.parent.glob("*.part"))
    with np.load(target) as stored:
        assert stored["image_embed"].dtype == np.float16 and stored["orig_hw"].tolist() == [40, 60]
    arrays, hw = sam._sam_adapters.read_embedding(target)
    assert hw == (40, 60) and arrays["image_embed"].dtype == np.float32
    assert any(line["type"] == "progress" and line["phase"] == "encode" for line in lines)
    full, _ = start(
        tmp_path, "encode", encode_inputs(tmp_path, picture, "f"), FAKE, params={"precision": "f32"}
    )
    with np.load(tmp_path / "cache" / "f.npz") as stored:
        assert stored["image_embed"].dtype == np.float32 and full["precision"] == "f32"


def test_encode_skips_an_unreadable_image_and_stops_on_cancel(tmp_path, picture):
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    inputs = {"images": [{"id": "bad", "path": str(bad), "out": str(tmp_path / "c" / "bad.npz")}]}
    inputs["images"] += encode_inputs(tmp_path, picture)["images"]
    result, lines = start(tmp_path, "encode", inputs, FAKE)
    assert (result["encoded"], result["skipped"]) == (1, ["bad"])
    assert any(line["type"] == "warning" and line["code"] == "bad_image" for line in lines)
    stopped, _ = start(tmp_path, "encode", encode_inputs(tmp_path, picture, "g"), FAKE, cancel=True)
    assert stopped["encoded"] == 0 and stopped["cancelled"] is True


def test_decode_reads_the_cached_embedding_and_writes_masks(tmp_path, picture):
    embedding = encoded(tmp_path, picture)
    item = {
        "embedding": str(embedding),
        "out_dir": str(tmp_path / "masks"),
        "prompt": {"points": [[10, 20, 1]]},
    }
    result, _ = start(tmp_path, "decode", {"items": [item]}, FAKE)
    names = result["items"][0]["masks"]
    assert names == ["mask-0.png", "mask-1.png", "mask-2.png"] and len(result["items"][0]["iou"]) == 3
    mask = np.asarray(Image.open(tmp_path / "masks" / names[0]))
    assert mask.shape == (40, 60) and set(np.unique(mask)) <= {0, 255}
    assert mask[:, :25].all() and not mask[:, 35:].any()  # the dark half, not the bright one
    one, _ = start(tmp_path, "decode", {"items": [item]}, FAKE, params={"multimask": False})
    assert one["items"][0]["masks"] == ["mask-0.png"]
    boxed = {**item, "prompt": {"box": [0, 0, 30, 10]}, "out_dir": str(tmp_path / "boxed")}
    start(tmp_path, "decode", {"items": [boxed]}, FAKE)
    assert not np.asarray(Image.open(tmp_path / "boxed" / "mask-0.png"))[10:].any()


def test_masks_gives_each_region_once_and_the_same_masks_twice(tmp_path, picture):
    embedding = encoded(tmp_path, picture)
    runs = []
    for name in ("a", "b"):
        item = {"embedding": str(embedding), "out": str(tmp_path / f"{name}.npz")}
        result, _ = start(tmp_path, "masks", {"items": [item]}, FAKE, params={"points_per_side": 8})
        runs.append(result)
    assert runs[0]["items"] == runs[1]["items"] and runs[0]["items"][0]["count"] >= 2
    with np.load(tmp_path / "a.npz") as first, np.load(tmp_path / "b.npz") as second:
        assert first["masks"].shape[1:] == (40, 60) and first["masks"].shape[0] >= 2
        assert all(np.array_equal(first[name], second[name]) for name in first.files)


def test_a_prompt_without_point_or_box_ends_with_an_error_line(tmp_path, picture):
    embedding = encoded(tmp_path, picture)
    item = {"embedding": str(embedding), "out_dir": str(tmp_path / "m"), "prompt": {}}
    done = execute(write_spec(tmp_path, "decode", {"items": [item]}, FAKE))
    assert done.returncode == 1 and '"code":"worker_error"' in done.stdout


def test_self_check_passes_on_the_fake_network(tmp_path):
    result, _ = start(tmp_path, "self_check", {}, FAKE)
    assert result["ok"] is True and result["checks"] == ["shape", "determinism", "decode"]


def test_the_mobilesam_worker_keeps_the_contract_on_the_fake_network(tmp_path, picture):
    spec = write_spec(tmp_path, "self_check", {}, FAKE)
    data = json.loads(spec.read_text(encoding="utf-8"))
    data["component"] = {"id": "mobilesam", "model": "vit_t", "size": 1024, "weights": None}
    spec.write_text(json.dumps(data), encoding="utf-8")
    done = execute(spec)
    assert done.returncode == 0, done.stderr[-2000:]
    assert json.loads(done.stdout.splitlines()[-1])["result"]["ok"] is True


@pytest.mark.ml
def test_the_real_network_with_random_weights_keeps_the_contract(tmp_path, picture):
    python = ml_python()
    if not has_sam2(python):
        pytest.skip("the ML Python has no torch and sam2 (the sam extra)")
    test = {"random_weights": True}
    start(tmp_path, "encode", encode_inputs(tmp_path, picture), test, python)
    embedding = tmp_path / "cache" / "e.npz"
    arrays, hw = sam._sam_adapters.read_embedding(embedding)
    assert arrays["image_embed"].shape == (1, 256, 64, 64) and hw == (40, 60)
    item = {"embedding": str(embedding), "out_dir": str(tmp_path / "m"), "prompt": {"points": [[10, 20, 1]]}}
    result, _ = start(tmp_path, "decode", {"items": [item]}, test, python)
    assert len(result["items"][0]["masks"]) == 3


@pytest.mark.ml
@pytest.mark.slow
@pytest.mark.network
def test_the_real_smallest_weights_download_with_consent_and_segment(tmp_path, picture):
    python = ml_python()
    if not has_sam2(python):
        pytest.skip("the ML Python has no torch and sam2 (the sam extra)")
    component = Components().get("sam21")
    variant = component.variant("tiny")
    # a kept folder (CL_TEST_WEIGHTS_HOME, cached by CI) downloads the weights once; otherwise a new one
    home = Path(os.environ.get("CL_TEST_WEIGHTS_HOME") or tmp_path / "home")
    weights = ensure_weights(home, component, variant, True, lambda *_: None, lambda: False)
    assert weights is not None and weights.stat().st_size == variant.weights.bytes
    cache = SamCache(tmp_path / "home", "sam21", "tiny")
    inputs = {"images": [{"id": "pic", "path": str(picture), "out": str(cache.path_of("pic"))}]}
    result, _ = start(tmp_path, "encode", inputs, {}, python, weights=str(weights))
    assert result["encoded"] == 1 and cache.has("pic")
    item = {
        "embedding": str(cache.path_of("pic")),
        "out_dir": str(tmp_path / "m"),
        "prompt": {"points": [[10, 20, 1]]},
    }
    decoded, _ = start(tmp_path, "decode", {"items": [item]}, {}, python, weights=str(weights))
    mask = np.asarray(Image.open(tmp_path / "m" / decoded["items"][0]["masks"][0]))
    assert mask.shape == (40, 60) and mask[20, 10] == 255


def test_serve_answers_each_request_on_one_reply_line_until_stop(tmp_path, picture):
    embedding = encoded(tmp_path, picture)
    path = write_spec(tmp_path, "serve", {}, FAKE)
    requests = [
        {
            "request": 1,
            "op": "decode",
            "embedding": str(embedding),
            "out_dir": str(tmp_path / "r1"),
            "prompt": {"points": [[10, 20, 1]]},
            "multimask": True,
        },
        {},
        {
            "request": 2,
            "op": "decode",
            "embedding": str(embedding),
            "out_dir": str(tmp_path / "r2"),
            "prompt": {"points": [[10, 20, 1], [50, 20, 0]]},
            "multimask": False,
        },
        {
            "request": 3,
            "op": "decode",
            "embedding": str(embedding),
            "out_dir": str(tmp_path / "r3"),
            "prompt": {},
        },
        {
            "request": 4,
            "op": "decode",
            "embedding": str(tmp_path / "none.npz"),
            "out_dir": str(tmp_path / "r4"),
            "prompt": {"points": [[1, 1, 1]]},
        },
        {"request": 5, "op": "masks"},
        {"op": "stop"},
        {"request": 6, "op": "decode"},
    ]
    stdin = "\n".join("" if not item else json.dumps(item) for item in requests) + "\n"
    done = subprocess.run(
        [sys.executable, "-u", str(RUN_SCRIPT), str(path)],
        input=stdin,
        capture_output=True,
        text=True,
        cwd=path.parent,
        timeout=600,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    lines = [line for line in map(json.loads, done.stdout.splitlines()) if line["type"] != "heartbeat"]
    assert lines[0]["type"] == "hello" and lines[1]["type"] == "progress" and lines[-1]["type"] == "done"
    replies = {line["request"]: line["result"] for line in lines if line["type"] == "reply"}
    assert sorted(replies) == [1, 2, 3, 4, 5]  # nothing after stop
    assert replies[1]["masks"] == ["mask-0.png", "mask-1.png", "mask-2.png"] and len(replies[1]["iou"]) == 3
    assert replies[2]["masks"] == ["mask-0.png"] and (tmp_path / "r2" / "mask-0.png").is_file()
    assert replies[3]["error"] == "bad_prompt" and replies[4]["error"] == "embedding_unreadable"
    assert replies[5]["error"] == "unknown_op" and lines[-1]["result"]["served"] == 5


def test_the_warm_worker_encodes_one_image_per_request_in_the_asked_precision(tmp_path, picture):
    family = sam.Family({"test": FAKE, "params": {}})
    family.load()
    target = tmp_path / "cache" / "w.npz"
    found = family.answer({"op": "encode", "path": str(picture), "out": str(target), "precision": "f32"})
    assert found["bytes"] == target.stat().st_size and found["seconds"] >= 0
    with np.load(target) as stored:
        assert stored["image_embed"].dtype == np.float32
    broken = family.answer({"op": "encode", "path": str(tmp_path / "none.png"), "out": str(target)})
    assert broken["error"] == "bad_image"


def test_the_warm_worker_reads_an_embedding_once_while_it_is_unchanged(tmp_path, picture):
    embedding = encoded(tmp_path, picture)
    family = sam.Family({"test": FAKE, "params": {}})
    first = family.embedding(str(embedding))
    assert family.embedding(str(embedding)) is first
    for name in ("a", "b"):
        start(tmp_path, "encode", encode_inputs(tmp_path, picture, name), FAKE)
        family.embedding(str(tmp_path / "cache" / f"{name}.npz"))
    assert len(family.embeddings) == sam.KEPT_EMBEDDINGS and family.embedding(str(embedding)) is not first


def test_clicks_counts_the_clicks_to_the_target_on_a_reference_mask(tmp_path, picture):
    embedding = encoded(tmp_path, picture)
    reference = np.zeros((40, 60), dtype=np.uint8)
    reference[:, :30] = 255  # the dark half: the fake network finds it with one click
    Image.fromarray(reference).save(tmp_path / "ref.png")
    Image.fromarray(np.zeros((40, 60), dtype=np.uint8)).save(tmp_path / "empty.png")
    items = [
        {"embedding": str(embedding), "mask": str(tmp_path / "ref.png")},
        {"embedding": str(embedding), "mask": str(tmp_path / "empty.png")},
    ]
    result, lines = start(tmp_path, "clicks", {"items": items}, FAKE, params={"target": 0.8, "max_clicks": 3})
    assert len(result["items"]) == 1  # an empty reference is left out
    assert result["items"][0]["clicks"] == 1 and result["items"][0]["iou"] >= 0.8
    assert result["decodes"] == 1 and result["decode_seconds"] >= 0
    missed, _ = start(
        tmp_path, "clicks", {"items": items[:1]}, FAKE, params={"target": 0.99, "max_clicks": 2}
    )
    assert missed["items"][0]["clicks"] is None and missed["decodes"] == 2
    assert any(line["type"] == "progress" and line["phase"] == "clicks" for line in lines)


def test_propagate_follows_a_box_through_run_py(tmp_path, picture):
    inputs = {
        "frames": [{"id": f"i{n}", "path": str(picture)} for n in range(3)],
        "prompt": {"box": [2, 2, 20, 20]},
    }
    result, lines = start(tmp_path, "propagate", inputs, FAKE)
    assert [item["id"] for item in result["frames"]] == ["i1", "i2"] and result["lost"] is False
    assert any(line["type"] == "progress" and line["phase"] == "propagate" for line in lines)


@pytest.mark.skipif(not has_sam2(ml_python()), reason="the ML Python has no torch and sam2")
def test_propagate_runs_the_real_video_predictor(tmp_path, picture):
    inputs = {
        "frames": [{"id": f"i{n}", "path": str(picture)} for n in range(3)],
        "prompt": {"box": [2, 2, 28, 30]},
    }
    result, _lines = start(tmp_path, "propagate", inputs, {"random_weights": True}, python=ml_python())
    assert result["total"] == 2 and result["cancelled"] is False
    assert len(result["frames"]) <= 2
