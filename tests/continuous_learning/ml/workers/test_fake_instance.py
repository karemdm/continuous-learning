import importlib.util
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.core.runner import RUN_SCRIPT
from continuous_learning.ml.segmentation.mask_predictions import read_instances, suppress_masks
from continuous_learning.ml.workers._protocol import Session

WORKERS = Path(RUN_SCRIPT).parent


def load_worker(name):
    """Import a worker the way run.py does: its neighbours are on the path."""
    sys.path.insert(0, str(WORKERS))
    try:
        spec = importlib.util.spec_from_file_location(f"{name}_under_test", WORKERS / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(WORKERS))
    return module


worker = load_worker("fake_instance")
Family, image_masks, overlap, rectangle, write_instances = (
    worker.Family,
    worker.image_masks,
    worker.overlap,
    worker.rectangle,
    worker.write_instances,
)
runs = load_worker("_instances").runs
MODEL = {"a": {"bbox": [0.25, 0.25, 0.5, 0.5], "n": 3}}


def test_fake_instance_passes_the_segmentation_contract(mask_contract, tmp_path, monkeypatch):
    mask_contract.check_family("fake-instance", tmp_path, monkeypatch)


def test_the_manifest_declares_a_segmentation_family_of_separate_objects():
    family = Families().get("fake-instance")
    assert (family.functionality, family.produces) == ("segmentation", ("instance_masks",))
    assert family.needs["data"] == ["masks"] and family.needs["rasterise"] is True
    assert family.provides_scores is False


def test_a_box_is_painted_with_at_least_one_pixel_inside_the_image():
    mask = rectangle([0.25, 0.5, 0.5, 0.5], (8, 4))
    assert mask.shape == (4, 8) and int(mask.sum()) == 8
    assert rectangle([1.0, 1.0, 0.0, 0.0], (8, 4)).sum() == 1
    assert overlap(mask, mask) == 1.0
    assert overlap(mask, ~mask) == 0.0
    empty = np.zeros((4, 8), dtype=bool)
    assert overlap(empty, empty) == 0.0


def test_runs_are_column_major_and_add_up_to_the_pixels():
    mask = np.zeros((2, 3), dtype=bool)
    mask[0, 0] = True
    assert runs(mask) == [0, 1, 5]
    mask[1, 2] = True
    assert sum(runs(mask)) == 6 and runs(mask)[0] == 0


def test_masks_depend_on_the_bytes_and_the_seed_and_have_a_near_copy_the_nms_removes():
    first = image_masks(b"x", (40, 30), MODEL, 0, 1)
    assert len(first) == 2 and first[1][2] < first[0][2]
    assert image_masks(b"x", (40, 30), MODEL, 0, 1)[0][2] == first[0][2]
    assert image_masks(b"y", (40, 30), MODEL, 0, 1)[0][2] != first[0][2]
    assert image_masks(b"x", (40, 30), MODEL, 1, 1)[0][2] != first[0][2]
    assert overlap(first[0][1], first[1][1]) > 0.5


def test_scoring_by_fit_gives_the_best_score_to_the_mask_that_overlaps_the_mean_box_most(tmp_path):
    mean = rectangle([0.25, 0.25, 0.5, 0.5], (40, 30))
    found = [
        item for number in range(30) for item in image_masks(bytes([number]), (40, 30), MODEL, 0, 1, True)
    ]
    best = max(found, key=lambda item: item[2])
    worst = min(found, key=lambda item: item[2])
    assert overlap(best[1], mean) > overlap(worst[1], mean)
    write_instances(tmp_path / "a.npz", (40, 30), found[:4])
    read = read_instances(tmp_path / "a.npz", {"a"}, (40, 30))
    assert len(read) == 4 and len(suppress_masks(read, 0.5)) < 4


def test_self_check_stops_when_cancelled():
    live = Session("j1", io.StringIO())
    live.request_cancel()
    assert Family({}).self_check(live) == {"ok": False, "steps": 0, "checks": []}


def test_the_worker_runs_through_the_single_entry_point(tmp_path):
    Image.fromarray(np.zeros((12, 16, 3), dtype=np.uint8)).save(tmp_path / "a.png")
    weights = tmp_path / "fake.json"
    weights.write_text(json.dumps({"classes": MODEL}), encoding="utf-8")
    spec = {
        "protocol": 1,
        "job": "j1",
        "op": "predict",
        "family": "fake-instance",
        "family_version": 1,
        "worker": str(Families().get("fake-instance").worker),
        "params": {},
        "inputs": {
            "classes": ["a"],
            "weights": str(weights),
            "predict": [{"id": "a", "path": str(tmp_path / "a.png")}],
        },
        "out_dir": str(tmp_path / "out"),
    }
    (tmp_path / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    done = subprocess.run(
        [sys.executable, str(RUN_SCRIPT), str(tmp_path / "spec.json")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    last = json.loads(done.stdout.splitlines()[-1])
    assert last["type"] == "done" and last["result"]["predicted"] == 1
    assert read_instances(tmp_path / "out" / "instances" / "a.npz", {"a"}, (16, 12))
