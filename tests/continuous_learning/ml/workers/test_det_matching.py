"""The worker of ``det-matching-ntt`` with the fake networks (NumPy only), and with the real networks built
with random weights when the ML packages are installed (marked ``ml``)."""

import importlib.util
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from continuous_learning.ml.families import Families
from continuous_learning.ml.runner import RUN_SCRIPT
from continuous_learning.ml.workers._protocol import Session

WORKERS = Path(RUN_SCRIPT).parent
FAKE = {"test": {"fake": True}}
FAST = {"points_per_side": 8}


def load_worker():
    """Import the worker the way run.py does: its neighbours are on the path."""
    sys.path.insert(0, str(WORKERS))
    try:
        spec = importlib.util.spec_from_file_location("det_matching_under_test", WORKERS / "det_matching.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(WORKERS))
    return module


worker = load_worker()


def picture(path: Path, shade: int, square: tuple[int, int, int, int]) -> dict:
    """A grey picture with a bright square, as ``{id, path}``."""
    pixels = np.full((48, 64, 3), shade, dtype=np.uint8)
    x0, y0, x1, y1 = square
    pixels[y0:y1, x0:x1] = (250, 40, 40)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(path)
    return {"id": path.stem.rjust(16, "0"), "path": str(path)}


def spec_of(folder: Path, **inputs) -> dict:
    support = [picture(folder / "s" / f"{n}.png", 60 + n, (8 + n, 8, 32 + n, 32)) for n in range(3)]
    lines = [
        {
            "image_id": item["id"],
            "path": item["path"],
            "w": 64,
            "h": 48,
            "objects": [{"kind": "box", "class": "c001", "bbox": [(8 + n) / 64, 8 / 48, 24 / 64, 24 / 48]}],
            "absent": [],
            "complete": True,
        }
        for n, item in enumerate(support)
    ]
    (folder / "dataset.jsonl").write_text("\n".join(json.dumps(line) for line in lines), encoding="utf-8")
    return {
        **FAKE,
        "seed": 3,
        "params": FAST,
        "out_dir": str(folder / "out"),
        "inputs": {"classes": ["c001"], "dataset": str(folder / "dataset.jsonl"), **inputs},
    }


def test_det_matching_passes_the_detection_contract(detection_contract, tmp_path, monkeypatch):
    detection_contract.check_family("det-matching-ntt", tmp_path, monkeypatch, extra=FAKE, params=FAST)


def test_the_manifest_declares_a_matching_family_with_two_components():
    family = Families().get("det-matching-ntt")
    assert (family.functionality, family.approach, family.artefact) == ("detection", "matching", "references")
    assert family.components == ("sam21", "dinov2") and family.devices["cpu"] == "batch"
    assert all(len(variant["component_variants"]) == 2 for variant in family.variants)


def test_fit_writes_references_tunes_on_the_support_and_finds_the_square(tmp_path):
    targets = [picture(tmp_path / "t" / "9.png", 70, (20, 10, 44, 34))]
    spec = spec_of(tmp_path, predict=targets, validation=[], cache=str(tmp_path / "cache"))
    spec["inputs"]["sam_cache"] = str(tmp_path / "sam")
    result = worker.Family(spec).fit(Session("j1", io.StringIO()))
    assert (
        result["trained"]
        and result["exemplars"] == 3
        and set(result["tuned"])
        == {
            "score_threshold",
            "nms_iou",
            "f1",
        }
    )
    description = json.loads((tmp_path / "out" / worker.REFERENCES_JSON).read_text(encoding="utf-8"))
    assert description["exemplars"] == {"c001": 3} and description["tuned"] == result["tuned"]
    line = json.loads((tmp_path / "out" / worker.BOXES_FILE).read_text(encoding="utf-8"))
    best = max(line["boxes"], key=lambda item: item["score"])
    assert best["class"] == "c001" and abs(best["bbox"][0] - 20 / 64) < 0.1
    assert len(list((tmp_path / "sam").glob("*.f16.npz"))) == 3  # the support is kept for new boxes
    held_out = [
        json.loads(row)
        for row in (tmp_path / "out" / worker.SUPPORT_FILE).read_text(encoding="utf-8").splitlines()
    ]
    assert len(held_out) == 3 and all(line["boxes"] for line in held_out)  # each scored without itself
    assert all(item["class"] == "c001" and item["score"] >= worker.MIN_SCORE for item in held_out[0]["boxes"])
    assert len(list((tmp_path / "cache").glob("*.npz"))) == 4


def test_a_second_prediction_reads_the_regions_from_the_cache(tmp_path):
    targets = [picture(tmp_path / "t" / "9.png", 70, (20, 10, 44, 34))]
    spec = spec_of(tmp_path, predict=targets, cache=str(tmp_path / "cache"))
    worker.Family(spec).fit(Session("j1", io.StringIO()))
    again = {**spec, "out_dir": str(tmp_path / "again")}
    again["inputs"] = {
        "classes": ["c001"],
        "weights": str(tmp_path / "out" / worker.REFERENCES_JSON),
        "predict": targets,
        "cache": str(tmp_path / "cache"),
    }
    result = worker.Family(again).predict(Session("j2", io.StringIO()))
    assert result["predicted"] == 1 and result["cache_hits"] == 1
    first = (tmp_path / "out" / worker.BOXES_FILE).read_text(encoding="utf-8")
    assert (tmp_path / "again" / worker.BOXES_FILE).read_text(encoding="utf-8") == first


def test_a_cancel_during_the_support_reports_nothing_trained(tmp_path):
    session = Session("j1", io.StringIO())
    session.request_cancel()
    assert worker.Family(spec_of(tmp_path, predict=[])).fit(session)["trained"] is False


def test_relative_box_turns_pixels_into_shares():
    assert worker.relative_box(np.asarray([16, 12, 48, 36]), 48, 64) == [0.25, 0.25, 0.5, 0.5]


@pytest.mark.ml
def test_the_real_networks_with_random_weights_keep_the_contract(tmp_path):
    for name in ("torch", "timm", "sam2"):
        pytest.importorskip(name)
    spec = {
        "test": {"random_weights": True},
        "seed": 0,
        "params": FAST,
        "component": {
            "sam": {"model": "configs/sam2.1/sam2.1_hiera_t.yaml"},
            "dino": {"model": "vit_small_patch14_dinov2.lvd142m", "size": 224},
        },
    }
    assert worker.Family(spec).self_check(Session("j1", io.StringIO()))["ok"] is True
