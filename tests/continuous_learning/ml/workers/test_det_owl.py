"""The worker of ``det-matching-owlv2`` with the fake network (NumPy only), with the real network built with
random weights, and with the pinned base weights when they are given (both marked ``ml``)."""

import importlib.util
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.core.runner import RUN_SCRIPT
from continuous_learning.ml.workers._protocol import Session

WORKERS = Path(RUN_SCRIPT).parent
FAKE = {"test": {"fake": True}}
RED = (250, 40, 40)
BLUE = (40, 40, 250)
WEIGHTS_ENV = "CL_OWLV2_WEIGHTS"  # the pinned model.safetensors of owlv2:base, for the test with real weights


def load_worker():
    """Import the worker the way run.py does: its neighbours are on the path."""
    sys.path.insert(0, str(WORKERS))
    try:
        spec = importlib.util.spec_from_file_location("det_owl_under_test", WORKERS / "det_owl.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(WORKERS))
    return module


worker = load_worker()


def coloured(path: Path, colour: tuple[int, int, int], square: tuple[int, int, int, int]) -> dict:
    """A grey picture with a square of a colour, as ``{id, path}``."""
    pixels = np.full((48, 64, 3), 128, dtype=np.uint8)
    x0, y0, x1, y1 = square
    pixels[y0:y1, x0:x1] = colour
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(path)
    return {"id": path.stem.rjust(16, "0"), "path": str(path)}


def boxed(item: dict, square: tuple[int, int, int, int]) -> dict:
    """A line of the dataset view, marked complete, with one box of ``c001`` on the square."""
    x0, y0, x1, y1 = square
    objects = [{"kind": "box", "class": "c001", "bbox": [x0 / 64, y0 / 48, (x1 - x0) / 64, (y1 - y0) / 48]}]
    return {
        **item,
        "image_id": item["id"],
        "w": 64,
        "h": 48,
        "objects": objects,
        "absent": [],
        "complete": True,
    }


def spec_of(folder: Path, lines: list[dict], **inputs) -> dict:
    """A fit spec of the fake network on these dataset lines."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "dataset.jsonl").write_text("\n".join(json.dumps(line) for line in lines), encoding="utf-8")
    return {
        **FAKE,
        "seed": 3,
        "params": {"top_k_exemplars": 1},
        "out_dir": str(folder / "out"),
        "inputs": {"classes": ["c001"], "dataset": str(folder / "dataset.jsonl"), **inputs},
    }


def found_at(boxes: list[dict], square: tuple[int, int, int, int], least: float) -> bool:
    """Tell whether a box of at least this score covers the square (IoU 0.5)."""
    x0, y0, x1, y1 = square
    truth = np.asarray([[x0 / 64, y0 / 48, (x1 - x0) / 64, (y1 - y0) / 48]], dtype=np.float32)
    kept = np.asarray([item["bbox"] for item in boxes if item["score"] >= least], dtype=np.float32)
    return bool(kept.shape[0]) and bool(worker._owl._matching.iou_matrix(kept, truth).max() >= 0.5)


def red_support(folder: Path) -> list[dict]:
    """Three images with a boxed red square, and one with a blue square marked "No object"."""
    red = [coloured(folder / "r" / f"{n}.png", RED, (8 + 8 * n, 8, 32 + 8 * n, 32)) for n in range(3)]
    lines = [boxed(item, (8 + 8 * n, 8, 32 + 8 * n, 32)) for n, item in enumerate(red)]
    blue = coloured(folder / "b" / "4.png", BLUE, (24, 16, 48, 40))
    return [*lines, {**boxed(blue, (24, 16, 48, 40)), "objects": []}]


def test_det_owlv2_passes_the_detection_contract(detection_contract, tmp_path, monkeypatch):
    detection_contract.check_family("det-matching-owlv2", tmp_path, monkeypatch, extra=FAKE)


def test_the_manifest_declares_an_experimental_matching_family_on_owlv2():
    family = Families().get("det-matching-owlv2")
    assert (family.functionality, family.approach, family.artefact) == ("detection", "matching", "references")
    assert family.components == ("owlv2",) and family.extra == "owl" and family.maturity == "experimental"
    assert family.licence["verified"] and not family.licence["research_only"]
    assert set(family.params["properties"]) == {
        "top_k_exemplars",
        "score_threshold",
        "nms_iou",
        "validation_share",
        "seed",
    }
    assert [item["component_variants"] for item in family.variants] == [["owlv2:base"], ["owlv2:large"]]


def test_fit_finds_the_red_square_and_caches_the_regions(tmp_path):
    target = coloured(tmp_path / "t" / "9.png", RED, (32, 16, 56, 40))
    spec = spec_of(
        tmp_path, red_support(tmp_path), predict=[target], validation=[], cache=str(tmp_path / "c")
    )
    result = worker.Family(spec).fit(Session("j1", io.StringIO()))
    assert result["trained"] and result["exemplars"] == 3 and result["negatives"] > 0
    description = json.loads((tmp_path / "out" / worker.det_matching.REFERENCES_JSON).read_text("utf-8"))
    assert description["exemplars"] == {"c001": 3}
    assert description["regions"] == worker.REGIONS and description["top_k_exemplars"] == 1
    (line,) = [json.loads(row) for row in (tmp_path / "out" / "boxes.jsonl").read_text("utf-8").splitlines()]
    assert found_at(line["boxes"], (32, 16, 56, 40), 0.5)
    assert len(list((tmp_path / "c").glob("*.npz"))) == 5  # four support images and the target


def test_a_prediction_from_the_references_reads_the_cache_and_gives_the_same_boxes(tmp_path):
    target = coloured(tmp_path / "t" / "9.png", RED, (32, 16, 56, 40))
    spec = spec_of(tmp_path, red_support(tmp_path), predict=[target], cache=str(tmp_path / "c"))
    worker.Family(spec).fit(Session("j1", io.StringIO()))
    again = {**spec, "out_dir": str(tmp_path / "again")}
    again["inputs"] = {
        "classes": ["c001"],
        "weights": str(tmp_path / "out" / worker.det_matching.REFERENCES_JSON),
        "predict": [target],
        "cache": str(tmp_path / "c"),
    }
    result = worker.Family(again).predict(Session("j2", io.StringIO()))
    assert result["predicted"] == 1 and result["cache_hits"] == 1
    first = (tmp_path / "out" / "boxes.jsonl").read_text(encoding="utf-8")
    assert (tmp_path / "again" / "boxes.jsonl").read_text(encoding="utf-8") == first


def test_without_a_cache_folder_nothing_is_kept_and_there_are_no_guided_regions(tmp_path):
    family = worker.Family(spec_of(tmp_path, [], predict=[]))
    item = coloured(tmp_path / "t" / "9.png", RED, (32, 16, 56, 40))
    regions, exemplars = family.regions(item, Session("j1", io.StringIO()))
    assert regions["boxes"].shape == (len(regions["vectors"]), 4) and exemplars.shape == (0, 4)
    assert family.with_guided(item, regions, np.ones((1, 4), np.float32)) is regions
    assert family.cache_path("x") is None


def test_an_unreadable_cache_file_is_computed_again(tmp_path):
    item = coloured(tmp_path / "t" / "9.png", RED, (32, 16, 56, 40))
    (tmp_path / "c").mkdir()
    (tmp_path / "c" / f"{item['id']}.npz").write_bytes(b"not an archive")
    family = worker.Family(spec_of(tmp_path, [], cache=str(tmp_path / "c")))
    regions, _ = family.regions(item, Session("j1", io.StringIO()))
    assert regions["boxes"].shape[0] and family.hits == 0


def test_a_cancel_during_the_support_reports_nothing_trained(tmp_path):
    session = Session("j1", io.StringIO())
    session.request_cancel()
    assert (
        worker.Family(spec_of(tmp_path, red_support(tmp_path), predict=[])).fit(session)["trained"] is False
    )


def test_the_fake_self_check_passes():
    assert worker.Family(FAKE).self_check(Session("j1", io.StringIO())) == {
        "ok": True,
        "checks": ["shape", "range", "determinism"],
    }


def tiny_detector() -> dict:
    """The base architecture of the component at a 64 px input (a 4 x 4 grid of patches)."""
    component = Components().get("owlv2")
    config = component.variant_config(component.variant("base"))
    config.pop("resolution")
    return {"id": "owlv2", "config": config, "size": 64}


@pytest.mark.ml
def test_the_real_network_with_random_weights_keeps_the_contract():
    for name in ("torch", "transformers"):
        pytest.importorskip(name)
    spec = {"test": {"random_weights": True}, "seed": 0, "component": {"detector": tiny_detector()}}
    family = worker.Family(spec)
    assert family.self_check(Session("j1", io.StringIO()))["ok"] is True
    found = family.owl.patches(np.zeros((48, 64, 3), np.uint8))
    assert found["vectors"].shape == (16, 512) and found["objectness"].shape == (16,)


def test_the_real_network_refuses_a_missing_weights_file_before_importing_anything(tmp_path):
    detector = {**tiny_detector(), "weights": str(tmp_path / "none.safetensors")}
    with pytest.raises(FileNotFoundError):
        worker._owl.OwlAdapter({"component": {"detector": detector}}).load()


@pytest.mark.ml
def test_the_pinned_base_weights_find_the_red_square_of_their_exemplars(tmp_path):
    for name in ("torch", "transformers", "safetensors"):
        pytest.importorskip(name)
    weights = os.environ.get(WEIGHTS_ENV, "")
    if not weights or not Path(weights).is_file():
        pytest.skip(f"set {WEIGHTS_ENV} to the pinned model.safetensors of owlv2:base")
    component = Components().get("owlv2")
    config = component.variant_config(component.variant("base"))
    size = int(config.pop("resolution"))
    detector = {"id": "owlv2", "config": config, "size": size, "weights": weights}
    target = coloured(tmp_path / "t" / "9.png", RED, (32, 16, 56, 40))
    spec = spec_of(tmp_path, red_support(tmp_path), predict=[target], validation=[])
    spec = {**spec, "test": {}, "component": {"detector": detector}}
    family = worker.Family(spec)
    assert family.self_check(Session("j0", io.StringIO()))["ok"] is True
    result = family.fit(Session("j1", io.StringIO()))
    assert result["trained"] and result["exemplars"] == 3
    (line,) = [json.loads(row) for row in (tmp_path / "out" / "boxes.jsonl").read_text("utf-8").splitlines()]
    best = max(line["boxes"], key=lambda item: item["score"])
    assert found_at([best], (32, 16, 56, 40), 0.0)
