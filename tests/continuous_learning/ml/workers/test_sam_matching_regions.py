"""The worker of ``sem-matching-gfsam`` and ``sem-matching-matcher`` with the fake networks (NumPy only)."""

import importlib.util
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.core.runner import RUN_SCRIPT
from continuous_learning.ml.segmentation.mask_predictions import read_regions
from continuous_learning.ml.workers._protocol import Session

WORKERS = Path(RUN_SCRIPT).parent
FAKE = {"test": {"fake": True}}
FAST = {"max_points": 16, "shots": 2}
MATCHER = {**FAKE, "family": "sem-matching-matcher"}
MATCHER_FAST = {"shots": 2, "merge": 4}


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


worker = load_worker("sam_matching_regions")


def picture(path: Path, shade: int, square: tuple[int, int, int, int]) -> dict:
    """A grey picture with a red square, as ``{id, path}``."""
    pixels = np.full((48, 64, 3), shade, dtype=np.uint8)
    x0, y0, x1, y1 = square
    pixels[y0:y1, x0:x1] = (250, 40, 40)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(path)
    return {"id": path.stem.rjust(16, "0"), "path": str(path)}


def mask_png(path: Path, square: tuple[int, int, int, int]) -> str:
    pixels = np.zeros((48, 64), dtype=bool)
    x0, y0, x1, y1 = square
    pixels[y0:y1, x0:x1] = True
    Image.fromarray(pixels).save(path, format="PNG")
    return str(path)


def spec_of(folder: Path, **inputs) -> dict:
    squares = [(8 + 4 * n, 8, 32 + 4 * n, 32) for n in range(3)]
    support = [picture(folder / "s" / f"{n}.png", 60 + n, squares[n]) for n in range(3)]
    lines = [
        {
            "image_id": item["id"],
            "path": item["path"],
            "w": 64,
            "h": 48,
            "objects": [{"kind": "mask", "class": "c001", "png": mask_png(folder / f"m{n}.png", squares[n])}],
            "absent": [],
            "complete": True,
        }
        for n, item in enumerate(support)
    ]
    (folder / "dataset.jsonl").write_text("\n".join(json.dumps(line) for line in lines), encoding="utf-8")
    return {
        **FAKE,
        "family": "sem-matching-gfsam",
        "seed": 3,
        "params": FAST,
        "out_dir": str(folder / "out"),
        "inputs": {"classes": ["c001"], "dataset": str(folder / "dataset.jsonl"), **inputs},
    }


def iou(found: np.ndarray, truth: np.ndarray) -> float:
    return int((found & truth).sum()) / max(1, int((found | truth).sum()))


def test_gfsam_passes_the_segmentation_contract(mask_contract, tmp_path, monkeypatch):
    mask_contract.check_family("sem-matching-gfsam", tmp_path, monkeypatch, extra=FAKE, params=FAST)


def test_matcher_passes_the_segmentation_contract(mask_contract, tmp_path, monkeypatch):
    mask_contract.check_family(
        "sem-matching-matcher", tmp_path, monkeypatch, extra=MATCHER, params=MATCHER_FAST
    )


def test_the_matcher_manifest_is_research_only_on_the_same_worker_and_components():
    family = Families().get("sem-matching-matcher")
    assert family.licence["research_only"] is True and family.licence["kind"] == "research_only"
    assert family.licence["code"] == "BSD-2-Clause" and not family.licence["gated"]
    assert family.components == ("sam21", "dinov2") and family.devices["cpu"] == "no"
    assert Path(family.worker).name == "sam_matching_regions.py"


def test_matcher_finds_the_red_square_of_a_new_image_the_same_way_twice(tmp_path):
    target = picture(tmp_path / "t" / "9.png", 70, (24, 12, 48, 36))
    truth = np.zeros((48, 64), dtype=bool)
    truth[12:36, 24:48] = True
    found = []
    for run in ("a", "b"):
        spec = {**spec_of(tmp_path / run, predict=[target], validation=[]), **MATCHER, "params": MATCHER_FAST}
        result = worker.Family(spec).fit(Session("j1", io.StringIO()))
        assert result["trained"] and result["prompts"] == 2
        region = read_regions(tmp_path / run / "out" / "regions" / f"{target['id']}.npz", ["c001"])
        found.append(np.asarray(Image.fromarray(region.probs[0].astype(np.float32)).resize((64, 48))))
    assert iou(found[0] >= 0.5, truth) > 0.5 and np.array_equal(found[0], found[1])


def test_the_family_picks_its_method_and_matcher_its_settings():
    gfsam = worker.Family({**FAKE, "family": "sem-matching-gfsam"})
    matcher = worker.Family({**MATCHER, "params": {"merge": 3, "merge_threshold": 0.5}})
    assert not gfsam.matcher and matcher.matcher
    assert (matcher.settings.merge, matcher.settings.merge_threshold) == (3, 0.5)


def test_the_manifest_is_a_gpu_family_of_regions_on_the_sam_and_dinov2_components():
    family = Families().get("sem-matching-gfsam")
    assert (family.functionality, family.approach, family.produces) == (
        "segmentation",
        "matching",
        ("region_probs",),
    )
    assert family.components == ("sam21", "dinov2") and family.devices["cpu"] == "no"
    assert family.licence["code"] == "MIT" and not family.licence["research_only"]
    assert Path(family.worker).name == "sam_matching_regions.py"


def test_fit_finds_the_red_square_of_a_new_image_and_scores_the_support_without_itself(tmp_path):
    target = picture(tmp_path / "t" / "9.png", 70, (24, 12, 48, 36))
    spec = spec_of(tmp_path, predict=[target], validation=[])
    result = worker.Family(spec).fit(Session("j1", io.StringIO()))
    assert result["trained"] and result["prompts"] == 2 and result["thresholds"] == {"c001": 0.5}
    region = read_regions(tmp_path / "out" / "regions" / f"{target['id']}.npz", ["c001"])
    probs = np.asarray(Image.fromarray(region.probs[0].astype(np.float32)).resize((64, 48)))
    truth = np.zeros((48, 64), dtype=bool)
    truth[12:36, 24:48] = True
    assert iou(probs >= 0.5, truth) > 0.5
    support = sorted(path.stem for path in (tmp_path / "out" / worker.SUPPORT).iterdir())
    assert len(support) == 3


def test_the_plane_is_above_the_threshold_inside_the_region_only():
    mask = np.zeros((worker._gfsam.WORK,) * 2, dtype=bool)
    mask[:10] = True
    found = worker._gfsam.Found(mask, np.where(mask, 2.0, 0.0), np.full(mask.shape, 3.0), 4)
    result = worker.plane(found)
    assert float(result[mask].min()) == 1.0 and abs(float(result[~mask].max()) - worker.OUTSIDE) < 1e-6


def test_an_image_without_any_shot_gives_zero_planes(tmp_path):
    family = worker.Family({**FAKE, "inputs": {"classes": ["a", "b"]}})
    probs = family.image_probs({}, "x", np.zeros((8, 8, 3), np.uint8), False)
    assert probs.shape == (2, worker._gfsam.WORK, worker._gfsam.WORK) and not probs.any()


def test_a_support_without_any_mask_is_refused(tmp_path):
    spec = spec_of(tmp_path, predict=[])
    spec["inputs"]["classes"] = ["c009"]
    try:
        worker.Family(spec).fit(Session("j1", io.StringIO()))
    except ValueError as error:
        assert "mask" in str(error)
    else:
        raise AssertionError("a support without masks must be refused")


@pytest.mark.gpu
@pytest.mark.ml
def test_on_a_gpu_the_real_networks_pass_the_self_check_and_fit(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    pytest.importorskip("sam2")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    networks = {
        "test": {"random_weights": True},
        "device": "cuda:0",
        "component": {
            "sam": {"model": "configs/sam2.1/sam2.1_hiera_s.yaml"},
            "dino": {"model": "vit_small_patch14_dinov2.lvd142m"},
        },
    }
    assert worker.Family({**networks, "params": FAST}).self_check(Session("j0", io.StringIO()))["ok"] is True
    matcher = {**networks, "family": "sem-matching-matcher", "params": MATCHER_FAST}
    assert worker.Family(matcher).self_check(Session("j0", io.StringIO()))["ok"] is True
    target = picture(tmp_path / "t" / "9.png", 70, (24, 12, 48, 36))
    spec = {**spec_of(tmp_path, predict=[target]), **networks}
    result = worker.Family(spec).fit(Session("j1", io.StringIO()))
    assert result["trained"] is True
    region = read_regions(tmp_path / "out" / "regions" / f"{target['id']}.npz", ["c001"])
    assert region.probs.shape == (1, worker._gfsam.WORK, worker._gfsam.WORK)
