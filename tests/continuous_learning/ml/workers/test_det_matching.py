"""The worker of ``det-matching-ntt`` with the fake networks (NumPy only), and with the real networks built
with random weights when the ML packages are installed (marked ``ml``)."""

import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from tests.continuous_learning.ml.workers.conftest import cancel, coloured, load_worker

from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.workers._protocol import Session

FAKE = {"test": {"fake": True}}
FAST = {"points_per_side": 8}

worker = load_worker("det_matching")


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


def test_the_images_to_suggest_for_are_reported_as_their_own_phase(tmp_path):
    targets = [picture(tmp_path / "t" / "9.png", 70, (20, 10, 44, 34))]
    spec = spec_of(tmp_path, predict=targets, validation=[], cache=str(tmp_path / "cache"))
    spec["inputs"]["sam_cache"] = str(tmp_path / "sam")
    out = io.StringIO()
    worker.Family(spec).fit(Session("j1", out))
    lines = [json.loads(line) for line in out.getvalue().splitlines() if line.strip().startswith("{")]
    phases = [line["phase"] for line in lines if "phase" in line]
    assert phases[-1] == worker.PHASE_PREDICT and worker.PHASE_EMBEDDINGS in phases


def test_the_count_of_the_support_shows_before_its_first_image_is_read(tmp_path):
    out = io.StringIO()
    worker.Family(spec_of(tmp_path, predict=[], validation=[])).fit(Session("j1", out))
    lines = [json.loads(line) for line in out.getvalue().splitlines() if line.strip().startswith("{")]
    counts = [(line["done"], line["total"]) for line in lines if line.get("phase") == worker.PHASE_EMBEDDINGS]
    assert counts[0] == (0, 3)


def test_a_large_photo_is_read_with_its_shorter_side_at_the_input_of_sam_unless_masks_are_kept(
    tmp_path, make_image
):
    family = worker.Family(spec_of(tmp_path))
    photo = str(make_image(tmp_path / "big.jpg", size=(4096, 3072)))
    side = worker._sam_masks.WORK_SIDE
    assert family.picture(photo).shape == (side, side * 4 // 3, 3)
    family.keep_masks = True  # the masks of the regions have the size of the image
    assert family.picture(photo).shape == (3072, 4096, 3)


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


class Calls:
    """Count the calls of a function and pass them on."""

    def __init__(self, function):
        self.function = function
        self.count = 0

    def __call__(self, *args, **kwargs):
        self.count += 1
        return self.function(*args, **kwargs)


def counted(family) -> dict:
    """Count how often ``family`` decodes an image, runs DINOv2 and runs the SAM encoder."""
    calls = {
        "picture": Calls(family.picture),
        "patches": Calls(family.dino.patches),
        "encode": Calls(family.sam.encode),
    }
    family.picture, family.dino.patches, family.sam.encode = (
        calls["picture"],
        calls["patches"],
        calls["encode"],
    )
    return calls


def test_each_image_is_decoded_and_read_by_each_network_once_with_its_guided_regions(tmp_path):
    targets = [picture(tmp_path / "t" / f"{n}.png", 70 + n, (20, 10, 44, 34)) for n in range(2)]
    spec = spec_of(tmp_path, predict=targets, validation=[])
    family = worker.Family(spec)
    calls = counted(family)
    family.fit(Session("j1", io.StringIO()))
    assert {name: call.count for name, call in calls.items()} == {"picture": 5, "patches": 5, "encode": 5}
    assert family.current is None  # the last image is let go once its guided regions are found


def test_an_image_whose_regions_are_cached_is_read_once_for_its_guided_regions(tmp_path):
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
    family = worker.Family(again)
    calls = counted(family)
    assert family.predict(Session("j2", io.StringIO()))["cache_hits"] == 1
    assert {name: call.count for name, call in calls.items()} == {"picture": 1, "patches": 1, "encode": 1}


def test_a_learning_made_again_keeps_the_suggestions_of_its_earlier_attempt_for_the_same_examples(tmp_path):
    targets = [picture(tmp_path / "t" / f"{n}.png", 70 + n, (20, 10, 44, 34)) for n in range(2)]
    spec = spec_of(tmp_path, predict=targets, validation=[], cache=str(tmp_path / "cache"))
    worker.Family(spec).fit(Session("j1", io.StringIO()))
    boxes = tmp_path / "out" / worker.BOXES_FILE
    whole = boxes.read_text(encoding="utf-8")
    boxes.write_text(whole.splitlines()[0] + "\n", encoding="utf-8")  # the app stopped after one image
    told = io.StringIO()
    worker.Family(spec).fit(Session("j1", told))
    sent = [json.loads(line) for line in told.getvalue().splitlines()]
    kept = [line.get("kept") for line in sent if line.get("phase") == worker.PHASE_PREDICT]
    assert (
        kept
        and set(kept) == {1}
        and sorted(boxes.read_text(encoding="utf-8").splitlines()) == sorted(whole.splitlines())
    )
    spec_of(tmp_path / "other", predict=[])  # new examples: the earlier suggestions are not kept
    spec["inputs"]["dataset"] = str(tmp_path / "other" / "dataset.jsonl")
    told = io.StringIO()
    worker.Family(spec).fit(Session("j1", told))
    lines = [json.loads(line) for line in told.getvalue().splitlines()]
    assert all("kept" not in line for line in lines if line.get("phase") == worker.PHASE_PREDICT)


def test_the_support_images_whose_regions_are_cached_count_as_kept_when_the_learning_goes_on(tmp_path):
    spec = spec_of(tmp_path, predict=[], validation=[], cache=str(tmp_path / "cache"))
    told = io.StringIO()
    worker.Family(spec).fit(Session("j1", told))
    first = [json.loads(line) for line in told.getvalue().splitlines()]
    assert all("kept" not in line for line in first if line.get("phase") == worker.PHASE_EMBEDDINGS)
    cached = sorted((tmp_path / "cache").glob("*.npz"))
    cached[0].unlink()  # the app stopped before the regions of this image were kept
    told = io.StringIO()
    worker.Family(spec).fit(Session("j1", told))
    again = [json.loads(line) for line in told.getvalue().splitlines()]
    kept = {line.get("kept") for line in again if line.get("phase") == worker.PHASE_EMBEDDINGS}
    assert kept == {len(cached) - 1}


def test_a_cancel_during_the_support_reports_nothing_trained(tmp_path):
    session = Session("j1", io.StringIO())
    cancel(session)
    assert worker.Family(spec_of(tmp_path, predict=[])).fit(session)["trained"] is False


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


BLUE = (40, 40, 250)
RED = (250, 40, 40)
ONE_POINT = {"points_per_side": 1, "top_k_exemplars": 1}  # one automatic prompt, at the centre


def version(folder: Path, lines: list[dict], targets: list[dict], cache: Path) -> list[dict]:
    """Learn one version from the dataset lines and give the boxes it predicts on the targets."""
    (folder / "dataset.jsonl").parent.mkdir(parents=True, exist_ok=True)
    (folder / "dataset.jsonl").write_text("\n".join(json.dumps(line) for line in lines), encoding="utf-8")
    spec = {
        **FAKE,
        "seed": 3,
        "params": ONE_POINT,
        "out_dir": str(folder / "out"),
        "inputs": {
            "classes": ["c001"],
            "dataset": str(folder / "dataset.jsonl"),
            "predict": targets,
            "validation": [],
            "cache": str(cache),
        },
    }
    result = worker.Family(spec).fit(Session(folder.name, io.StringIO()))
    assert result["trained"]
    return [json.loads(row) for row in (folder / "out" / worker.BOXES_FILE).read_text("utf-8").splitlines()]


def boxed(item: dict, square: tuple[int, int, int, int], complete: bool = True) -> dict:
    """A line of the dataset view with one box of ``c001`` on the square (none when ``square`` is empty)."""
    x0, y0, x1, y1 = square
    objects = [{"kind": "box", "class": "c001", "bbox": [x0 / 64, y0 / 48, (x1 - x0) / 64, (y1 - y0) / 48]}]
    return {
        **item,
        "image_id": item["id"],
        "w": 64,
        "h": 48,
        "objects": objects,
        "absent": [],
        "complete": complete,
    }


def found_at(boxes: list[dict], square: tuple[int, int, int, int], least: float) -> bool:
    """Tell whether a box of at least this score covers the square (IoU 0.5)."""
    x0, y0, x1, y1 = square
    truth = np.asarray([[x0 / 64, y0 / 48, (x1 - x0) / 64, (y1 - y0) / 48]], dtype=np.float32)
    kept = np.asarray([item["bbox"] for item in boxes if item["score"] >= least], dtype=np.float32)
    return bool(kept.shape[0]) and bool(worker._matching.iou_matrix(kept, truth).max() >= 0.5)


def test_a_second_version_finds_a_box_where_the_first_found_none(tmp_path):
    square = (4, 4, 20, 20)  # far from the centre, where the only automatic prompt falls
    blue = [coloured(tmp_path / "b" / f"{n}.png", BLUE, (4 + n, 26, 20 + n, 42)) for n in range(3)]
    target = coloured(tmp_path / "t" / "9.png", RED, square)
    first_lines = [boxed(item, (4 + n, 26, 20 + n, 42)) for n, item in enumerate(blue)]
    (first,) = version(tmp_path / "v1", first_lines, [target], tmp_path / "cache")
    assert not found_at(first["boxes"], square, 0.5)  # nothing red was taught yet
    red = coloured(tmp_path / "r" / "5.png", RED, (40, 20, 56, 36))
    (second,) = version(
        tmp_path / "v2", [*first_lines, boxed(red, (40, 20, 56, 36))], [target], tmp_path / "cache"
    )
    assert found_at(second["boxes"], square, 0.5)  # the red example placed a prompt on the square


def test_without_the_guided_regions_no_version_could_find_it(tmp_path, monkeypatch):
    monkeypatch.setattr(
        worker.Family,
        "guided",
        lambda self, item, exemplars: {
            "boxes": np.zeros((0, 4), np.float32),
            "vectors": np.zeros((0, exemplars.shape[1]), np.float32),
        },
    )
    square = (4, 4, 20, 20)
    target = coloured(tmp_path / "t" / "9.png", RED, square)
    red = [coloured(tmp_path / "r" / f"{n}.png", RED, (40 + n, 20, 56 + n, 36)) for n in range(2)]
    lines = [boxed(item, (40 + n, 20, 56 + n, 36)) for n, item in enumerate(red)]
    (only,) = version(tmp_path / "v", lines, [target], tmp_path / "cache")
    assert not found_at(only["boxes"], square, worker.MIN_SCORE)  # the automatic masks never cut it


def test_an_image_marked_complete_with_an_object_left_unboxed_does_not_hide_every_box(tmp_path):
    square = (4, 4, 20, 20)
    red = [coloured(tmp_path / "r" / f"{n}.png", RED, (40 + n, 20, 56 + n, 36)) for n in range(3)]
    lines = [boxed(item, (40 + n, 20, 56 + n, 36)) for n, item in enumerate(red)]
    forgotten = coloured(tmp_path / "f" / "7.png", RED, (24, 16, 40, 32))  # at the centre: a region
    lines.append(
        {**boxed(forgotten, (24, 16, 40, 32)), "objects": []}
    )  # "No object", yet a red square is there
    target = coloured(tmp_path / "t" / "9.png", RED, square)
    (line,) = version(tmp_path / "v", lines, [target], tmp_path / "cache")
    assert found_at(line["boxes"], square, 0.5)


@pytest.mark.parametrize(
    ("given", "read"), [(None, None), ("auto", None), ("", None), ("0.3", 0.3), (0.25, 0.25), ("x", None)]
)
def test_a_threshold_parameter_is_a_number_or_left_to_the_model(given, read):
    assert worker._number(given) == read
