"""The worker of the suggestions by text with the fake network (NumPy only), and with the pinned OWLv2 base
weights and tokenizer files when they are given (marked ``ml``)."""

import io
import json
import os
from pathlib import Path

import numpy as np
import pytest
from tests.continuous_learning.ml.workers.conftest import cancel, coloured, load_worker

from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.workers._protocol import Session

RED = (250, 40, 40)
OWL_FILES_ENV = "CL_OWLV2_TEXT_FILES"  # a folder with the pinned model.safetensors, vocab.json and merges.txt

worker = load_worker("owl_text")


def spec_of(tmp_path: Path, items: list[dict], texts: list[str], min_score: float = 0.0) -> dict:
    """A spec of the fake network: one class per text, the images to look at."""
    classes = [f"c{number:03d}" for number in range(1, len(texts) + 1)]
    return {
        "test": {"fake": True},
        "out_dir": str(tmp_path / "out"),
        "inputs": {"classes": classes, "texts": texts, "predict": items, "min_score": min_score},
    }


def lines_of(tmp_path: Path) -> list[dict]:
    return [json.loads(row) for row in (tmp_path / "out" / "boxes.jsonl").read_text("utf-8").splitlines()]


def test_every_image_gets_one_line_of_boxes_of_the_classes_best_first(tmp_path):
    items = [
        coloured(tmp_path / "a" / "1.png", RED, (8, 8, 32, 32)),
        coloured(tmp_path / "a" / "2.png", RED, (0, 0, 8, 8)),
    ]
    result = worker.Family(spec_of(tmp_path, items, ["red thing", "blue thing"])).suggest_text(
        Session("j1", io.StringIO())
    )
    assert result == {"predicted": 2, "skipped": [], "cancelled": False}
    lines = lines_of(tmp_path)
    assert [line["image_id"] for line in lines] == [item["id"] for item in items]
    for line in lines:
        scores = [box["score"] for box in line["boxes"]]
        assert scores == sorted(scores, reverse=True) and 0 < len(scores) <= worker._owl.FAKE_GRID**2
        assert {box["class"] for box in line["boxes"]} <= {"c001", "c002"}


def test_the_least_score_leaves_out_the_weaker_patches(tmp_path):
    items = [coloured(tmp_path / "a" / "1.png", RED, (8, 8, 32, 32))]
    worker.Family(spec_of(tmp_path, items, ["red thing"], min_score=0.5)).suggest_text(
        Session("j1", io.StringIO())
    )
    (line,) = lines_of(tmp_path)
    assert all(box["score"] >= 0.5 for box in line["boxes"])
    assert len(line["boxes"]) < worker._owl.FAKE_GRID**2


def test_an_unreadable_image_is_warned_and_skipped(tmp_path):
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    out = io.StringIO()
    result = worker.Family(spec_of(tmp_path, [{"id": "b1", "path": str(bad)}], ["cat"])).suggest_text(
        Session("j1", out)
    )
    assert result["skipped"] == ["b1"] and result["predicted"] == 0
    assert "bad_image" in out.getvalue() and lines_of(tmp_path) == []


def test_a_cancel_stops_before_the_next_image(tmp_path):
    items = [coloured(tmp_path / "a" / "1.png", RED, (8, 8, 32, 32))]
    session = Session("j1", io.StringIO())
    cancel(session)
    result = worker.Family(spec_of(tmp_path, items, ["cat"])).suggest_text(session)
    assert result == {"predicted": 0, "skipped": [], "cancelled": True}


def test_an_attempt_made_again_keeps_the_images_done_for_the_same_texts_only(tmp_path):
    items = [coloured(tmp_path / "a" / f"{n}.png", RED, (8, 8, 32, 32)) for n in range(2)]
    worker.Family(spec_of(tmp_path, items, ["red thing"])).suggest_text(Session("j1", io.StringIO()))
    boxes = tmp_path / "out" / worker.BOXES_FILE
    whole = boxes.read_text(encoding="utf-8").splitlines()
    boxes.write_text(
        whole[0] + "\n" + whole[1][:9], encoding="utf-8"
    )  # the app stopped within the second image
    told = io.StringIO()
    result = worker.Family(spec_of(tmp_path, items, ["red thing"])).suggest_text(Session("j1", told))
    kept = {json.loads(line).get("kept") for line in told.getvalue().splitlines() if '"progress"' in line}
    assert result["predicted"] == 2 and 1 in kept and boxes.read_text(encoding="utf-8").splitlines() == whole
    worker.Family(spec_of(tmp_path, items[:1], ["blue thing"])).suggest_text(Session("j1", told))
    assert [line["image_id"] for line in lines_of(tmp_path)] == [items[0]["id"]]  # other texts keep nothing


def test_one_text_per_class_is_required(tmp_path):
    spec = spec_of(tmp_path, [], ["cat"])
    spec["inputs"]["classes"] = ["c001", "c002"]
    with pytest.raises(ValueError):
        worker.Family(spec).suggest_text(Session("j1", io.StringIO()))


@pytest.mark.ml
def test_the_pinned_base_weights_find_a_cat_by_its_name(tmp_path):
    for name in ("torch", "transformers", "safetensors"):
        pytest.importorskip(name)
    folder = Path(os.environ.get(OWL_FILES_ENV, "") or tmp_path / "none")
    if not (folder / "model.safetensors").is_file():
        pytest.skip(f"set {OWL_FILES_ENV} to a folder with the pinned owlv2:base files")
    component = Components().get("owlv2")
    config = component.variant_config(component.variant("base"))
    size = int(config.pop("resolution"))
    detector = {"config": config, "size": size, "weights": str(folder / "model.safetensors")}
    items = [coloured(tmp_path / "a" / "1.png", RED, (16, 8, 48, 40))]
    spec = {
        **spec_of(tmp_path, items, ["a red square", "a dog"], min_score=0.0),
        "test": {},
        "component": {
            "detector": detector,
            "vocab": str(folder / "vocab.json"),
            "merges": str(folder / "merges.txt"),
        },
    }
    worker.Family(spec).suggest_text(Session("j1", io.StringIO()))
    (line,) = lines_of(tmp_path)
    best = line["boxes"][0]
    assert best["class"] == "c001"
    truth = np.asarray([[16 / 64, 8 / 48, 32 / 64, 32 / 48]], dtype=np.float32)
    assert float(worker._owl._matching.iou_matrix(np.asarray([best["bbox"]], np.float32), truth).max()) >= 0.5
