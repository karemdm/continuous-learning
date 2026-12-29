import io
import json
import subprocess
import sys

import pytest
from tests.continuous_learning.ml.workers.conftest import cancel

from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.core.runner import RUN_SCRIPT
from continuous_learning.ml.workers._common import read_lines
from continuous_learning.ml.workers._protocol import Session
from continuous_learning.ml.workers.fake_detect import (
    BOXES_FILE,
    Family,
    image_boxes,
    mean_boxes,
    overlap,
    valid_box,
)


def test_fake_detect_passes_the_detection_contract(detection_contract, tmp_path, monkeypatch):
    detection_contract.check_family("fake-detect", tmp_path, monkeypatch)


def test_the_manifest_declares_a_detection_family_of_boxes():
    family = Families().get("fake-detect")
    assert (family.functionality, family.approach) == ("detection", "finetune")
    assert family.produces == ("boxes",) and family.needs["data"] == ["boxes"]


def test_the_mean_box_of_each_class():
    lines = [
        {"objects": [{"kind": "box", "class": "a", "bbox": [0.0, 0.0, 0.2, 0.2]}]},
        {"objects": [{"kind": "box", "class": "a", "bbox": [0.2, 0.2, 0.4, 0.4]}, {"kind": "mask"}]},
        {"objects": [{"kind": "box", "class": "other", "bbox": [0, 0, 1, 1]}]},
    ]
    model = mean_boxes(lines, ["a", "b"])
    assert model["a"] == {"bbox": [0.1, 0.1, 0.3, 0.3], "n": 2}
    assert model["b"] == {"bbox": [0.25, 0.25, 0.5, 0.5], "n": 0}  # no box: the middle of the image


def test_boxes_depend_on_the_bytes_and_the_seed_and_have_a_near_copy():
    model = mean_boxes([], ["a"])
    first = image_boxes(b"x", model, 0, 1)
    assert len(first) == 2 and all(valid_box(item) for item in first)
    assert first[1]["score"] == pytest.approx(first[0]["score"] * 0.9, abs=1e-5)
    assert image_boxes(b"x", model, 0, 1) == first
    assert image_boxes(b"y", model, 0, 1) != first
    assert image_boxes(b"x", model, 1, 1) != first


def test_scoring_by_fit_gives_the_best_score_to_the_box_that_overlaps_the_mean_box_most():
    model = mean_boxes([{"objects": [{"kind": "box", "class": "a", "bbox": [0.2, 0.2, 0.4, 0.4]}]}], ["a"])
    boxes = [item for number in range(30) for item in image_boxes(bytes([number]), model, 0, 1, True)]
    assert all(valid_box(item) for item in boxes)
    best = max(boxes, key=lambda item: item["score"])
    worst = min(boxes, key=lambda item: item["score"])
    assert overlap(best["bbox"], [0.2, 0.2, 0.4, 0.4]) > overlap(worst["bbox"], [0.2, 0.2, 0.4, 0.4])
    assert overlap([0.0, 0.0, 0.1, 0.1], [0.5, 0.5, 0.1, 0.1]) == 0.0
    assert overlap([0.1, 0.1, 0.2, 0.2], [0.1, 0.1, 0.2, 0.2]) == pytest.approx(1.0)


def test_valid_box_refuses_a_box_out_of_the_image():
    assert not valid_box({"bbox": [0.9, 0.0, 0.2, 0.1], "class": "a", "score": 0.5})
    assert not valid_box({"bbox": [0.1, 0.1, 0.2, 0.1], "class": "a", "score": 2})


def test_a_prediction_made_again_keeps_the_lines_of_an_earlier_attempt_of_the_same_version(tmp_path):
    images = []
    for name in ("a", "b", "c"):
        path = tmp_path / f"{name}.jpg"
        path.write_bytes(name.encode())
        images.append({"id": name, "path": str(path)})
    weights = tmp_path / "fake.json"
    weights.write_text(json.dumps({"classes": mean_boxes([], ["x"])}), encoding="utf-8")
    spec = {"op": "predict", "family": "fake-detect", "out_dir": str(tmp_path / "out")}
    spec["inputs"] = {"weights": str(weights), "classes": ["x"], "predict": images[:2]}
    Family(spec).predict(Session("j1", io.StringIO()))  # the first attempt, stopped after two images
    (tmp_path / "out" / BOXES_FILE).write_text(
        (tmp_path / "out" / BOXES_FILE).read_text(encoding="utf-8").splitlines()[0] + "\n", encoding="utf-8"
    )
    told = io.StringIO()
    result = Family({**spec, "inputs": {**spec["inputs"], "predict": images}}).predict(Session("j1", told))
    progress = [json.loads(line) for line in told.getvalue().splitlines()]
    assert result["predicted"] == 3 and progress and all(line["kept"] == 1 for line in progress)
    assert sorted(line["image_id"] for line in read_lines(tmp_path / "out" / BOXES_FILE)) == ["a", "b", "c"]
    spec["inputs"]["weights"] = str(tmp_path / "m2.json")  # another version: nothing of the first one is kept
    weights.replace(spec["inputs"]["weights"])
    told = io.StringIO()
    Family({**spec, "inputs": {**spec["inputs"], "predict": images}}).predict(Session("j1", told))
    assert all("kept" not in json.loads(line) for line in told.getvalue().splitlines())


def test_self_check_stops_when_cancelled():
    live = Session("j1", io.StringIO())
    cancel(live)
    assert Family({}).self_check(live) == {"ok": False, "steps": 0, "checks": []}


def test_the_worker_runs_through_the_single_entry_point(tmp_path):
    image = tmp_path / "a.png"
    image.write_bytes(b"not really a picture, but bytes")
    weights = tmp_path / "fake.json"
    weights.write_text(json.dumps({"classes": mean_boxes([], ["c1"])}), encoding="utf-8")
    spec = {
        "protocol": 1,
        "job": "j1",
        "op": "predict",
        "family": "fake-detect",
        "family_version": 1,
        "worker": str(Families().get("fake-detect").worker),
        "params": {"delay_ms": 1},
        "inputs": {"classes": ["c1"], "weights": str(weights), "predict": [{"id": "a", "path": str(image)}]},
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
    assert len(read_lines(tmp_path / "out" / BOXES_FILE)) == 1
