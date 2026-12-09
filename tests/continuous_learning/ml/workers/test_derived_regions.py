import importlib.util
import io
import json
import sys
from pathlib import Path

import numpy as np

from continuous_learning.ml.catalog.families import Families, resolve_params
from continuous_learning.ml.core.runner import RUN_SCRIPT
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


worker = load_worker("derived_regions")
CLASS_MAP = {"c001": "s1", "c002": "s2"}


def source_spec(folder, classes=("s1", "s2")):
    """The ``predict`` spec of ``fake-semantic`` on a mean box per class."""
    weights = folder / "fake.json"
    folder.mkdir(parents=True, exist_ok=True)
    model = {
        "s1": {"bbox": [0.0, 0.0, 0.5, 0.5], "n": 1},
        "s2": {"bbox": [0.5, 0.5, 0.5, 0.5], "n": 1},
    }
    weights.write_text(json.dumps({"classes": model}), encoding="utf-8")
    family = Families().get("fake-semantic")
    return {
        "worker": str(family.worker),
        "op": "predict",
        "seed": 0,
        "params": resolve_params(family, {}, "cpu"),
        "inputs": {"classes": list(classes), "weights": str(weights)},
    }


def defaults():
    return resolve_params(Families().get("det-derived-regions"), {}, "cpu")


def test_the_manifest_declares_a_derived_family_of_boxes_with_no_network():
    family = Families().get("det-derived-regions")
    assert (family.functionality, family.approach, family.produces) == ("detection", "derived", ("boxes",))
    assert family.components == () and family.operations["predict"]["where"] == "worker"
    assert family.needs["data"] == ["boxes"]


def test_the_defaults_cut_at_half_and_keep_pieces_of_a_tenth_of_a_percent():
    params = defaults()
    assert (params["region_threshold"], params["min_area"], params["morphology"]) == (0.5, 0.001, "none")


def test_fit_and_predict_give_the_boxes_of_the_source_maps(detection_contract, tmp_path):
    contract = detection_contract
    validation = contract.write_images(tmp_path / "validation", 2, start=10)
    targets = contract.write_images(tmp_path / "predict", 3, start=20)
    spec = contract.build_spec(
        tmp_path,
        defaults(),
        validation=validation,
        predict=targets,
        class_map=CLASS_MAP,
        source=source_spec(tmp_path / "src"),
    )
    result = worker.Family(spec).fit(contract.session()[0])
    assert result["trained"] is True and result["skipped"] == [] and result["boxes"] > 0
    assert (tmp_path / "out" / "weights" / "derived.json").is_file()
    found = contract.read_output(tmp_path, "boxes.jsonl", targets)
    assert set(found) == {item["id"] for item in targets}
    held = contract.read_output(tmp_path, "validation.boxes.jsonl", validation)
    assert set(held) == {item["id"] for item in validation}
    train = contract.write_images(tmp_path / "train", 4)
    assert len(contract.read_output(tmp_path, "support.boxes.jsonl", train)) == 4
    for boxes in found.values():
        first = [box for box in boxes if box.class_id == "c001"]
        assert first and all(box.bbox[0] < 0.25 and box.bbox[1] < 0.25 and box.score > 0.5 for box in first)
        assert {box.class_id for box in boxes} <= {"c001", "c002"}
    again = tmp_path / "again"
    predict = {**spec, "op": "predict", "out_dir": str(again / "out")}
    predict["inputs"] = {
        "classes": ["c001", "c002"],
        "class_map": CLASS_MAP,
        "source": source_spec(tmp_path / "src"),
        "predict": targets,
    }
    worker.Family(predict).predict(contract.session()[0])
    assert contract.read_output(again, "boxes.jsonl", targets) == found


def test_a_class_without_a_region_namesake_gets_no_box(detection_contract, tmp_path):
    contract = detection_contract
    targets = contract.write_images(tmp_path / "predict", 2, start=20)
    spec = contract.build_spec(
        tmp_path, defaults(), predict=targets, class_map={"c001": "s1"}, source=source_spec(tmp_path / "src")
    )
    worker.Family(spec).fit(contract.session()[0])
    found = contract.read_output(tmp_path, "boxes.jsonl", targets)
    assert {box.class_id for boxes in found.values() for box in boxes} == {"c001"}


def test_every_box_scores_at_least_the_region_threshold(detection_contract, tmp_path):
    contract = detection_contract
    targets = contract.write_images(tmp_path / "predict", 3, start=20)
    scores = []
    for number, threshold in enumerate((0.5, 0.95)):
        folder = tmp_path / f"run{number}"
        spec = contract.build_spec(
            folder,
            {**defaults(), "region_threshold": threshold},
            predict=targets,
            class_map=CLASS_MAP,
            source=source_spec(tmp_path / "src"),
        )
        worker.Family(spec).fit(contract.session()[0])
        found = contract.read_output(folder, "boxes.jsonl", targets)
        scores.append([box.score for boxes in found.values() for box in boxes])
        assert all(score >= threshold for score in scores[-1])
    assert scores[0]


def test_two_runs_with_the_same_inputs_give_the_same_boxes(detection_contract, tmp_path):
    contract = detection_contract
    targets = contract.write_images(tmp_path / "predict", 3, start=20)
    runs = []
    for name in ("one", "two"):
        spec = contract.build_spec(
            tmp_path / name,
            defaults(),
            predict=targets,
            class_map=CLASS_MAP,
            source=source_spec(tmp_path / "src"),
        )
        worker.Family(spec).fit(contract.session()[0])
        found = contract.read_output(tmp_path / name, "boxes.jsonl", targets)
        runs.append([[(*box.bbox, box.score) for box in found[item["id"]]] for item in targets])
    for first, second in zip(*runs, strict=True):
        assert np.allclose(np.array(first), np.array(second))


def test_a_cancel_reports_the_training_as_not_done(detection_contract, tmp_path):
    contract = detection_contract
    targets = contract.write_images(tmp_path / "predict", 2, start=20)
    spec = contract.build_spec(
        tmp_path, defaults(), predict=targets, class_map=CLASS_MAP, source=source_spec(tmp_path / "src")
    )
    cancelled, _ = contract.session()
    cancelled.request_cancel()
    assert worker.Family(spec).fit(cancelled)["trained"] is False


def test_self_check_passes():
    result = worker.Family({"params": defaults()}).self_check(Session("j1", io.StringIO()))
    assert result["ok"] is True


ANOMALY_SOURCE = '''
from pathlib import Path

import numpy as np


class Family:
    """An anomaly family that writes a hot block in the top left of every map."""

    def __init__(self, spec):
        self.spec = spec

    def predict(self, session):
        folder = Path(self.spec["out_dir"]) / "anomaly"
        folder.mkdir(parents=True, exist_ok=True)
        for image in self.spec["inputs"]["images"]:
            grid = np.full((4, 4), 0.1, dtype=np.float16)
            grid[:2, :2] = 0.9
            np.save(folder / (image["id"] + ".npy"), grid)
        return {"skipped": []}
'''


def anomaly_spec(folder):
    """The ``predict`` spec of an anomaly family whose maps are 0.1 with a 0.9 block in the top left."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "ano_source.py").write_text(ANOMALY_SOURCE, encoding="utf-8")
    return {
        "worker": str(folder / "ano_source.py"),
        "op": "predict",
        "seed": 0,
        "params": {},
        "inputs": {"bank": str(folder / "bank.npz")},
    }


def test_the_manifest_asks_where_the_maps_come_from():
    family = Families().get("det-derived-regions")
    assert family.params["properties"]["source"]["enum"] == ["auto", "regions", "anomaly"]
    assert defaults()["source"] == "auto"


def test_an_anomaly_source_gives_one_box_per_blob_above_its_threshold(detection_contract, tmp_path):
    contract = detection_contract
    targets = contract.write_images(tmp_path / "predict", 3, start=20)
    spec = contract.build_spec(
        tmp_path,
        defaults(),
        predict=targets,
        class_map={"c001": "abnormal"},
        source=anomaly_spec(tmp_path / "src"),
        anomaly={"median": 0.1, "threshold": 0.5},
    )
    result = worker.Family(spec).fit(contract.session()[0])
    assert result["trained"] is True and result["skipped"] == [] and result["boxes"] > 0
    found = contract.read_output(tmp_path, "boxes.jsonl", targets)
    assert set(found) == {item["id"] for item in targets}
    for boxes in found.values():
        assert len(boxes) == 1 and boxes[0].class_id == "c001"
        assert tuple(boxes[0].bbox) == (0.0, 0.0, 0.5, 0.5) and boxes[0].score > 0.9
    predict = {**spec, "op": "predict", "out_dir": str(tmp_path / "again" / "out")}
    predict["inputs"] = {
        "classes": ["c001", "c002"],
        "class_map": {"c001": "abnormal"},
        "source": anomaly_spec(tmp_path / "src"),
        "anomaly": {"median": 0.1, "threshold": 0.5},
        "predict": targets,
    }
    worker.Family(predict).predict(contract.session()[0])
    assert contract.read_output(tmp_path / "again", "boxes.jsonl", targets) == found


def test_a_map_below_the_threshold_of_its_version_gives_no_box(detection_contract, tmp_path):
    contract = detection_contract
    targets = contract.write_images(tmp_path / "predict", 2, start=20)
    spec = contract.build_spec(
        tmp_path,
        defaults(),
        predict=targets,
        class_map={"c001": "abnormal"},
        source=anomaly_spec(tmp_path / "src"),
        anomaly={"median": 0.1, "threshold": 1.5},  # the hot block (0.9) is under 0.5 of the scale
    )
    assert worker.Family(spec).fit(contract.session()[0])["boxes"] == 0


def test_the_manifest_drops_fragments_of_an_anomaly_map_by_default():
    params = defaults()
    assert params["min_relative_area"] == 0.15


def fragments_spec(folder):
    """An anomaly source whose maps have a block of 4 cells and a lone cell far from it."""
    spec = anomaly_spec(folder)
    path = Path(spec["worker"])
    path.write_text(
        path.read_text(encoding="utf-8").replace(
            "grid[:2, :2] = 0.9", "grid[:2, :2] = 0.9\n            grid[3, 3] = 0.9"
        ),
        encoding="utf-8",
    )
    return spec


def fragment_boxes(contract, tmp_path, relative):
    targets = contract.write_images(tmp_path / "predict", 2, start=20)
    spec = contract.build_spec(
        tmp_path,
        {**defaults(), "min_relative_area": relative},
        predict=targets,
        class_map={"c001": "abnormal"},
        source=fragments_spec(tmp_path / "src"),
        anomaly={"median": 0.1, "threshold": 0.5},
    )
    worker.Family(spec).fit(contract.session()[0])
    return contract.read_output(tmp_path, "boxes.jsonl", targets)


def test_a_fragment_smaller_than_the_share_of_the_largest_blob_is_dropped(detection_contract, tmp_path):
    kept = fragment_boxes(detection_contract, tmp_path / "all", 0.0)
    assert all(len(boxes) == 2 for boxes in kept.values())
    dropped = fragment_boxes(detection_contract, tmp_path / "some", 0.5)
    assert all(len(boxes) == 1 and tuple(boxes[0].bbox) == (0.0, 0.0, 0.5, 0.5) for boxes in dropped.values())
