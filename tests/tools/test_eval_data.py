"""The data of the offline evaluations (tools/eval_data.py)."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from continuous_learning.ml.embeddings import EmbeddingStore

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
SPEC = importlib.util.spec_from_file_location("eval_data", ROOT / "tools" / "eval_data.py")
assert SPEC is not None and SPEC.loader is not None
eval_data = importlib.util.module_from_spec(SPEC)
sys.modules["eval_data"] = eval_data
SPEC.loader.exec_module(eval_data)


def clusters(per_class=12, classes=3, dim=16, seed=0):
    """Unit vectors around one random centre per class, and their classes."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(classes, dim))
    rows, truth = [], []
    for index in range(classes):
        rows.append(centres[index] + 0.6 * rng.normal(size=(per_class, dim)))
        truth.extend([f"c{index}"] * per_class)
    vectors = np.concatenate(rows).astype(np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True), truth


def test_the_true_class_is_the_folder_of_the_import():
    assert eval_data.true_class("C:\\data\\weather\\rain\\a.jpg") == "rain"
    assert eval_data.true_class("/data/weather/snow/b.png") == "snow"
    assert eval_data.true_class("C:\\data\\tiles\\MT_Crack\\Imgs\\c.jpg") == "MT_Crack"


def test_the_reference_keeps_near_duplicates_together_and_the_support_has_k_per_class():
    groups = ["g1", "g1", "g2", "g3", "g3", "g4", "g5", "g6", "g7", "g8"]
    test = eval_data.split_groups(groups, seed=3)
    assert test[0] == test[1] and test[3] == test[4]
    assert 0 < test.sum() < len(groups)
    assert np.array_equal(test, eval_data.split_groups(groups, seed=3))
    truth = ["a", "a", "a", "b", "b", "b", "c"]
    support = eval_data.pick_support(truth, np.arange(7), 2, seed=0)
    picked = [truth[row] for row in support]
    assert picked.count("a") == 2 and picked.count("b") == 2 and picked.count("c") == 1


def test_a_project_is_read_with_its_embeddings_and_true_classes(tmp_path, capsys):
    vectors, truth = clusters(per_class=3)
    ids = [f"{index:016x}" for index in range(len(truth))]
    project = tmp_path / "projects" / "p0001"
    project.mkdir(parents=True)
    (project / "project.json").write_text(json.dumps({"name": "Weather"}), encoding="utf-8")
    images = {
        image_id: {"source": f"/data/{name}/{image_id}.jpg"}
        for image_id, name in zip(ids, truth, strict=True)
    }
    (project / "images.json").write_text(json.dumps({"images": images}), encoding="utf-8")
    EmbeddingStore(tmp_path, "fp1").add(ids[:-1], vectors[:-1])
    data = eval_data.load_project(tmp_path, "p0001")
    assert (
        data.name == "Weather" and len(data.ids) == len(ids) - 1
    )  # an image without an embedding is left out
    assert data.truth == truth[:-1] and len(data.groups) == len(data.ids)
    EmbeddingStore(tmp_path, "fp2").add(ids[:1], vectors[:1])
    with pytest.raises(ValueError):
        eval_data.find_extractor(tmp_path)
    assert eval_data.find_extractor(tmp_path, "fp2") == "fp2"
    out = tmp_path / "table.md"
    eval_data.write_table(out, ["| a |", "|---|"])
    assert out.read_text(encoding="utf-8") == "| a |\n|---|\n" and "| a |" in capsys.readouterr().out
