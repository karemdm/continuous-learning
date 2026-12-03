"""The offline check of ano-anomalydino against the paper (tools/eval_anomaly.py), with no worker run."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if "eval_anomaly" not in sys.modules:
    spec = importlib.util.spec_from_file_location("eval_anomaly", ROOT / "tools" / "eval_anomaly.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["eval_anomaly"] = module
    spec.loader.exec_module(module)
eval_anomaly = sys.modules["eval_anomaly"]


def mvtec(root):
    """A tiny folder laid out like MVTec AD: one category, two Normal images, two test kinds."""
    for folder, count in (("train/bottle/good", 2), ("test/bottle/good", 2), ("test/bottle/crack", 1)):
        (root / folder).mkdir(parents=True)
        for number in range(count):
            Image.new("RGB", (8, 8)).save(root / folder / f"{number:03d}.png")
    (root / "test/bottle/good/notes.txt").write_text("not an image")
    (root / "train/lonely/good").mkdir(parents=True)  # no test folder: not a category
    return root


def test_categories_and_their_images(tmp_path):
    root = mvtec(tmp_path)
    assert eval_anomaly.categories_in(root) == ["bottle"]
    assert eval_anomaly.categories_in(tmp_path / "missing") == []
    category = eval_anomaly.read_category(root, "bottle")
    assert len(category.train) == 2
    assert [path.parent.name for path in category.test] == ["crack", "good", "good"]
    assert category.abnormal == [True, False, False]
    assert eval_anomaly.read_category(root, "missing").test == []


def test_pick_shots_is_seeded():
    train = [Path(f"{number}.png") for number in range(10)]
    assert eval_anomaly.pick_shots(train, 3, 1) == eval_anomaly.pick_shots(train, 3, 1)
    assert len(eval_anomaly.pick_shots(train, 30, 0)) == 10


def test_spec_of_names_the_worker_and_the_images(tmp_path):
    options = eval_anomaly.parse(["--data", str(tmp_path), "--weights", "w.safetensors"])
    spec = eval_anomaly.spec_of(
        "predict", [tmp_path / "a.png"], tmp_path / "out", options, tmp_path / "b.npz"
    )
    assert spec["family"] == "ano-anomalydino" and Path(spec["worker"]).name == "anomalydino.py"
    assert spec["params"] == {"resolution": 448, "k": 1, "foreground_mask": "auto"}
    assert spec["inputs"]["images"] == [{"id": "i00000", "path": str(tmp_path / "a.png")}]
    assert spec["inputs"]["bank"] == str(tmp_path / "b.npz")


def fake_worker(spec, folder, python):
    """Stand in for run.py: a defect image scores 1, a Normal one 0."""
    out = Path(spec["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    if spec["op"] == "fit":
        return {"foreground_mask": True}
    ids = [item["id"] for item in spec["inputs"]["images"]]
    scores = [1.0 if "crack" in item["path"] else 0.0 for item in spec["inputs"]["images"]]
    np.save(out / "image_scores.npy", np.asarray(scores, dtype=np.float32))
    (out / "ids.json").write_text(json.dumps(ids), encoding="utf-8")
    return {"images_per_second": 2.0}


def test_main_writes_the_table(tmp_path, monkeypatch, capsys):
    root = mvtec(tmp_path / "data")
    monkeypatch.setattr(eval_anomaly, "run_worker", fake_worker)
    out = tmp_path / "table.md"
    argv = ["--data", str(root), "--weights", "w", "--seeds", "2", "--work", str(tmp_path), "--out", str(out)]
    assert eval_anomaly.main(argv) == 0
    text = out.read_text(encoding="utf-8")
    assert "| bottle | 100.0 | yes | 2.00 |" in text
    assert "**100.0**" in text
    assert "bottle: 100.0" in capsys.readouterr().out


def test_run_worker_reads_the_done_line_or_fails(tmp_path):
    script = tmp_path / "worker.py"
    script.write_text(
        "import json\n"
        "print(json.dumps({'type': 'log'}))\n"
        "print(json.dumps({'type': 'done', 'result': {'a': 1}}))\n"
    )
    original = eval_anomaly.RUN_SCRIPT
    try:
        eval_anomaly.RUN_SCRIPT = script
        assert eval_anomaly.run_worker({"op": "fit"}, tmp_path, sys.executable) == {"a": 1}
        script.write_text("print('{}')\n")
        try:
            eval_anomaly.run_worker({"op": "fit"}, tmp_path, sys.executable)
        except RuntimeError as error:
            assert "fit failed" in str(error)
        else:
            raise AssertionError("no error")
    finally:
        eval_anomaly.RUN_SCRIPT = original
