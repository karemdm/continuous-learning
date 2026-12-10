"""The FAKE trainer of the tests: the worker contract of ``workers/finetune.py`` without torch.

It runs through ``run.py`` like the real one. "Training" keeps the mean colour of each class (an 8 x 8
thumbnail); a score is the softmax of minus the distance to each mean. It writes the same files: the
``weights/model.pt`` (here a NumPy file), ``validation.npy`` / ``scores.npy`` with their ids. ``params``
knobs of the tests: ``delay_ms`` (pause per epoch, to cancel), ``fail`` (raise during the training),
``fits`` (the most images per batch that fit: a larger ``batch_size`` is halved with a ``batch_reduced``
warning, as ``_memory.Batches`` does).
"""

import json
import time
from pathlib import Path

import _embedding
import numpy as np

SIDE = 8


def thumbnail(path):
    return _embedding.prepare(path, SIDE, [0.5, 0.5, 0.5], [0.25, 0.25, 0.25], "bilinear").reshape(-1)


def softmax(values):
    values = values - values.max(axis=1, keepdims=True)
    exp = np.exp(values)
    return (exp / exp.sum(axis=1, keepdims=True)).astype(np.float32)


class Family:
    def __init__(self, spec):
        self.params = spec.get("params") or {}
        self.inputs = spec.get("inputs") or {}
        self.classes = list(self.inputs.get("classes") or [])
        self.out_dir = Path(spec.get("out_dir") or "out")

    def score(self, means, items, session):
        ids, rows = [], []
        for item in items:
            try:
                rows.append(thumbnail(item["path"]))
                ids.append(item["id"])
            except OSError:
                session.warning("bad_image", "cannot read", {"image": item["id"]})
        if not rows:
            return ids, np.zeros((0, len(self.classes)), dtype=np.float32)
        distance = np.linalg.norm(np.stack(rows)[:, None, :] - means[None], axis=2)
        return ids, softmax(-distance)

    def write(self, name, ids, scores):
        self.out_dir.mkdir(parents=True, exist_ok=True)
        np.save(self.out_dir / f"{name}.npy", scores)
        (self.out_dir / f"{name}.ids.json").write_text(json.dumps(ids), encoding="utf-8")

    def fit(self, session):
        if self.params.get("fail"):
            raise RuntimeError("the fake training failed")
        train = self.inputs.get("train") or []
        rows = np.stack([thumbnail(item["path"]) for item in train])
        labels = np.array([self.classes.index(item["label"]) for item in train])
        means = np.stack([rows[labels == index].mean(axis=0) for index in range(len(self.classes))])
        epochs = int(self.params.get("epochs", 2))
        self.halve(session)
        history = []
        for epoch in range(1, epochs + 1):
            if session.cancelled():
                return {"epochs_run": len(history), "history": history, "trained": False}
            time.sleep(int(self.params.get("delay_ms", 0)) / 1000.0)
            metrics = {"loss": round(1.0 / epoch, 4), "val_macro_f1": 0.5 + epoch / 100, "seconds": 0.0}
            history.append({"epoch": epoch, **metrics})
            session.epoch(epoch, epochs, metrics)
            session.progress("train", epoch, epochs)
        weights = self.out_dir / "weights" / "model.pt"
        weights.parent.mkdir(parents=True, exist_ok=True)
        with weights.open("wb") as handle:
            np.save(handle, means)
        valid_ids, valid_scores = self.score(means, self.inputs.get("validation") or [], session)
        self.write("validation", valid_ids, valid_scores)
        ids, scores = self.score(means, self.inputs.get("predict") or [], session)
        self.write("scores", ids, scores)
        return {
            "epochs_run": epochs,
            "best_epoch": epochs,
            "history": history,
            "validation": {"macro_f1": 1.0, "accuracy": 1.0, "n": len(valid_ids)},
            "trained": True,
            "train_seconds": 0.1,
            "predict_seconds": 0.1,
            "torch": "fake",
            "timm": "fake",
        }

    def halve(self, session):
        asked = size = int(self.params.get("batch_size", 16))
        fits = int(self.params.get("fits", 0))
        while fits and size > max(1, fits):
            size = max(1, size // 2)
            session.warning("batch_reduced", f"{size} images per batch", {"batch_size": size, "asked": asked})

    def load(self):
        with Path(self.inputs["weights"]).open("rb") as handle:
            return np.load(handle)

    def predict(self, session):
        ids, scores = self.score(self.load(), self.inputs.get("predict") or [], session)
        self.write("scores", ids, scores)
        return {"predicted": len(ids)}

    def export(self, session):
        self.load()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / "model.onnx").write_bytes(b"fake onnx")
        return {"file": "model.onnx", "bytes": 9, "opset": 17, "check": "skipped", "check_reason": "fake"}
