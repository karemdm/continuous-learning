"""The FAKE anomaly worker of the tests: the contract of ``workers/anomalydino.py`` without torch.

It runs through ``run.py`` like the real one. Each image becomes a 4 x 4 grid of "patch tokens", the mean
colour of each cell of a 16 px thumbnail; a patch scores its distance to the nearest patch of the bank and an
image its largest patch. It writes the same files: ``bank.npz``, ``normal_scores.npy`` with
``normal_ids.json`` (leave one out, the group of each image left out), ``anomaly/<id>.npy``,
``image_scores.npy`` with ``ids.json``, and a global embedding per image (``normal_vectors.npy`` and
``vectors.npy``, the cells flattened and normalised). ``params`` knob of the tests: ``delay_ms`` (pause per
image of ``predict``, to cancel).
"""

import json
import time
from pathlib import Path

import _embedding
import numpy as np

SIDE = 16
CELLS = 4


def tokens(path):
    pixels = _embedding.prepare(path, SIDE, [0.5, 0.5, 0.5], [0.25, 0.25, 0.25], "bilinear")
    step = SIDE // CELLS
    cells = pixels.reshape(3, CELLS, step, CELLS, step).mean(axis=(2, 4))
    return cells.reshape(3, -1).T.astype(np.float32)


def vector(row):
    flat = row.reshape(-1)
    return flat / max(float(np.linalg.norm(flat)), 1e-6)


def nearest(query, bank):
    return np.min(np.linalg.norm(query[:, None, :] - bank[None, :, :], axis=2), axis=1)


class Family:
    def __init__(self, spec):
        inputs = spec.get("inputs") or {}
        self.params = spec.get("params") or {}
        self.images = list(inputs.get("images") or [])
        self.bank_path = inputs.get("bank")
        self.out_dir = Path(spec.get("out_dir") or "out")

    def read(self, session):
        read, rows = [], []
        for item in self.images:
            try:
                rows.append(tokens(item["path"]))
                read.append(item)
            except OSError:
                session.warning("bad_image", "cannot read", {"image": item["id"]})
        return read, rows

    def fit(self, session):
        read, rows = self.read(session)
        if not read:
            raise ValueError("no Normal image could be read")
        self.out_dir.mkdir(parents=True, exist_ok=True)
        ids = [str(item["id"]) for item in read]
        groups = [str(item.get("group") or item["id"]) for item in read]
        np.savez(self.out_dir / "bank.npz", tokens=np.concatenate(rows), ids=np.asarray(ids))
        np.save(
            self.out_dir / "normal_vectors.npy", np.asarray([vector(row) for row in rows], dtype=np.float16)
        )
        scores = []
        if len(set(groups)) >= 2:
            for index, row in enumerate(rows):
                others = [other for other, group in zip(rows, groups, strict=True) if group != groups[index]]
                scores.append(float(nearest(row, np.concatenate(others)).max()))
        np.save(self.out_dir / "normal_scores.npy", np.asarray(scores, dtype=np.float32))
        (self.out_dir / "normal_ids.json").write_text(json.dumps(ids if scores else []), encoding="utf-8")
        session.progress("bank", len(read), len(read))
        return {"normal_images": len(read), "grid": [CELLS, CELLS], "foreground_mask": False}

    def predict(self, session):
        bank = np.load(self.bank_path)["tokens"]
        read, rows = self.read(session)
        maps = self.out_dir / "anomaly"
        maps.mkdir(parents=True, exist_ok=True)
        scores = []
        for done, (item, row) in enumerate(zip(read, rows, strict=True)):
            if session.cancelled():
                break
            time.sleep(int(self.params.get("delay_ms", 0)) / 1000.0)
            heat = nearest(row, bank).reshape(CELLS, CELLS)
            np.save(maps / f"{item['id']}.npy", heat.astype(np.float16))
            scores.append(float(heat.max()))
            session.progress("score", done + 1, len(read))
        np.save(self.out_dir / "image_scores.npy", np.asarray(scores, dtype=np.float32))
        vectors = [vector(row) for row in rows[: len(scores)]]
        np.save(self.out_dir / "vectors.npy", np.asarray(vectors, dtype=np.float16).reshape(len(scores), -1))
        written = [item["id"] for item in read[: len(scores)]]
        (self.out_dir / "ids.json").write_text(json.dumps(written), encoding="utf-8")
        return {"scored": len(scores), "total": len(self.images)}
