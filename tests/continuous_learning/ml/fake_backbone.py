"""The FAKE backbone of the tests: the worker contract of ``backbone.py`` without torch and without weights.

It runs through ``run.py`` like the real one (so ``_embedding`` is a neighbour on ``sys.path``) and uses the
same loop; its network is a 4 x 4 average pooling of the normalised input, so two near-identical pictures give
near-identical vectors and different pictures differ. The model name ``slow`` makes each batch take 0.3 s, to
test the cancel.
"""

import time
from pathlib import Path

import _embedding
import numpy as np

GRID = 4
SLOW_SECONDS = 0.3


class Family:
    def __init__(self, spec):
        component = spec["component"]
        params = spec.get("params") or {}
        self.size = int(component["size"])
        self.mean = component["mean"]
        self.std = component["std"]
        self.interpolation = component.get("interpolation", "bicubic")
        self.dim = int(component["dim"])
        self.batch_size = int(params.get("batch_size", 2))
        self.segment_size = int(params.get("segment_size", 4))
        self.views = int(params.get("views", 1))
        self.delay = SLOW_SECONDS if component.get("model") == "slow" else 0.0
        self.out_dir = Path(spec.get("out_dir") or "out")
        self.images = list((spec.get("inputs") or {}).get("images") or [])

    def encode(self, batch):
        if self.delay:
            time.sleep(self.delay)
        count, size = batch.shape[0], batch.shape[2]
        cell = size // GRID
        pooled = batch.reshape(count, 3, GRID, cell, GRID, cell).mean(axis=(3, 5)).reshape(count, -1)
        return _embedding.normalise(pooled + 1e-3)

    def encode_batch(self, batch):
        return _embedding.encode_views(self.encode, batch, self.views)

    def prepare(self, path):
        return _embedding.prepare(path, self.size, self.mean, self.std, self.interpolation)

    def embed(self, session):
        writer = _embedding.SegmentWriter(self.out_dir, session, self.segment_size)
        result = _embedding.embed_images(
            self.images, self.encode_batch, self.prepare, session, writer, self.batch_size
        )
        return {**result, "load_seconds": 0.0, "dim": self.dim, "device": "cpu"}

    def self_check(self, session):
        vectors = self.encode(np.zeros((1, 3, self.size, self.size), dtype=np.float32))
        return {"ok": vectors.shape == (1, self.dim), "dim": self.dim, "checks": ["shape"]}
