"""Shared helpers of the embedding tests: unit vectors, angles and clustered points."""

import numpy as np


def unit(rows):
    rows = np.asarray(rows, dtype=np.float64)
    return (rows / np.linalg.norm(rows, axis=1, keepdims=True)).astype(np.float32)


def angles(degrees, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    radians = np.radians(np.asarray(degrees, dtype=float) + noise * rng.normal(size=len(degrees)))
    return unit(np.stack([np.cos(radians), np.sin(radians)], axis=1))


def clusters(per_class, classes=3, dim=12, spread=0.25, seed=1):
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(classes, dim))
    names = [f"c{number}" for number in range(classes) for _ in range(per_class)]
    rows = np.repeat(centres, per_class, axis=0) + spread * rng.normal(size=(classes * per_class, dim))
    return unit(rows), names
