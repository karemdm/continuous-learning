"""Shared fixtures and helpers of the tests in this folder."""

import json

import numpy as np
from PIL import Image

from continuous_learning.data.media.image_collect import collect


def write_mask(path, mode="L", size=(64, 48), values=(0, 255)):
    """Write a segmentation mask (a few distinct values) and return the path."""
    data = np.resize(np.array(values, dtype=np.uint8), size[0] * size[1]).reshape(size[1], size[0])
    if mode == "RGB":
        data = np.stack([data] * 3, axis=-1)
    image = Image.fromarray(data)
    if mode == "P":
        image = image.convert("P")
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return path


def names(items):
    return [item.name for item in items]


def codes(report):
    return {item.name: item.code for item in report.refused}


def import_files(store, pid, *paths, **kwargs):
    found = collect(list(paths))
    return store.ingest(pid, found.candidates, ignored=found.ignored, **kwargs)


def index_file(projects, pid):
    return json.loads((projects.path_of(pid) / "images.json").read_text(encoding="utf-8"))
