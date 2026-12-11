import importlib
import sys
import types

import numpy as np
import pytest

MODULE = "continuous_learning.ml.workers.curation_umap"


def load_worker(monkeypatch, fake):
    """Import the worker with ``umap`` replaced by a fake (the test environment does not have it)."""
    monkeypatch.setitem(sys.modules, "umap", fake)
    monkeypatch.delitem(sys.modules, MODULE, raising=False)
    return importlib.import_module(MODULE)


class Session:
    def __init__(self):
        self.seen = []

    def progress(self, phase, done, total):
        self.seen.append((phase, done, total))


def spec(folder, **params):
    return {
        "seed": 3,
        "params": params,
        "inputs": {"vectors": str(folder / "v.npy"), "coords": str(folder / "c.npy")},
    }


def test_the_worker_runs_umap_with_the_cosine_metric_and_the_seed_and_writes_the_coordinates(
    tmp_path, monkeypatch
):
    calls = {}

    class FakeUmap:
        def __init__(self, **options):
            calls.update(options)

        def fit_transform(self, data):
            return data[:, :2] * 2

    curation_umap = load_worker(monkeypatch, types.SimpleNamespace(UMAP=FakeUmap))
    np.save(tmp_path / "v.npy", np.arange(60, dtype=np.float32).reshape(20, 3))
    session = Session()
    result = curation_umap.Family(spec(tmp_path, n_neighbors=50, min_dist=0.2)).project(session)
    assert result == {"method": "umap", "count": 20}
    assert calls == {
        "n_components": 2,
        "n_neighbors": 19,
        "min_dist": 0.2,
        "metric": "cosine",
        "random_state": 3,
    }
    assert np.load(tmp_path / "c.npy").shape == (20, 2)
    assert session.seen == [("umap", 0, 1), ("umap", 1, 1)]


def test_without_umap_the_worker_does_not_load(monkeypatch):
    monkeypatch.setitem(sys.modules, "umap", None)
    monkeypatch.delitem(sys.modules, MODULE, raising=False)
    with pytest.raises(ImportError):
        importlib.import_module(MODULE)
