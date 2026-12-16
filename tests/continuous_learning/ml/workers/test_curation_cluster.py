import importlib
import sys
import types

import numpy as np
import pytest

MODULE = "continuous_learning.ml.workers.curation_cluster"


class Session:
    def __init__(self):
        self.seen = []

    def progress(self, phase, done, total):
        self.seen.append((phase, done, total))


class FakeModel:
    calls = []

    def __init__(self, **options):
        FakeModel.calls.append((type(self).__name__, options))

    def fit_predict(self, data):
        return np.arange(len(data)) % 3 - 1


class HDBSCAN(FakeModel):
    pass


class AgglomerativeClustering(FakeModel):
    pass


def load_worker(monkeypatch):
    """Import the worker with ``sklearn.cluster`` replaced by fakes (the test environment lacks it)."""
    fake = types.SimpleNamespace(HDBSCAN=HDBSCAN, AgglomerativeClustering=AgglomerativeClustering)
    monkeypatch.setitem(sys.modules, "sklearn", types.SimpleNamespace(cluster=fake))
    monkeypatch.setitem(sys.modules, "sklearn.cluster", fake)
    monkeypatch.delitem(sys.modules, MODULE, raising=False)
    return importlib.import_module(MODULE)


def spec(folder, **params):
    return {"params": params, "inputs": {"vectors": str(folder / "v.npy"), "labels": str(folder / "l.npy")}}


def test_the_worker_runs_hdbscan_or_ward_and_writes_the_labels(tmp_path, monkeypatch):
    worker = load_worker(monkeypatch)
    FakeModel.calls.clear()
    np.save(tmp_path / "v.npy", np.arange(60, dtype=np.float32).reshape(20, 3))
    session = Session()
    result = worker.Family(spec(tmp_path, method="hdbscan", min_cluster_size=7)).cluster(session)
    assert result == {"method": "hdbscan", "count": 20}
    assert np.load(tmp_path / "l.npy").tolist()[:4] == [-1, 0, 1, -1]
    worker.Family(spec(tmp_path, method="ward", k=40)).cluster(session)
    assert FakeModel.calls == [
        ("HDBSCAN", {"min_cluster_size": 7}),
        ("AgglomerativeClustering", {"n_clusters": 10, "linkage": "ward"}),
    ]
    assert session.seen[:2] == [("cluster", 0, 1), ("cluster", 1, 1)]


def test_without_scikit_learn_the_worker_does_not_load(monkeypatch):
    monkeypatch.setitem(sys.modules, "sklearn", None)
    monkeypatch.setitem(sys.modules, "sklearn.cluster", None)
    monkeypatch.delitem(sys.modules, MODULE, raising=False)
    with pytest.raises(ImportError):
        importlib.import_module(MODULE)


def test_hdbscan_takes_the_k_the_app_sends_as_none(tmp_path, monkeypatch):
    worker = load_worker(monkeypatch)
    np.save(tmp_path / "v.npy", np.arange(60, dtype=np.float32).reshape(20, 3))
    result = worker.Family(spec(tmp_path, method="hdbscan", k=None)).cluster(Session())
    assert result["method"] == "hdbscan"
