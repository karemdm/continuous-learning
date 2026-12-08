"""Contract of the embedding cache: incremental, atomic, keyed by (image hash, extractor fingerprint)."""

import json
import os
import threading

import numpy as np
import pytest

from continuous_learning.ml.embeddings.embeddings import STALE_SECONDS, EmbeddingStore, drop_everywhere


def unit(count, dim=8, seed=0):
    vectors = np.random.default_rng(seed).standard_normal((count, dim)).astype(np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def test_an_empty_cache_has_nothing_and_everything_is_missing(tmp_path):
    store = EmbeddingStore(tmp_path, "fp1")
    assert store.ids() == set()
    assert store.missing(["a", "b", "a"]) == ["a", "b"]
    ids, vectors = store.load()
    assert ids == [] and vectors.shape == (0, 0)
    stats = store.stats()
    assert (stats.vectors, stats.segments, stats.bytes, stats.dim) == (0, 0, 0, None)
    assert store.description() is None
    assert store.prune() == 0


def test_segments_add_up_and_missing_is_incremental(tmp_path):
    store = EmbeddingStore(tmp_path, "fp1")
    first, second = unit(3, seed=1), unit(2, seed=2)
    assert store.add(["a", "b", "c"], first) == 3
    assert store.missing(["a", "b", "c", "d", "e"]) == ["d", "e"]
    assert store.add(["d", "e"], second) == 2
    assert store.missing(["a", "e"]) == []
    ids, vectors = store.load(["e", "a", "zz"])
    assert ids == ["e", "a"]
    assert np.allclose(vectors, np.stack([second[1], first[0]]))
    stats = store.stats()
    assert (stats.vectors, stats.segments, stats.dim) == (5, 2, 8) and stats.bytes > 0
    assert store.add([], np.zeros((0, 8), dtype=np.float32)) == 0


def test_two_fingerprints_never_share_vectors(tmp_path):
    EmbeddingStore(tmp_path, "fp1").add(["a"], unit(1))
    assert EmbeddingStore(tmp_path, "fp2").missing(["a"]) == ["a"]


def test_the_description_is_written_once(tmp_path):
    store = EmbeddingStore(tmp_path, "fp1")
    store.describe({"size": 224})
    store.describe({"size": 448})
    assert store.description()["size"] == 224


@pytest.mark.parametrize(
    ("ids", "vectors", "reason"),
    [
        (["a"], np.zeros((2, 8), dtype=np.float32), "shape"),
        (["a"], unit(1).astype(np.float64), "dtype"),
        (["a", "a"], unit(2), "repeats"),
        (["a"], np.full((1, 8), np.nan, dtype=np.float32), "finite"),
        (["a"], np.ones((1, 8), dtype=np.float32), "normalised"),
        (["a"], unit(1, dim=4), "dim"),
    ],
)
def test_a_bad_segment_is_refused_and_writes_nothing(tmp_path, ids, vectors, reason):
    store = EmbeddingStore(tmp_path, "fp1")
    store.add(["z"], unit(1))
    before = sorted(path.name for path in store.folder.iterdir())
    with pytest.raises(ValueError, match=reason):
        store.add(ids, vectors)
    assert sorted(path.name for path in store.folder.iterdir()) == before


def test_vectors_without_their_commit_do_not_count_and_are_pruned_when_stale(tmp_path):
    store = EmbeddingStore(tmp_path, "fp1")
    store.add(["a"], unit(1))
    np.save(store.folder / "s99.npy", unit(1))  # a crash between the vectors and the commit
    (store.folder / "s98.npy.tmp").write_bytes(b"half")
    (store.folder / "s97.json").write_text("{", encoding="utf-8")  # a damaged commit is skipped
    assert store.ids() == {"a"}
    assert store.prune() == 0  # too recent: may be a write in progress
    old = store.folder.stat().st_mtime - STALE_SECONDS - 10
    for name in ("s99.npy", "s98.npy.tmp"):
        os.utime(store.folder / name, (old, old))
    assert store.prune() == 2
    assert store.ids() == {"a"} and store.load()[1].shape == (1, 8)


def test_a_commit_without_its_vectors_is_ignored(tmp_path):
    store = EmbeddingStore(tmp_path, "fp1")
    store.folder.mkdir(parents=True)
    (store.folder / "s1.json").write_text(json.dumps({"format_version": 1, "ids": ["a"], "dim": 8}))
    assert store.ids() == set()


def test_adopt_takes_a_segment_written_by_a_worker(tmp_path):
    store = EmbeddingStore(tmp_path / "ws", "fp1")
    np.save(tmp_path / "seg.npy", unit(2))
    (tmp_path / "seg.ids.json").write_text(json.dumps(["a", "b"]))
    assert store.adopt(tmp_path / "seg.npy", tmp_path / "seg.ids.json") == 2
    assert store.ids() == {"a", "b"}
    (tmp_path / "bad.ids.json").write_text(json.dumps({"a": 1}))
    with pytest.raises(ValueError):
        store.adopt(tmp_path / "seg.npy", tmp_path / "bad.ids.json")
    with pytest.raises(ValueError):
        store.adopt(tmp_path / "missing.npy", tmp_path / "seg.ids.json")


def test_two_lanes_can_add_at_once(tmp_path):
    stores = [EmbeddingStore(tmp_path, "fp1"), EmbeddingStore(tmp_path, "fp1")]
    threads = [
        threading.Thread(target=stores[n % 2].add, args=([f"i{n}"], unit(1, seed=n))) for n in range(20)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert stores[0].stats().vectors == 20


def test_dropping_images_deletes_whole_segments_and_rewrites_the_others(tmp_path):
    store = EmbeddingStore(tmp_path, "fp1")
    first, second = unit(3, seed=1), unit(2, seed=2)
    store.add(["a", "b", "c"], first)
    store.add(["d", "e"], second)
    assert store.drop(["d", "e", "zz"]) == 2  # a whole segment goes
    assert store.stats().segments == 1
    assert store.drop(["b"]) == 1  # the segment is rewritten without it
    ids, vectors = store.load()
    assert sorted(ids) == ["a", "c"]
    assert np.allclose(vectors[ids.index("c")], first[2])
    assert store.missing(["a", "b", "d"]) == ["b", "d"]
    assert store.stats().segments == 1 and not list(store.folder.glob("*.tmp"))
    assert store.drop(["b"]) == 0


def test_dropping_leaves_a_segment_that_cannot_be_deleted(tmp_path, monkeypatch):
    store = EmbeddingStore(tmp_path, "fp1")
    store.add(["a", "b"], unit(2))
    (old,) = store.folder.glob("s*.json")
    real = type(old).unlink

    def locked(path, missing_ok=False):
        if path == old:
            raise PermissionError(path)
        real(path, missing_ok=missing_ok)

    monkeypatch.setattr(type(old), "unlink", locked)
    assert store.drop(["a"]) == 0
    monkeypatch.undo()
    assert sorted(store.ids()) == ["a", "b"] and store.stats().segments == 1


def test_dropping_everywhere_visits_every_extractor(tmp_path):
    for name in ("fp1", "fp2"):
        EmbeddingStore(tmp_path, name).add(["a", "b"], unit(2))
    assert drop_everywhere(tmp_path, ["a"]) == 2
    assert drop_everywhere(tmp_path, []) == 0
    assert EmbeddingStore(tmp_path, "fp1").ids() == {"b"}
    assert drop_everywhere(tmp_path / "nowhere", ["a"]) == 0
