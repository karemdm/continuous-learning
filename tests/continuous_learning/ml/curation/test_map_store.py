from types import SimpleNamespace

import numpy as np
import pytest

from continuous_learning.data.groups import save_groups
from continuous_learning.ml.curation.map_store import (
    INSTANT,
    StoredMap,
    embedded_points,
    is_map_file,
    map_key,
    map_path,
    read_map,
    write_map,
)
from continuous_learning.ml.embeddings.embeddings import EmbeddingStore


def test_the_key_depends_on_the_extractor_and_the_set_but_not_the_order():
    assert map_key("fp", ["a", "b"]) == map_key("fp", ["b", "a"])
    assert map_key("fp", ["a", "b"]) != map_key("fp", ["a"]) != map_key("other", ["a"])


def test_the_map_and_instant_layout_files_are_told_apart_from_the_other_curation_files(tmp_path):
    for kind in ("map", INSTANT):
        assert is_map_file(map_path(tmp_path, "fp", kind).relative_to(tmp_path).parts)
    assert not is_map_file(("curation", "regions.json"))
    assert not is_map_file(("models", "map-fp.npz"))
    assert not is_map_file(("curation", "other-fp.npz"))


def test_a_map_is_written_and_read_back_and_a_damaged_one_reads_none(tmp_path):
    stored = StoredMap(
        "k1", ["a", "b"], np.array([[0, 1], [1, 0]], dtype=np.float32), np.array([0, 1]), "umap"
    )
    assert read_map(tmp_path, "fp") is None
    write_map(tmp_path, "fp", stored)
    found = read_map(tmp_path, "fp")
    assert found is not None and found.key == "k1" and found.ids == ["a", "b"] and found.method == "umap"
    assert np.array_equal(found.xy, stored.xy) and found.cluster.tolist() == [0, 1]
    assert found.clustering == "auto"  # a map made before the choice of method
    write_map(tmp_path, "fp", StoredMap("k1", ["a", "b"], stored.xy, stored.cluster, "umap", "ward:6"))
    assert read_map(tmp_path, "fp").clustering == "ward:6"
    map_path(tmp_path, "fp").write_bytes(b"not a map")
    assert read_map(tmp_path, "fp") is None


def test_a_failed_write_keeps_the_previous_map_and_leaves_no_partial_file(tmp_path, monkeypatch):
    xy = np.array([[0, 1]], dtype=np.float32)
    write_map(tmp_path, "fp", StoredMap("old", ["a"], xy, np.array([0]), "umap"))

    def broken(*args, **kwargs):
        raise OSError("disk error")

    monkeypatch.setattr(np, "savez", broken)
    with pytest.raises(OSError, match="disk error"):
        write_map(tmp_path, "fp", StoredMap("new", ["a"], xy, np.array([0]), "umap"))
    monkeypatch.undo()
    assert read_map(tmp_path, "fp").key == "old"
    assert [item.name for item in map_path(tmp_path, "fp").parent.iterdir()] == ["map-fp.npz"]


def test_the_points_are_the_active_images_that_have_a_vector(tmp_path):
    root = tmp_path / "ws"
    folder = root / "projects" / "p1"
    folder.mkdir(parents=True)
    vectors = np.eye(3, dtype=np.float32)
    EmbeddingStore(root, "fp1").add(["a", "b", "c"], vectors)
    images = SimpleNamespace(
        projects=SimpleNamespace(path_of=lambda _: folder, workspace=SimpleNamespace(root=root)),
        active=lambda _: {"a": None, "c": None, "z": None},
    )
    assert embedded_points(images, "p1") is None  # no groups yet: nothing embedded
    save_groups(folder, "fp1", 0.95, {"a": "a", "b": "b", "c": "c"})
    points = embedded_points(images, "p1")
    assert points is not None and points.ids == ["a", "c"] and points.key == map_key("fp1", ["a", "c"])
