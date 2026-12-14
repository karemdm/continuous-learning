from types import SimpleNamespace

import numpy as np
import pytest

from continuous_learning.core.errors_ml import ComponentNotFound
from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.embeddings.embeddings import EmbeddingStore
from continuous_learning.ml.search.text_cache import write_text_vector
from continuous_learning.ml.search.text_report import choose_backbone, rank, search, search_options
from continuous_learning.ml.search.towers import default_towers


def unit(rows):
    rows = np.asarray(rows, dtype=np.float32)
    return rows / np.linalg.norm(rows, axis=-1, keepdims=True)


def world(tmp_path, ids):
    root = tmp_path / "ws"
    root.mkdir(parents=True)
    return SimpleNamespace(
        projects=SimpleNamespace(workspace=SimpleNamespace(root=root)),
        active=lambda _project: dict.fromkeys(ids),
    )


def backbone(name="pe"):
    return choose_backbone(Components(), default_towers(), name, None, "cpu")


def test_the_cosine_ranks_the_stored_vectors_and_a_projection_is_applied_before_it():
    vectors = unit([[1, 0], [0, 1], [1, 1]])
    text = unit([1, 0])
    assert np.allclose(rank(vectors, text, None), [1, 0, np.sqrt(0.5)], atol=1e-6)
    swap = np.array([[0, 1], [1, 0]], dtype=np.float32)  # the image tower ends with a swap of the axes
    assert np.allclose(rank(vectors, text, swap), [0, 1, np.sqrt(0.5)], atol=1e-6)
    # a projection with no bias gives the same cosine whatever the length of the stored vector
    head = np.random.default_rng(0).normal(size=(3, 2)).astype(np.float32)
    assert np.allclose(
        rank(vectors * 7, unit([1, 2, 3]), head), rank(vectors, unit([1, 2, 3]), head), atol=1e-6
    )


def test_a_search_says_why_it_is_not_ready(tmp_path):
    chosen = backbone()
    empty = world(tmp_path / "a", [])
    assert search(empty, chosen, "p1", "a rose")["reason"] == "no_images"
    images = world(tmp_path / "b", ["i1", "i2"])
    answer = search(images, chosen, "p1", "  A rose ")
    assert answer["ready"] is False and answer["reason"] == "not_embedded"
    assert (answer["images"], answer["embedded"], answer["query"]) == (2, 0, "a rose")
    store = EmbeddingStore(images.projects.workspace.root, chosen.extractor.fingerprint)
    store.add(["i1", "i2"], unit(np.eye(2, 384)))
    assert search(images, chosen, "p1", "a rose")["reason"] == "text_not_encoded"
    # a text vector of the joint space without the image projection cannot be compared
    write_text_vector(images.projects.workspace.root, chosen.tower, "a rose", unit(np.ones(512)), None)
    assert search(images, chosen, "p1", "a rose")["reason"] == "text_not_encoded"


def test_a_ready_search_gives_the_images_best_first_up_to_the_limit(tmp_path):
    chosen = backbone()
    ids = ["i1", "i2", "i3"]
    images = world(tmp_path, ids)
    root = images.projects.workspace.root
    EmbeddingStore(root, chosen.extractor.fingerprint).add(ids, unit(np.eye(3, 384)))
    head = np.eye(512, 384, dtype=np.float32)
    write_text_vector(
        root, chosen.tower, "a rose", unit(np.eye(1, 512, 1)[0] + 0.5 * np.eye(1, 512, 2)[0]), head
    )
    answer = search(images, chosen, "p1", "A Rose", limit=2)
    assert answer["ready"] is True and answer["reason"] is None and answer["count"] == 3
    assert [item["id"] for item in answer["results"]] == ["i2", "i3"]
    assert answer["results"][0]["score"] > answer["results"][1]["score"] > 0


def test_the_options_name_each_backbone_and_the_default_has_the_most_embedded_images(tmp_path):
    images = world(tmp_path, ["i1", "i2"])
    options = search_options(images, Components(), default_towers(), "p1", "cpu")
    assert options["default"] == "siglip2"  # nothing embedded: the first one
    first = options["options"][0]
    assert (first["component"], first["variant"], first["images"], first["embedded"]) == (
        "siglip2",
        "vitb16",
        2,
        0,
    )
    assert first["name"]["en"] == "SigLIP 2" and first["download_bytes"] > 1_000_000_000
    EmbeddingStore(images.projects.workspace.root, backbone("tips").extractor.fingerprint).add(
        ["i1"], unit(np.eye(1, 384))
    )
    assert search_options(images, Components(), default_towers(), "p1", "cpu")["default"] == "tips"


def test_a_backbone_without_a_text_tower_is_refused():
    with pytest.raises(ComponentNotFound):
        choose_backbone(Components(), default_towers(), "dinov2", None, "cpu")
