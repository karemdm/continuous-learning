import shutil
from types import SimpleNamespace

import numpy as np

from continuous_learning.data.groups import save_groups
from continuous_learning.ml.curation import map_report
from continuous_learning.ml.curation.clustering import Choice, write_choice
from continuous_learning.ml.curation.map_report import build_map, cluster_members, cluster_summaries
from continuous_learning.ml.curation.map_store import INSTANT, StoredMap, map_key, read_map, write_map
from continuous_learning.ml.embeddings.embeddings import EMBEDDINGS_FOLDER, EmbeddingStore


def world(tmp_path, count=24):
    root = tmp_path / "ws"
    folder = root / "projects" / "p1"
    folder.mkdir(parents=True)
    ids = [f"i{n:02d}" for n in range(count)]
    rng = np.random.default_rng(1)
    centre = np.where((np.arange(count) < count // 2)[:, None], np.eye(6)[0], np.eye(6)[1]) * 5
    vectors = rng.normal(size=(count, 6)) + centre
    vectors = (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float32)
    EmbeddingStore(root, "fp1").add(ids, vectors)
    groups = {item: item for item in ids}
    groups[ids[1]] = ids[0]
    save_groups(folder, "fp1", 0.95, groups)
    records = dict.fromkeys(ids)
    images = SimpleNamespace(
        projects=SimpleNamespace(
            path_of=lambda _: folder,
            workspace=SimpleNamespace(root=root),
            get=lambda _: SimpleNamespace(
                types=["classification"], classes_of=lambda _t: [SimpleNamespace(id="A", name="Rose")]
            ),
        ),
        active=lambda _: records,
    )
    taught = SimpleNamespace(class_id="A", labeled=True)
    boxes = SimpleNamespace(class_id=None, labeled=True)  # objects marked complete, no image class
    entries = [(SimpleNamespace(id=ids[0]), taught), (SimpleNamespace(id=ids[2]), boxes)]
    labels = SimpleNamespace(
        roles=lambda *_: {ids[0]: "taught", ids[2]: "taught", ids[3]: "measure", ids[4]: "in_progress"},
        list_images=lambda *_a, **_k: (2, entries),
    )
    member = {item: 1 if number < count // 2 else 2 for number, item in enumerate(ids)}
    tasks = SimpleNamespace(
        membership=lambda _: member,
        get=lambda _pid, number: SimpleNamespace(images=tuple(i for i in ids if member[i] == number)),
    )
    return images, labels, tasks, ids, folder


def test_without_embeddings_or_with_few_images_the_map_says_why(tmp_path):
    images, labels, tasks, ids, folder = world(tmp_path, count=5)
    assert build_map(images, labels, tasks, "p1", "classification")["reason"] == "too_few"
    (folder / "groups.json").unlink()
    assert build_map(images, labels, tasks, "p1", "classification")["reason"] == "not_embedded"


def test_a_cleared_embeddings_cache_offers_the_embedding_again_not_too_few(tmp_path):
    # the groups stay: a 24-image project with no vector read "the map needs at least 20 images"
    images, labels, tasks, ids, folder = world(tmp_path)
    shutil.rmtree(tmp_path / "ws" / EMBEDDINGS_FOLDER)
    answer = build_map(images, labels, tasks, "p1", "classification")
    assert (answer["reason"], answer["ready"]) == ("not_embedded", False)


def test_the_instant_pca_layout_has_columns_roles_groups_and_blind_references(tmp_path):
    images, labels, tasks, ids, _ = world(tmp_path)
    data = build_map(images, labels, tasks, "p1", "classification")
    assert data["ready"] and data["method"] == "pca" and data["fresh"] is False and data["count"] == 24
    columns = ("ids", "x", "y", "cluster", "role", "label", "task", "group")
    assert all(len(data[name]) == 24 for name in columns)
    row = {item: number for number, item in enumerate(data["ids"])}
    assert data["role"][row[ids[0]]] == "taught" and data["label"][row[ids[0]]] == "A"
    assert data["role"][row[ids[2]]] == "taught" and data["label"][row[ids[2]]] is None
    assert data["role"][row[ids[4]]] == "in_progress" and data["role"][row[ids[6]]] == "unlabeled"
    assert data["role"][row[ids[3]]] == "measure" and data["label"][row[ids[3]]] is None  # stays blind
    assert data["group"][row[ids[1]]] == ids[0] and data["group"][row[ids[5]]] is None
    assert sum(item["size"] for item in data["clusters"]) == 24


def test_the_members_of_a_cluster_are_those_the_map_gives_without_reading_the_labels(tmp_path):
    images, labels, tasks, _, _ = world(tmp_path)
    data = build_map(images, labels, tasks, "p1", "classification")
    for number in set(data["cluster"]):
        expected = {item for item, group in zip(data["ids"], data["cluster"], strict=True) if group == number}
        assert cluster_members(images, "p1", "classification", number) == expected
    assert cluster_members(images, "p1", "classification", 99) == set()


def test_a_stored_map_is_used_when_it_matches_and_the_scope_filters_the_same_coordinates(tmp_path):
    images, labels, tasks, ids, folder = world(tmp_path)
    xy = np.stack([np.linspace(-1, 1, 24), np.zeros(24)], axis=1).astype(np.float32)
    write_map(folder, "fp1", StoredMap(map_key("fp1", ids), ids, xy, np.zeros(24, dtype=np.int64), "umap"))
    full = build_map(images, labels, tasks, "p1", "classification")
    assert full["method"] == "umap" and full["fresh"] is True and full["x"][0] == -1.0
    scoped = build_map(images, labels, tasks, "p1", "classification", task=2)
    assert scoped["count"] == 12 and scoped["ids"] == ids[12:] and scoped["x"] == full["x"][12:]
    assert full["total"] == scoped["total"] + 12 == 24  # every image of the scope, embedded or not
    write_map(folder, "fp1", StoredMap("old-key", ids, xy, np.zeros(24, dtype=np.int64), "umap"))
    assert build_map(images, labels, tasks, "p1", "classification")["method"] == "pca"


def test_the_clusters_are_named_by_their_dominant_class():
    out = cluster_summaries([0, 0, 0, 1, 1], ["A", "A", "B", None, None], {"A": "Rose", "B": "Tulip"})
    assert out[0] == {"id": 0, "size": 3, "class": "Rose", "share": 0.667}
    assert out[1] == {"id": 1, "size": 2, "class": None, "share": None}


def test_the_map_says_which_clustering_its_clusters_come_from(tmp_path):
    images, labels, tasks, ids, folder = world(tmp_path)
    data = build_map(images, labels, tasks, "p1", "classification", sklearn_installed=True)
    assert data["clustering"] == {
        "method": "auto",
        "k": None,
        "chosen": {"method": "auto", "k": None},
        "sklearn": True,
    }
    write_choice(folder, Choice("kmeans", 3))
    instant = build_map(images, labels, tasks, "p1", "classification")
    assert instant["clustering"]["method"] == "kmeans" and len(instant["clusters"]) == 3
    write_choice(folder, Choice("hdbscan"))  # HDBSCAN waits for the map job: k-means stands in
    assert build_map(images, labels, tasks, "p1", "classification")["clustering"]["method"] == "auto"
    xy = np.zeros((24, 2), dtype=np.float32)
    clusters = np.zeros(24, dtype=np.int64)
    write_map(folder, "fp1", StoredMap(map_key("fp1", ids), ids, xy, clusters, "umap", "hdbscan"))
    stored = build_map(images, labels, tasks, "p1", "classification")["clustering"]
    assert stored["method"] == "hdbscan" and stored["chosen"] == {"method": "hdbscan", "k": None}


def test_the_instant_layout_is_stored_and_made_again_only_when_the_images_or_the_clustering_change(tmp_path):
    images, labels, tasks, ids, folder = world(tmp_path)
    map_report._LAYOUTS.clear()  # the other tests made this layout already, in memory
    build_map(images, labels, tasks, "p1", "classification")
    stored = read_map(folder, "fp1", INSTANT)
    assert stored is not None and stored.key == map_key("fp1", ids) and stored.clustering == "auto"
    marked = StoredMap(stored.key, stored.ids, stored.xy, np.full(24, 5, dtype=np.int64), "pca", "auto")
    write_map(folder, "fp1", marked, INSTANT)
    map_report._LAYOUTS.clear()  # a new start of the server
    assert set(build_map(images, labels, tasks, "p1", "classification")["cluster"]) == {5}
    write_choice(folder, Choice("kmeans", 3))
    assert len(build_map(images, labels, tasks, "p1", "classification")["clusters"]) == 3
    assert read_map(folder, "fp1", INSTANT).clustering == "kmeans:3"
    write_choice(folder, Choice())
    del images.active(None)[ids[-1]]
    assert build_map(images, labels, tasks, "p1", "classification")["count"] == 23
    assert read_map(folder, "fp1", INSTANT).key == map_key("fp1", ids[:-1])
