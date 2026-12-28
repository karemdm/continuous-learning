from types import SimpleNamespace

import numpy as np

from continuous_learning.data.groups import save_groups
from continuous_learning.ml.curation.picks_report import build_picks
from continuous_learning.ml.embeddings.embeddings import EmbeddingStore, drop_everywhere


def world(tmp_path, taught=(), measure=(), embed=True):
    ids = ["a", "b", "c", "d", "e"]
    vectors = np.array([[1, 0, 0], [1, 0.01, 0], [0, 1, 0], [0, 0, 1], [0.7, 0.7, 0]], dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    root = tmp_path / "ws"
    folder = root / "projects" / "p1"
    folder.mkdir(parents=True)
    if embed:
        EmbeddingStore(root, "fp1").add(ids, vectors)
        save_groups(folder, "fp1", 0.95, {"a": "a", "b": "a", "c": "c", "d": "d", "e": "e"})
    records = {item: SimpleNamespace(id=item, name=f"{item}.jpg") for item in ids}
    images = SimpleNamespace(
        projects=SimpleNamespace(
            path_of=lambda _: folder,
            workspace=SimpleNamespace(root=root),
            get=lambda _: SimpleNamespace(types=["classification"]),
        ),
        active=lambda _: records,
    )
    labels = SimpleNamespace(
        reference_ids=lambda *_: set(measure), labeled_ids=lambda *_: set(taught) | set(measure)
    )
    tasks = SimpleNamespace(
        membership=lambda _: {"a": 1, "b": 1, "c": 2, "d": 2, "e": 2},
        get=lambda _pid, number: SimpleNamespace(images=("a", "b") if number == 1 else ("c", "d", "e")),
    )
    return images, labels, tasks


def test_before_the_embed_there_are_no_picks(tmp_path):
    images, labels, tasks = world(tmp_path, embed=False)
    assert build_picks(images, labels, tasks, "p1", "classification", 3)["reason"] == "not_embedded"


def test_after_the_embeddings_are_cleared_the_picks_ask_for_them_again(tmp_path):
    images, labels, tasks = world(tmp_path, taught=["a"])
    drop_everywhere(tmp_path / "ws", ["a", "b", "c", "d", "e"])  # the groups file stays
    assert build_picks(images, labels, tasks, "p1", "classification", 3)["reason"] == "not_embedded"


def test_picks_skip_what_is_labelled_or_kept_to_measure_and_spread_from_the_taught(tmp_path):
    images, labels, tasks = world(tmp_path, taught=["a"], measure=["d"])
    data = build_picks(images, labels, tasks, "p1", "classification", 5)
    assert data["ready"] and data["taught"] == 1
    assert [pick["id"] for pick in data["picks"]] == ["c", "e", "b"]
    assert data["picks"][0]["task"] == 2 and data["picks"][0]["name"] == "c.jpg"


def test_a_task_scope_keeps_the_distance_from_the_whole_taught_set(tmp_path):
    images, labels, tasks = world(tmp_path, taught=["a"])
    data = build_picks(images, labels, tasks, "p1", "classification", 5, task=2)
    assert {pick["id"] for pick in data["picks"]} == {"c", "d", "e"}


def test_when_everything_is_labelled_there_is_nothing_to_pick(tmp_path):
    images, labels, tasks = world(tmp_path, taught=["a", "b", "c", "d", "e"])
    data = build_picks(images, labels, tasks, "p1", "classification", 3)
    assert data["ready"] is False and data["reason"] == "nothing_to_pick"
