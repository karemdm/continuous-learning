from types import SimpleNamespace

import numpy as np

from continuous_learning.ml.core.groups import save_groups
from continuous_learning.ml.curation.label_report import build_label_check
from continuous_learning.ml.embeddings.embeddings import EmbeddingStore


def world(tmp_path, labels_of, reference=(), embed=True, groups=True):
    rng = np.random.default_rng(0)
    ids = list(labels_of)
    base = {"A": np.array([1.0, 0, 0]), "B": np.array([0, 1.0, 0])}
    vectors = np.array([base[item[0].upper()] + rng.normal(0, 0.05, 3) for item in ids], dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    root = tmp_path / "ws"
    folder = root / "projects" / "p1"
    folder.mkdir(parents=True)
    if embed:
        EmbeddingStore(root, "fp1").add(ids, vectors)
    if groups:
        save_groups(folder, "fp1", 0.95, {item: item for item in ids})
    records = {item: SimpleNamespace(id=item, name=f"{item}.jpg") for item in ids}
    entries = [(records[item], SimpleNamespace(class_id=labels_of[item])) for item in ids]
    images = SimpleNamespace(
        projects=SimpleNamespace(
            path_of=lambda _: folder,
            workspace=SimpleNamespace(root=root),
            get=lambda _: SimpleNamespace(
                types=["classification", "boxes"],
                classes_of=lambda _t: [SimpleNamespace(id="A", name="Rose")],
            ),
        ),
        active=lambda _: records,
    )
    labels = SimpleNamespace(
        reference_ids=lambda *_: set(reference), list_images=lambda *_a, **_k: (len(entries), entries)
    )
    return images, labels, SimpleNamespace(membership=lambda _: dict.fromkeys(ids, 2))


def eight():
    return {f"a{n}": "A" for n in range(8)} | {f"b{n}": "B" for n in range(8)}


def test_the_types_that_are_not_supported_say_so(tmp_path):
    images, labels, tasks = world(tmp_path, eight())
    assert build_label_check(images, labels, tasks, "p1", "boxes")["supported"] is False


def test_before_the_embed_or_with_too_few_images_it_says_why(tmp_path):
    images, labels, tasks = world(tmp_path, eight(), groups=False)
    assert build_label_check(images, labels, tasks, "p1", "classification")["reason"] == "not_embedded"
    images, labels, tasks = world(tmp_path / "x", {"a0": "A", "b0": "B"})
    assert build_label_check(images, labels, tasks, "p1", "classification")["reason"] == "not_enough"


def test_a_mislabel_is_reported_with_names_and_neighbours_and_references_stay_blind(tmp_path):
    marks = eight() | {"a0": "B"}
    images, labels, tasks = world(tmp_path, marks, reference=["b7"])
    data = build_label_check(images, labels, tasks, "p1", "classification")
    assert data["ready"] and data["checked"] == 15  # b7 is kept to measure: not checked, not a neighbour
    suspect = data["suspects"][0]
    assert (suspect["id"], suspect["label"]["id"], suspect["task"]) == ("a0", "B", 2)
    assert suspect["suggested"] == {"id": "A", "name": "Rose"}
    assert suspect["neighbours"] and "b7" not in {n["id"] for n in suspect["neighbours"]}
