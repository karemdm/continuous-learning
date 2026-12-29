from types import SimpleNamespace

import numpy as np

from continuous_learning.data.groups import save_groups
from continuous_learning.ml.curation import label_report
from continuous_learning.ml.curation.label_report import build_label_check, label_check_flags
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
    return (
        images,
        labels,
        SimpleNamespace(membership=lambda _: {item: 2 if item < "b" else 3 for item in ids}),
    )


class Queue:
    """A scheduler that only records the label check jobs it was asked for."""

    def __init__(self):
        self.asked = 0

    def submit_once(self, kind, run, project, params, lane, resume=None):
        self.asked += 1
        return SimpleNamespace(id="j0007")


def eight():
    return {f"a{n}": "A" for n in range(8)} | {f"b{n}": "B" for n in range(8)}


def test_the_types_that_are_not_supported_say_so(tmp_path):
    images, labels, tasks = world(tmp_path, eight())
    assert build_label_check(images, labels, tasks, Queue(), "p1", "boxes")["supported"] is False


def test_before_the_embed_or_with_too_few_images_it_says_why(tmp_path):
    images, labels, tasks = world(tmp_path, eight(), groups=False)
    assert (
        build_label_check(images, labels, tasks, Queue(), "p1", "classification")["reason"] == "not_embedded"
    )
    images, labels, tasks = world(tmp_path / "x", {"a0": "A", "b0": "B"})
    assert build_label_check(images, labels, tasks, Queue(), "p1", "classification")["reason"] == "not_enough"
    images, labels, tasks = world(tmp_path / "cleared", eight(), embed=False)  # the groups outlive the cache
    assert (
        build_label_check(images, labels, tasks, Queue(), "p1", "classification")["reason"] == "not_embedded"
    )


def test_a_mislabel_is_reported_with_names_and_neighbours_and_references_stay_blind(tmp_path):
    marks = eight() | {"a0": "B"}
    images, labels, tasks = world(tmp_path, marks, reference=["b7"])
    data = build_label_check(images, labels, tasks, Queue(), "p1", "classification")
    assert data["ready"] and data["checked"] == 15  # b7 is kept to measure: not checked, not a neighbour
    suspect = data["suspects"][0]
    assert (suspect["id"], suspect["label"]["id"], suspect["task"]) == ("a0", "B", 2)
    assert suspect["suggested"] == {"id": "A", "name": "Rose"}
    shares = suspect["shares"]
    assert abs(shares["suggested"] - shares["label"] - suspect["score"]) < 1e-3


def test_the_check_is_stored_and_read_again_until_a_label_changes(tmp_path, monkeypatch):
    marks = eight() | {"a0": "B"}
    images, labels, tasks = world(tmp_path, marks)
    first = build_label_check(images, labels, tasks, Queue(), "p1", "classification")
    monkeypatch.setattr(label_report, "run_check", None)  # a second check would fail
    assert build_label_check(images, labels, tasks, Queue(), "p1", "classification") == first
    assert label_check_flags(images, "p1", "classification", ["a0", "a1"]) == {
        "a0": {"id": "A", "name": "Rose"}
    }
    monkeypatch.undo()
    images, labels, tasks = world(tmp_path / "again", eight())
    assert build_label_check(images, labels, tasks, Queue(), "p1", "classification")["count"] == 0


def test_a_large_type_is_checked_by_a_job_and_answers_the_stale_check_meanwhile(tmp_path, monkeypatch):
    images, labels, tasks = world(tmp_path, eight() | {"a0": "B"})
    monkeypatch.setattr(label_report, "INLINE_MAX", 0)
    queue = Queue()
    waiting = build_label_check(images, labels, tasks, queue, "p1", "classification")
    assert (waiting["reason"], waiting["job"], waiting["stale"], queue.asked) == (
        "checking",
        "j0007",
        False,
        1,
    )
    monkeypatch.setattr(label_report, "INLINE_MAX", 100)
    build_label_check(images, labels, tasks, queue, "p1", "classification")  # small enough: checked at once
    monkeypatch.setattr(label_report, "INLINE_MAX", 0)
    _, changed, _ = world(tmp_path / "changed", eight() | {"a0": "B", "a1": "B"})
    stale = build_label_check(images, changed, tasks, queue, "p1", "classification")
    assert stale["ready"] and stale["stale"] and stale["job"] == "j0007" and stale["count"] == 1


def test_the_suspects_of_a_task_come_a_page_at_a_time(tmp_path):
    marks = eight() | {"a0": "B", "a1": "B", "b0": "A"}
    images, labels, tasks = world(tmp_path, marks)
    every = build_label_check(images, labels, tasks, Queue(), "p1", "classification")
    assert every["count"] == 3
    scoped = build_label_check(images, labels, tasks, Queue(), "p1", "classification", task=2, page=(1, 5))
    assert scoped["count"] == 2 and len(scoped["suspects"]) == 1 and scoped["suspects"][0]["task"] == 2
