from types import SimpleNamespace

import numpy as np

from continuous_learning.core.storage import write_json
from continuous_learning.data.groups import save_groups
from continuous_learning.ml.curation.label_check import LabelCheck, Suspect
from continuous_learning.ml.curation.label_check_store import (
    StoredCheck,
    check_inputs,
    check_path,
    read_check,
    run_check,
    write_check,
)
from continuous_learning.ml.embeddings.embeddings import EmbeddingStore
from continuous_learning.projects.image_records import IMAGES_FILE


def world(tmp_path, classes):
    root = tmp_path / "ws"
    folder = root / "projects" / "p1"
    folder.mkdir(parents=True)
    ids = list(classes)
    records = {item: SimpleNamespace(id=item) for item in ids}
    entries = [(records[item], SimpleNamespace(class_id=classes[item])) for item in ids]
    images = SimpleNamespace(
        projects=SimpleNamespace(path_of=lambda _: folder, workspace=SimpleNamespace(root=root)),
        active=lambda _: records,
    )
    labels = SimpleNamespace(
        reference_ids=lambda *_: {"r"}, list_images=lambda *_a, **_k: (len(entries), entries)
    )
    return images, labels, folder, ids


def test_the_inputs_leave_out_the_kept_images_and_their_signature_follows_the_labels(tmp_path):
    images, labels, folder, ids = world(tmp_path, {"a": "A", "b": "B", "r": "A", "n": None})
    assert check_inputs(images, labels, "p1", "classification") is None  # before the first embed
    save_groups(folder, "fp1", 0.95, {item: item for item in ids})
    first = check_inputs(images, labels, "p1", "classification")
    assert first.taught == {"a": "A", "b": "B"}
    _, relabelled, _, _ = world(tmp_path / "o", {"a": "B", "b": "B"})
    assert check_inputs(images, relabelled, "p1", "classification").signature != first.signature


def test_a_check_is_written_and_read_back_and_a_broken_file_reads_as_none(tmp_path):
    path = check_path(tmp_path, "classification")
    assert read_check(path) is None
    suspect = Suspect("a", "B", "A", 0.73456, 0.81234, (("c", "A", 0.98),))
    stored = StoredCheck("sig", LabelCheck(True, 12, (suspect,)))
    write_check(path, stored)
    back = read_check(path)
    assert back.signature == "sig" and back.check.checked == 12 and back.check.enough
    assert back.check.suspects[0] == Suspect("a", "B", "A", 0.7346, 0.8123, (("c", "A", 0.98),))
    assert read_check(path) is back  # unchanged: read from memory
    path.write_text("{}", encoding="utf-8")
    assert read_check(path) is None


def test_run_check_votes_with_the_stored_embeddings_and_writes_the_result(tmp_path):
    classes = {f"a{n}": "A" for n in range(8)} | {f"b{n}": "B" for n in range(8)} | {"a0": "B"}
    images, labels, folder, ids = world(tmp_path, classes)
    rng = np.random.default_rng(0)
    base = {"a": np.array([1.0, 0, 0]), "b": np.array([0, 1.0, 0])}
    vectors = np.array([base[item[0]] + rng.normal(0, 0.05, 3) for item in ids], dtype=np.float32)
    EmbeddingStore(tmp_path / "ws", "fp1").add(ids, vectors / np.linalg.norm(vectors, axis=1, keepdims=True))
    save_groups(folder, "fp1", 0.95, {item: item for item in ids})
    inputs = check_inputs(images, labels, "p1", "classification")
    steps = []
    stored = run_check(images, "p1", "classification", inputs, lambda done, total: steps.append(total))
    assert [item.image_id for item in stored.check.suspects] == ["a0"] and steps
    back = read_check(check_path(folder, "classification"))
    assert back.signature == inputs.signature and back.check.suspects[0].image_id == "a0"


def test_the_frames_of_one_video_never_vouch_for_each_other(tmp_path):
    classes = {f"a{n}": "A" for n in range(8)} | {f"b{n}": "B" for n in range(8)}
    classes |= {f"v{n}": "B" for n in range(4)}  # a label copied wrong across a stretch of frames
    images, labels, folder, ids = world(tmp_path, classes)
    entry = {"name": "x.jpg", "ext": ".jpg", "bytes": 1, "w": 1, "h": 1, "added": ""}
    frames = {f"v{n}": {**entry, "group": "video:v", "frame": n, "time": n} for n in range(4)}
    write_json(folder / IMAGES_FILE, {"format_version": 1, "images": frames})
    rng = np.random.default_rng(0)
    base = {"a": np.array([1.0, 0, 0]), "b": np.array([0, 1.0, 0]), "v": np.array([1.0, 0, 0])}
    vectors = np.array([base[item[0]] + rng.normal(0, 0.05, 3) for item in ids], dtype=np.float32)
    EmbeddingStore(tmp_path / "ws", "fp1").add(ids, vectors / np.linalg.norm(vectors, axis=1, keepdims=True))
    save_groups(folder, "fp1", 0.95, {item: item for item in ids})
    inputs = check_inputs(images, labels, "p1", "classification")
    stored = run_check(images, "p1", "classification", inputs, lambda done, total: None)
    assert {item.image_id for item in stored.check.suspects} == {"v0", "v1", "v2", "v3"}
