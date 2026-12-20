"""Deleting a project for good: its caches go, the weights of the remaining versions stay."""

import json
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from continuous_learning.core.errors_projects import CacheBusy, WriteFailed
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.core import purge
from continuous_learning.ml.embeddings.embeddings import EmbeddingStore

FAMILIES = Families()
IDLE = SimpleNamespace(list=lambda *_: [], hold=nullcontext)
RUNNING = SimpleNamespace(
    list=lambda *_: [SimpleNamespace(kind="ml_embed", state="running")], hold=nullcontext
)


def card(folder, number, **fields):
    models = folder / "models" / f"m{number}"
    models.mkdir(parents=True)
    (models / "card.json").write_text(json.dumps({"format_version": 1, "number": number, **fields}))


@pytest.fixture
def world(tmp_path):
    """Two projects: p1 and p2 share the image ``b``; each has a version naming a different network."""
    root = tmp_path / "ws"
    folders = {"p1": root / "projects" / "p1", "p2": root / "projects" / "p2"}
    for folder in folders.values():
        folder.mkdir(parents=True)
        (folder / "project.json").write_text("{}")
    card(folders["p1"], 1, extractor={"component": "dinov2", "variant": "vits14"})
    card(folders["p2"], 1, component={"id": "timm", "variant": "small"})
    weights = root / "cache" / "weights"
    weights.mkdir(parents=True)
    (weights / "dinov2-vits14-04d27f34.bin").write_bytes(b"x" * 300)
    (weights / "timm-small-11112222.bin").write_bytes(b"x" * 200)
    index = {"p1": ["a", "b"], "p2": ["b", "c"]}
    for key in ("a", "b", "c"):
        patch = root / "cache" / "embeddings" / "patches" / "dinov2-vits14-448" / f"{key}.npz"
        patch.parent.mkdir(parents=True, exist_ok=True)
        patch.write_bytes(b"t")
    EmbeddingStore(root, "fp").add(["a", "b", "c"], np.eye(3, 4, dtype=np.float32))
    gone = []
    freed = []

    def delete(project_id):
        target = root / "trash" / project_id
        target.parent.mkdir(exist_ok=True)
        folders.pop(project_id).rename(target)
        gone.append(project_id)
        index.pop(project_id)
        return target

    projects = SimpleNamespace(
        list_projects=lambda: [SimpleNamespace(id=pid, name=pid) for pid in folders],
        path_of=lambda pid: folders[pid],
        get=lambda pid: folders[pid],
        delete=delete,
    )
    images = SimpleNamespace(
        projects=projects,
        load=lambda pid: {key: SimpleNamespace(id=key) for key in index[pid]},
        free_unlisted=lambda records: freed.extend(record.id for record in records),
    )
    return root, images, gone, freed


def test_a_purge_removes_the_folder_the_caches_and_the_unused_weights(world):
    root, images, gone, freed = world
    purge.delete_project(IDLE, root, images, FAMILIES, "p1", purge=True)
    assert gone == ["p1"] and not (root / "trash" / "p1").exists()
    assert freed == ["a", "b"]  # the image store frees what no other project lists
    patches = root / "cache" / "embeddings" / "patches" / "dinov2-vits14-448"
    assert sorted(path.name for path in patches.iterdir()) == ["c.npz"]
    assert EmbeddingStore(root, "fp").ids() == {"c"}
    left = sorted(path.name for path in (root / "cache" / "weights").iterdir())
    assert left == ["timm-small-11112222.bin"]  # p2 still uses it


def test_a_plain_delete_keeps_the_trash_and_the_caches(world):
    root, images, gone, freed = world
    purge.delete_project(IDLE, root, images, FAMILIES, "p1", purge=False)
    assert gone == ["p1"] and (root / "trash" / "p1").is_dir()
    assert EmbeddingStore(root, "fp").ids() == {"a", "b", "c"}
    assert len(list((root / "cache" / "weights").iterdir())) == 2


def test_a_purge_is_refused_while_a_job_runs_and_deletes_nothing(world):
    root, images, gone, freed = world
    with pytest.raises(CacheBusy):
        purge.delete_project(RUNNING, root, images, FAMILIES, "p1", purge=True)
    assert gone == [] and (root / "projects" / "p1").is_dir()


def test_a_purge_that_cannot_remove_the_folder_says_so_and_frees_nothing(world, monkeypatch):
    root, images, gone, freed = world
    monkeypatch.setattr(purge.shutil, "rmtree", lambda *_, **__: None)  # a file held open keeps the folder
    with pytest.raises(WriteFailed):
        purge.delete_project(IDLE, root, images, FAMILIES, "p1", purge=True)
    assert (root / "trash" / "p1").is_dir() and freed == []
    assert EmbeddingStore(root, "fp").ids() == {"a", "b", "c"}
