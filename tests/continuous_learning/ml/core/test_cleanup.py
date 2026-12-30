"""Clearing the caches: only what can be rebuilt goes, and nothing while a job runs."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from tests.continuous_learning.ml.catalog.conftest import PAYLOAD, catalogue
from tests.continuous_learning.ml.core.conftest import queue

from continuous_learning.core.errors_projects import CacheBusy, ProjectNotFound
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.catalog.weights import model_name, weights_path
from continuous_learning.ml.core.cleanup import (
    busy_reason,
    clear_embeddings,
    clear_weights,
    folder_bytes,
    idle,
    project_vectors,
    report,
    verify_weights,
    versions_by_network,
    weights_files,
)
from continuous_learning.ml.embeddings.embeddings import EmbeddingStore

FAMILIES = Families()
IMAGES_NONE = SimpleNamespace(projects=SimpleNamespace(list_projects=lambda: []))


def unit(count, dim=8):
    vectors = np.random.default_rng(0).standard_normal((count, dim)).astype(np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def card(project_dir, number, **fields):
    folder = project_dir / "models" / f"m{number}"
    folder.mkdir(parents=True)
    (folder / "card.json").write_text(json.dumps({"format_version": 1, "number": number, **fields}))


@pytest.fixture
def world(tmp_path):
    """A workspace with two projects, versions of both kinds, weights and embeddings."""
    root = tmp_path / "ws"
    projects = {"p1": root / "projects" / "p1", "p2": root / "projects" / "p2"}
    card(projects["p1"], 1, extractor={"component": "dinov2", "variant": "vits14"})
    card(projects["p2"], 1, component={"id": "timm", "variant": "small"})
    weights = root / "cache" / "weights"
    weights.mkdir(parents=True)
    for name, size in (
        ("dinov2-vits14-04d27f34.safetensors", 300),
        ("timm-small-11112222.bin", 200),
        ("siglip2-base-aaaa1111.safetensors", 500),
        ("dinov2-large-bbbb2222.safetensors.part", 40),
        ("odd.txt", 7),
    ):
        (weights / name).write_bytes(b"x" * size)
    images = {"p1": {"a": 1, "b": 2}, "p2": {"b": 2, "c": 3}}
    fake = SimpleNamespace(
        projects=SimpleNamespace(
            list_projects=lambda: [SimpleNamespace(id=pid, name=f"Name {pid}") for pid in projects],
            path_of=lambda pid: projects[pid],
        ),
        load=lambda pid: images[pid],
    )
    EmbeddingStore(root, "fpA").add(["a", "b", "c"], unit(3))
    EmbeddingStore(root, "fpB").add(["a"], unit(1, 4))
    return root, fake


def test_only_active_jobs_keep_the_caches(world):
    assert busy_reason(queue(("ml_train", "done"), ("ml_embed", "running"), ("ml_predict", "queued"))) == (
        "ml_embed, ml_predict"
    )
    assert busy_reason(queue(("ml_train", "failed"))) is None


def nothing(context):
    return {}


def test_a_job_submitted_while_clearing_waits_until_the_clearing_ends(tmp_path):
    with Workspace.open(tmp_path / "ws") as workspace:
        scheduler = Scheduler(workspace)
        scheduler.start()
        try:
            with idle(scheduler):
                job = scheduler.submit("demo", nothing)
                assert scheduler.wait(job.id, 0.2).state == "queued"
                with pytest.raises(CacheBusy):  # a nested check sees the waiting job
                    clear_weights(scheduler, tmp_path / "ws", IMAGES_NONE, FAMILIES)
            assert scheduler.wait(job.id, 10).state == "done"
        finally:
            scheduler.shutdown()


def test_a_network_is_in_use_when_any_card_names_it(world):
    _, images = world
    assert set(versions_by_network(images, FAMILIES)) == {"dinov2-vits14", "timm-small"}


def test_a_family_version_uses_the_networks_its_variant_runs(tmp_path):
    root = tmp_path / "ws"
    one, two, three = (root / "projects" / name for name in ("p1", "p2", "p3"))
    card(one, 1, family="sem-memory-dense", variant="vits14")
    card(two, 1, family="ano-anomalydino", variant="vitb14")
    card(three, 1, family="det-matching-ntt", variant="tiny-vits14")
    projects = {"p1": one, "p2": two, "p3": three}
    images = SimpleNamespace(
        projects=SimpleNamespace(
            list_projects=lambda: [SimpleNamespace(id=pid, name=pid) for pid in projects],
            path_of=lambda pid: projects[pid],
        ),
    )
    assert set(versions_by_network(images, FAMILIES)) == {"dinov2-vits14", "dinov2-vitb14", "sam21-tiny"}


def test_a_card_of_an_unknown_family_or_variant_names_no_network(tmp_path):
    root = tmp_path / "ws"
    one = root / "projects" / "p1"
    card(one, 1, family="gone-family", variant="x")
    card(one, 2, family="sem-memory-dense", variant="gone-variant")
    images = SimpleNamespace(
        projects=SimpleNamespace(
            list_projects=lambda: [SimpleNamespace(id="p1", name="p1")], path_of=lambda pid: one
        ),
    )
    assert set(versions_by_network(images, FAMILIES)) == set()


def test_weights_are_sorted_into_used_and_unused(world):
    root, images = world
    found = {
        item.name: (item.network, item.bytes, item.used) for item in weights_files(root, images, FAMILIES)
    }
    assert found == {
        "dinov2-large-bbbb2222.safetensors.part": ("dinov2-large-bbbb2222.safetensors.part", 40, False),
        "dinov2-vits14-04d27f34.safetensors": ("dinov2-vits14", 300, True),
        "odd.txt": ("odd.txt", 7, False),
        "siglip2-base-aaaa1111.safetensors": ("siglip2-base", 500, False),
        "timm-small-11112222.bin": ("timm-small", 200, True),
    }
    assert weights_files(root / "nowhere", images, FAMILIES) == []


def test_the_networks_of_click_to_segment_stay_in_use_and_are_never_cleared(world):
    root, images = world
    folder = root / "cache" / "weights"
    for name in ("sam21-tiny-1234abcd.pt", "mobilesam-vit_t-1234abcd.pt", "samhq-tiny-1234abcd.pth"):
        (folder / name).write_bytes(b"w")
    (folder / "sam21-tiny-1234abcd.pt.part").write_bytes(b"w")
    found = {item.name: (item.used, item.tool) for item in weights_files(root, images, FAMILIES)}
    assert found["sam21-tiny-1234abcd.pt"] == found["mobilesam-vit_t-1234abcd.pt"] == (True, True)
    assert found["samhq-tiny-1234abcd.pth"] == (True, True)
    assert found["sam21-tiny-1234abcd.pt.part"] == (False, False)
    assert found["siglip2-base-aaaa1111.safetensors"] == (False, False)
    clear_weights(queue(), root, images, FAMILIES)
    assert {"sam21-tiny-1234abcd.pt", "mobilesam-vit_t-1234abcd.pt", "samhq-tiny-1234abcd.pth"} <= {
        path.name for path in folder.iterdir()
    }


def test_a_half_downloaded_file_of_a_used_network_is_unused(world):
    root, images = world
    (root / "cache" / "weights" / "dinov2-vits14-99999999.safetensors.part").write_bytes(b"x")
    names = {item.name: item.used for item in weights_files(root, images, FAMILIES)}
    assert names["dinov2-vits14-99999999.safetensors.part"] is False


def test_the_vectors_of_a_project_are_counted_in_every_extractor(world):
    root, _ = world
    assert project_vectors(root, {"a", "b"}) == (3, 2 * 8 * 4 + 1 * 4 * 4)
    assert project_vectors(root, {"zzz"}) == (0, 0)
    assert project_vectors(root / "nowhere", {"a"}) == (0, 0)


def test_the_report_says_what_clearing_frees(world):
    root, images = world
    data = report(queue(), root, images, FAMILIES)
    assert data["busy"] is None
    assert data["embeddings"]["vectors"] == 4 and data["embeddings"]["bytes"] > 0
    assert [(p["id"], p["vectors"]) for p in data["embeddings"]["projects"]] == [("p1", 3), ("p2", 2)]
    assert data["weights"]["used_bytes"] == 500 and data["weights"]["unused_bytes"] == 547
    assert report(queue(("ml_embed", "running")), root, images, FAMILIES)["busy"] == "ml_embed"


def test_clearing_one_project_drops_its_vectors_only(world):
    root, images = world
    freed = clear_embeddings(queue(), root, images, "p1")
    assert freed["bytes"] > 0
    assert EmbeddingStore(root, "fpA").ids() == {"c"} and EmbeddingStore(root, "fpB").ids() == set()


def test_clearing_all_empties_the_cache_and_a_second_time_frees_nothing(world):
    root, images = world
    before = report(queue(), root, images, FAMILIES)["embeddings"]["bytes"]
    assert clear_embeddings(queue(), root, images) == {"bytes": before}
    assert report(queue(), root, images, FAMILIES)["embeddings"]["bytes"] == 0
    assert clear_embeddings(queue(), root, images) == {"bytes": 0}


def test_an_unknown_project_is_refused_before_anything_goes(world):
    root, images = world
    with pytest.raises(ProjectNotFound):
        clear_embeddings(queue(), root, images, "p9")
    assert EmbeddingStore(root, "fpA").ids() == {"a", "b", "c"}


def test_clearing_weights_keeps_the_used_ones(world):
    root, images = world
    assert clear_weights(queue(), root, images, FAMILIES) == {"bytes": 547, "files": 3}
    left = sorted(path.name for path in (root / "cache" / "weights").iterdir())
    assert left == ["dinov2-vits14-04d27f34.safetensors", "timm-small-11112222.bin"]
    assert clear_weights(queue(), root, images, FAMILIES) == {"bytes": 0, "files": 0}


def test_a_file_that_cannot_be_deleted_stays_and_is_not_counted(world, monkeypatch):
    root, images = world
    original = type(root).unlink

    def refuse(self, *args, **kwargs):
        if self.name == "odd.txt":
            raise PermissionError
        return original(self, *args, **kwargs)

    monkeypatch.setattr(type(root), "unlink", refuse)
    assert clear_weights(queue(), root, images, FAMILIES) == {"bytes": 540, "files": 2}
    assert (root / "cache" / "weights" / "odd.txt").exists()


def test_nothing_is_cleared_while_a_job_runs(world):
    root, images = world
    busy = queue(("ml_embed", "running"))
    with pytest.raises(CacheBusy) as raised:
        clear_embeddings(busy, root, images)
    assert raised.value.code == "cache_busy" and raised.value.params == {"reason": "ml_embed"}
    with pytest.raises(CacheBusy):
        clear_weights(busy, root, images, FAMILIES)
    assert len(list((root / "cache" / "weights").iterdir())) == 5
    assert EmbeddingStore(root, "fpA").ids() == {"a", "b", "c"}


def test_a_finetuned_version_does_not_pin_its_pretrained_weights(tmp_path):
    root = tmp_path / "ws"
    one, two, three = (root / "projects" / name for name in ("p1", "p2", "p3"))
    card(
        one,
        1,
        approach="finetune",
        family="cls-finetune-timm",
        variant="dinov2-s",
        component={"id": "timm", "variant": "small"},
    )
    card(two, 1, approach="memory", component={"id": "timm", "variant": "base"})
    card(
        three, 1, approach="finetune", family="det-finetune-dfine", variant="nano"
    )  # a detector, no component
    projects = {"p1": one, "p2": two, "p3": three}
    images = SimpleNamespace(
        projects=SimpleNamespace(
            list_projects=lambda: [SimpleNamespace(id=pid, name=pid) for pid in projects],
            path_of=lambda pid: projects[pid],
        ),
    )
    assert set(versions_by_network(images, FAMILIES)) == {"timm-base"}


def test_verify_hashes_every_downloaded_file_and_deletes_the_damaged_ones(tmp_path, component_kit):
    component, variant = catalogue(tmp_path, component_kit)
    components = SimpleNamespace(components={component.id: component})
    root = tmp_path / "ws"
    assert verify_weights(queue(), root, components) == {"checked": 0, "damaged": 0}
    path = weights_path(root, component, variant)
    path.parent.mkdir(parents=True)
    path.write_bytes(PAYLOAD)
    assert verify_weights(queue(), root, components) == {"checked": 1, "damaged": 0}
    path.write_bytes(b"X" + PAYLOAD[1:])
    assert verify_weights(queue(), root, components) == {"checked": 1, "damaged": 1}
    assert not path.exists()
    with pytest.raises(CacheBusy):
        verify_weights(queue(("ml_train", "running")), root, components)


def test_each_weights_file_names_the_versions_that_need_it(world):
    root, images = world
    card(
        root / "projects" / "p1", 2, type="detection", extractor={"component": "dinov2", "variant": "vits14"}
    )
    found = {item.name: item.versions for item in weights_files(root, images, FAMILIES)}
    assert [(v["project"], v["number"]) for v in found["dinov2-vits14-04d27f34.safetensors"]] == [
        ("p1", 1),
        ("p1", 2),
    ]
    assert found["dinov2-vits14-04d27f34.safetensors"][1] == {
        "project": "p1",
        "project_name": "Name p1",
        "type": "detection",
        "number": 2,
    }
    assert found["siglip2-base-aaaa1111.safetensors"] == ()
    assert found["dinov2-large-bbbb2222.safetensors.part"] == ()


def test_a_weights_file_of_the_catalogue_gives_its_revision(tmp_path, component_kit):
    component, variant = catalogue(tmp_path, component_kit)
    components = SimpleNamespace(components={component.id: component})
    root = tmp_path / "ws"
    path = weights_path(root, component, variant)
    path.parent.mkdir(parents=True)
    path.write_bytes(PAYLOAD)
    (path.parent / "other-net-12345678.bin").write_bytes(b"x")
    images = SimpleNamespace(projects=SimpleNamespace(list_projects=lambda: [], path_of=lambda pid: root))
    data = report(queue(), root, SimpleNamespace(**vars(images), load=lambda pid: {}), FAMILIES, components)
    revisions = {item["name"]: item["revision"] for item in data["weights"]["files"]}
    assert revisions == {path.name: variant.weights.revision, "other-net-12345678.bin": None}
    assert all(item["versions"] == [] for item in data["weights"]["files"])


def test_the_size_of_a_folder_adds_up_its_files_and_a_missing_folder_is_empty(tmp_path):
    (tmp_path / "a" / "b").mkdir(parents=True)
    (tmp_path / "a" / "one").write_bytes(b"123")
    (tmp_path / "a" / "b" / "two").write_bytes(b"45")
    assert folder_bytes(tmp_path / "a") == 5 and folder_bytes(tmp_path / "none") == 0


def test_a_weights_file_of_the_catalogue_is_named_by_its_model_in_both_languages(tmp_path, component_kit):
    component, variant = catalogue(tmp_path, component_kit)
    components = SimpleNamespace(components={component.id: component})
    root = tmp_path / "ws"
    path = weights_path(root, component, variant)
    path.parent.mkdir(parents=True)
    path.write_bytes(PAYLOAD)
    (path.parent / "other-net-12345678.bin").write_bytes(b"x")
    images = SimpleNamespace(projects=SimpleNamespace(list_projects=lambda: [], path_of=lambda pid: root))
    data = report(queue(), root, SimpleNamespace(**vars(images), load=lambda pid: {}), FAMILIES, components)
    labels = {item["name"]: item["label"] for item in data["weights"]["files"]}
    assert labels["other-net-12345678.bin"] is None
    assert labels[path.name] == {
        language: model_name(component, variant, language) for language in ("pt", "en")
    }
