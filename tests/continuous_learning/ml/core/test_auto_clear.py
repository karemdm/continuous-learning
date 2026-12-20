import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from continuous_learning.core.app_settings import AppSettings
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.core.auto_clear import clear_after_learning

FAMILIES = Families()
IDLE = SimpleNamespace(list=lambda *_: [], hold=nullcontext)
BUSY = SimpleNamespace(list=lambda *_: [SimpleNamespace(kind="ml_embed", state="running")], hold=nullcontext)


def card(folder, number, **fields):
    models = folder / "models" / f"m{number}"
    models.mkdir(parents=True)
    (models / "card.json").write_text(json.dumps({"format_version": 1, "number": number, **fields}))


@pytest.fixture
def world(tmp_path):
    """One memory version (keeps dinov2-vits14), one fine-tuned (keeps nothing), three weights files."""
    root = tmp_path / "ws"
    folder = root / "projects" / "p1"
    card(folder, 1, approach="memory", extractor={"component": "dinov2", "variant": "vits14"})
    card(
        folder,
        2,
        approach="finetune",
        family="cls-finetune-timm",
        variant="dinov2-s",
        component={"id": "timm", "variant": "small"},
    )
    weights = root / "cache" / "weights"
    weights.mkdir(parents=True)
    for name in ("dinov2-vits14-04d27f34.bin", "timm-small-11112222.bin", "siglip2-base-aaaa1111.bin"):
        (weights / name).write_bytes(b"x")
    images = SimpleNamespace(
        projects=SimpleNamespace(
            list_projects=lambda: [SimpleNamespace(id="p1", name="p1")], path_of=lambda _: folder
        )
    )
    settings = AppSettings(root)
    return root, images, settings, weights


def job(kind="learn_and_suggest", state="done"):
    return SimpleNamespace(kind=kind, state=state)


def left(weights):
    return sorted(path.name for path in weights.iterdir())


def test_nothing_is_cleared_while_the_setting_is_off(world):
    root, images, settings, weights = world
    clear_after_learning(settings, IDLE, root, images, FAMILIES, job())
    assert len(left(weights)) == 3


def test_a_learning_clears_what_no_version_needs_and_a_finetuned_version_does_not_pin(world):
    root, images, settings, weights = world
    settings.update(True)
    clear_after_learning(settings, IDLE, root, images, FAMILIES, job("ml_train"))
    assert left(weights) == ["dinov2-vits14-04d27f34.bin"]  # the memory version keeps its backbone


@pytest.mark.parametrize("other", [job("ml_embed"), job(state="failed"), job(state="cancelled")])
def test_only_a_learning_that_finished_well_clears(world, other):
    root, images, settings, weights = world
    settings.update(True)
    clear_after_learning(settings, IDLE, root, images, FAMILIES, other)
    assert len(left(weights)) == 3


def test_nothing_is_cleared_while_another_job_runs(world):
    root, images, settings, weights = world
    settings.update(True)
    clear_after_learning(settings, BUSY, root, images, FAMILIES, job())
    assert len(left(weights)) == 3
