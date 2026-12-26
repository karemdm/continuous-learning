"""Fixtures and helpers of the label tests: a workspace, projects of each type, fake images, boxes, masks."""

import json
from contextlib import contextmanager
from functools import partial

import numpy as np
import pytest

from continuous_learning.core.storage import write_json
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.boxes.boxes import BoxInput
from continuous_learning.labeling.classes import filters as labels_module
from continuous_learning.labeling.classes.constants import HUMAN
from continuous_learning.labeling.labels import Labels
from continuous_learning.labeling.shapes.mask_review import MaskGuess
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.image_records import ImageRecord
from continuous_learning.projects.projects import Projects

SEGMENTATION = "segmentation"


def image_id(number):
    return f"{number:016x}"


def fake_images(projects, project_id, count):
    """Write an ``images.json`` of ``count`` images without any file (a label needs only the index)."""
    records = {
        image_id(n): ImageRecord(image_id(n), f"{n}.jpg", (), ".jpg", "x", 10, 4, 3, "2026-01-01", "g")
        for n in range(1, count + 1)
    }
    data = {"format_version": 1, "images": {key: item.to_json() for key, item in records.items()}}
    write_json(projects.path_of(project_id) / "images.json", data)
    return list(records)


@pytest.fixture
def workspace(tmp_path):
    with Workspace.open(tmp_path / "ws") as opened:
        yield opened


@pytest.fixture
def projects(workspace):
    return Projects(workspace)


@pytest.fixture
def images(projects):
    return Images(projects)


@pytest.fixture
def labels(projects, images):
    store = Labels(projects, images)
    images.add_removal_listener(store.discard)
    return store


@pytest.fixture
def classes(projects, labels):
    return Classes(projects, labels.count_class)


@pytest.fixture
def project(projects, classes):
    created = projects.create("Flowers")
    classes.add(created.id, "Rose")
    classes.add(created.id, "Tulip")
    return created


@pytest.fixture
def pid(project):
    return project.id


@pytest.fixture
def ids(projects, pid):
    return fake_images(projects, pid, 6)


class LockProbe:
    """Record how deep the lock of a project is held when some methods of the label store run."""

    def __init__(self, labels, monkeypatch):
        self.depth = 0
        self.calls = []
        self.monkeypatch = monkeypatch
        self.lock = labels.projects.lock
        monkeypatch.setattr(labels.projects, "lock", self.locked)

    @contextmanager
    def locked(self, project_id):
        with self.lock(project_id):
            self.depth += 1
            try:
                yield
            finally:
                self.depth -= 1

    def watch(self, owner, name):
        self.monkeypatch.setattr(owner, name, partial(self.call, name, getattr(owner, name)))

    def call(self, name, function, *args, **kwargs):
        self.calls.append((name, self.depth))
        return function(*args, **kwargs)

    def depths(self, name):
        return {depth > 0 for called, depth in self.calls if called == name}


@pytest.fixture
def lock_probe(labels, monkeypatch):
    return LockProbe(labels, monkeypatch)


@pytest.fixture
def boxes_project(projects, classes):
    """A project with classification (A) and detection (Scratch, Void) and four images of 4 x 3 px."""
    project = projects.create("Boxes", types=["classification", "detection"])
    classes.add(project.id, "A")
    classes.add(project.id, "Scratch", annotation_type="detection")
    classes.add(project.id, "Void", annotation_type="detection")
    return project.id, fake_images(projects, project.id, 4)


def box(class_id, bbox, box_id=None, source=HUMAN):
    return BoxInput(box_id, class_id, bbox, source)


def box_answer(*boxes, model=2, run="j9"):
    return {"boxes": [dict(item) for item in boxes], "model": model, "run": run}


def kinds(issues):
    return [(item.object_id, item.kind) for item in issues]


def guess(class_id, level="likely", model=1):
    return {"class": class_id, "score": 0.8, "level": level, "margin": 0.3, "model": model, "run": "j0001"}


@pytest.fixture
def shapes_project(projects, classes):
    """A project with classification (A) and segmentation (Cell, Dust, Stain, Rust), 40 x 30 px."""
    project = projects.create("Masks", types=["classification", SEGMENTATION])
    classes.add(project.id, "A")
    classes.add(project.id, "Cell", annotation_type=SEGMENTATION)
    classes.add(project.id, "Dust", annotation_type=SEGMENTATION)
    classes.add(project.id, "Stain", annotation_type=SEGMENTATION)
    classes.add(project.id, "Rust", annotation_type=SEGMENTATION)
    records = {
        image_id(n): ImageRecord(image_id(n), f"{n}.png", (), ".png", "x", 10, 40, 30, "2026-01-01", "g")
        for n in range(1, 5)
    }
    data = {"format_version": 1, "images": {key: item.to_json() for key, item in records.items()}}
    write_json(projects.path_of(project.id) / "images.json", data)
    return project.id, list(records)


def block_mask(top, left, bottom, right):
    pixels = np.zeros((30, 40), dtype=bool)
    pixels[top:bottom, left:right] = True
    return pixels


def mask_files_of(labels, pid, iid):
    folder = labels.projects.path_of(pid) / "masks" / iid
    return sorted(item.name for item in folder.iterdir()) if folder.is_dir() else []


def mask_guess(class_id, mask, score=0.5, level="uncertain"):
    return MaskGuess(class_id, mask, score, level)


def two_part_region():
    pixels = block_mask(0, 0, 6, 6)
    pixels |= block_mask(20, 20, 26, 36)
    return pixels


def suggest_for_review(labels, pid, iid, kind="mask", run="j1"):
    guesses = [
        mask_guess("c002", block_mask(0, 0, 10, 10), 0.9, "likely"),
        mask_guess("c003", block_mask(15, 15, 25, 35), 0.4, "uncertain"),
    ]
    if kind == "region":
        guesses = [mask_guess("c002", two_part_region(), 0.8, "likely")]
    labels.suggest_masks_many(pid, [(iid, guesses, 2, run)], kind=kind, annotation_type=SEGMENTATION)
    return labels.get(pid, iid, annotation_type=SEGMENTATION)


@pytest.fixture
def several(projects, classes):
    """A project whose images can have several classes: Sky, Tree and Car."""
    created = projects.create("Scenes", multi_label=True)
    for name in ("Sky", "Tree", "Car"):
        classes.add(created.id, name)
    fake_images(projects, created.id, 3)
    return created.id


@pytest.fixture
def with_detection(monkeypatch):
    """Let ``detection`` take image classes, so the code of a second type runs."""
    monkeypatch.setattr(labels_module, "IMAGE_CLASS_TYPES", frozenset({"classification", "detection"}))


@pytest.fixture
def two_types(projects, classes, labels, with_detection):
    """A project with two types, two classes in each and four images."""
    project = projects.create("Two", types=["classification", "detection"])
    for name in ("A", "B"):
        classes.add(project.id, name)
        classes.add(project.id, name, annotation_type="detection")
    return project.id, fake_images(projects, project.id, 4)


def reference_file(labels, pid, image):
    return json.loads(labels.path_of(pid, image).read_text(encoding="utf-8"))
