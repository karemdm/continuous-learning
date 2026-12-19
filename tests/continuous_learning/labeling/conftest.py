"""Fixtures of the label tests: a workspace with a project and fake images."""

from contextlib import contextmanager
from functools import partial

import pytest

from continuous_learning.core.storage import write_json
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.image_records import ImageRecord
from continuous_learning.projects.projects import Projects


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
