"""Fixtures and helpers of the project tests: image, label and task stores, and fake image indexes."""

import pytest

from continuous_learning.core.storage import write_json
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.projects.image_records import ImageRecord
from continuous_learning.projects.tasks import Tasks


def image_id(number):
    return f"{number:016x}"


def fake_images(projects, project_id, first, last):
    """Write an ``images.json`` with the images ``first`` to ``last`` (no file: the index is enough)."""
    records = {
        image_id(n): ImageRecord(image_id(n), f"{n}.jpg", (), ".jpg", "x", 10, 4, 3, "2026-01-01", "g")
        for n in range(first, last + 1)
    }
    data = {"format_version": 1, "images": {key: item.to_json() for key, item in records.items()}}
    write_json(projects.path_of(project_id) / "images.json", data)
    return list(records)


def ids_of(first, last):
    return [image_id(n) for n in range(first, last + 1)]


@pytest.fixture
def images(projects):
    return Images(projects)


@pytest.fixture
def labels(projects, images):
    store = Labels(projects, images)
    images.add_removal_listener(store.discard)
    return store


@pytest.fixture
def tasks(projects, images):
    store = Tasks(projects, images)
    images.add_removal_listener(store.discard)
    return store


@pytest.fixture
def pid(projects):
    return projects.create("Flowers").id


def import_into(projects, tasks, pid, first, last, **target):
    """What an import does: the images reach ``images.json``, then they are registered in a task."""
    checked = tasks.target(pid, **target)  # when the import is queued, before its images exist
    known = fake_images(projects, pid, 1, last)
    return tasks.register(pid, checked, known[first - 1 : last])
