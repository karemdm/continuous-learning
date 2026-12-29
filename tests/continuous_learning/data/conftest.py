"""Shared fixtures and helpers of the tests in this folder."""

import numpy as np
import pytest

from continuous_learning.core.scheduler import Scheduler
from continuous_learning.data.export.plan import ExportOptions, ExportPlan, pick_export, plan_picked
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.projects import Projects

WIDTH, HEIGHT = 60, 40


def plan_export(images, labels, project_id, options: ExportOptions, tasks=None, tags=None) -> ExportPlan:
    """Plan an export as the export job does: ``pick_export``, then ``plan_picked``."""
    picked = pick_export(images, labels, project_id, options, tasks)
    return plan_picked(images, labels, picked, options, tasks, tags)


@pytest.fixture
def stack(workspace):
    projects = Projects(workspace)
    images = Images(projects)
    labels = Labels(projects, images)
    images.add_removal_listener(labels.discard)
    classes = Classes(projects, labels.count_class)
    scheduler = Scheduler(workspace)
    scheduler.start()
    yield projects, images, labels, classes, scheduler
    scheduler.shutdown()


@pytest.fixture
def store(projects):
    return Images(projects)


@pytest.fixture
def src(tmp_path):
    folder = tmp_path / "src"
    folder.mkdir()
    return folder


@pytest.fixture
def pid(projects):
    return projects.create("Flowers").id


def corners(x0, y0, x1, y1):
    return [x0, y0, x1, y0, x1, y1, x0, y1]


def rect_mask(x0, y0, x1, y1):
    mask = np.zeros((HEIGHT, WIDTH), dtype=bool)
    mask[y0:y1, x0:x1] = True
    return mask
