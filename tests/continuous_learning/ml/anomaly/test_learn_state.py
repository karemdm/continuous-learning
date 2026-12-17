"""Tests of anomaly.learn_state."""

import numpy as np
import pytest
from PIL import Image

from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.image_records import Candidate
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.anomaly.anomaly import MIN_NORMAL
from continuous_learning.ml.anomaly.learn_state import (
    MIN_NORMAL_TO_LEARN,
    NEED_NORMAL,
    NEED_NORMAL_FOR_SUGGESTIONS,
    learn_state,
    minimum_normal,
    normal_class,
)
from continuous_learning.ml.catalog.families import Families
from continuous_learning.projects.project_models import ANOMALY
from continuous_learning.projects.projects import Projects


class StateKit:
    """A project of the anomaly type where images can be added and labelled Normal."""

    def __init__(self, workspace, folder):
        self.projects = Projects(workspace)
        self.images = Images(self.projects)
        self.labels = Labels(self.projects, self.images)
        self.folder = folder
        self.pid = self.projects.create("Parts").id
        self.projects.add_type(self.pid, ANOMALY)
        self.normal = normal_class(self.projects.get(self.pid))

    def add_normal(self, index):
        path = self.folder / f"n{index}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.full((16, 16, 3), index * 10, dtype=np.uint8)).save(path)
        self.images.ingest(self.pid, [Candidate(path, path.name, "parts")], lambda *_: None, lambda: False)
        image_id = next(i for i, record in self.images.load(self.pid).items() if record.name == path.name)
        self.labels.set_class(self.pid, image_id, self.normal, 0, annotation_type=ANOMALY)


@pytest.fixture
def kit(tmp_path):
    with Workspace.open(tmp_path / "ws") as workspace:
        yield StateKit(workspace, tmp_path / "src")


def test_the_normal_class_is_the_reserved_class_of_the_type(kit):
    project = kit.projects.get(kit.pid)
    reserved = [item.id for item in project.classes_of(ANOMALY) if item.reserved]
    assert reserved == [kit.normal]


def test_learn_state_says_what_normal_images_are_missing(kit):
    state = learn_state(kit.images, kit.labels, kit.pid)
    assert (state.can_learn, state.reason, state.needed, state.unit) == (False, NEED_NORMAL, 1, "images")
    for index in range(3):
        kit.add_normal(index)
    state = learn_state(kit.images, kit.labels, kit.pid)
    assert (state.can_learn, state.reason, state.needed) == (
        True,
        NEED_NORMAL_FOR_SUGGESTIONS,
        MIN_NORMAL - 3,
    )
    for index in range(3, 5):
        kit.add_normal(index)
    state = learn_state(kit.images, kit.labels, kit.pid)
    assert (state.reason, state.needed, state.per_class[kit.normal], state.latest) == (None, None, 5, None)


def test_a_family_that_works_from_prompts_needs_no_normal_image(kit):
    assert minimum_normal(Families().get("ano-winclip")) == 0
    assert minimum_normal(Families().get("ano-anomalydino")) == MIN_NORMAL_TO_LEARN
    state = learn_state(kit.images, kit.labels, kit.pid, minimum=0)
    assert state.can_learn and state.reason is None and state.min_classes == 0
    default = learn_state(kit.images, kit.labels, kit.pid)
    assert not default.can_learn and default.reason == NEED_NORMAL and default.needed == 1
