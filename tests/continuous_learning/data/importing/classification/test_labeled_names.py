"""Tests of classification.labeled_names."""

import pytest

from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.importing.classification.labeled_names import (
    match_class,
    normalize_name,
    shared_prefix,
    strip_prefix,
)
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.projects import Projects


@pytest.fixture
def workspace(tmp_path):
    with Workspace.open(tmp_path / "ws") as opened:
        yield opened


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
def pid(stack):
    return stack[0].create("Tiles").id


def test_normalize_ignores_case_accents_and_spaces():
    assert normalize_name("  Sem   Defeitô ") == "sem defeito" == normalize_name("SEM DEFEITO")


def test_shared_prefix_is_found_only_at_a_separator_and_when_something_is_left():
    assert shared_prefix(["MT_Crack", "MT_Free", "mt_Fray"]) == "MT_"
    assert shared_prefix(["class-1", "class-2"]) == "class-"
    assert shared_prefix(["Crack", "Free"]) is None
    assert shared_prefix(["MT_Crack"]) is None
    assert shared_prefix(["MT_", "MT_Free"]) is None  # one name would be empty
    assert shared_prefix(["cats", "cars"]) is None  # the common letters do not end at a separator


def test_strip_prefix_only_when_the_name_starts_with_it():
    assert strip_prefix("MT_Crack", "MT_") == "Crack" and strip_prefix("mt_crack", "MT_") == "crack"
    assert strip_prefix("Other", "MT_") == "Other" and strip_prefix("MT_", "MT_") == "MT_"
    assert strip_prefix("MT_Crack", None) == "MT_Crack"


def test_match_class_ignores_case_and_accents(stack, pid):
    projects, _, _, classes, _ = stack
    classes.add(pid, "Irregular")
    classes_of = projects.get(pid).classes
    assert match_class(classes_of, "IRREGULÁR").name == "Irregular"
    assert match_class(classes_of, "nothing", "irregular").name == "Irregular"
    assert match_class(classes_of, "nothing") is None
