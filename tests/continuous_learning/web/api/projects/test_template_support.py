import pytest

from continuous_learning.core.errors_projects import ProjectNotFound, TemplateNotFound, TypeNotAvailable
from continuous_learning.core.workspace import Workspace
from continuous_learning.projects.projects import Projects
from continuous_learning.projects.templates import Template, TemplateClass, Templates
from continuous_learning.web.api.projects.template_support import (
    apply_settings,
    create_from,
    ensure_learning_type,
    settings_of,
    source_of,
)


@pytest.fixture
def workspace(tmp_path):
    with Workspace.open(tmp_path / "ws") as opened:
        yield opened


@pytest.fixture
def projects(workspace):
    return Projects(workspace)


def test_the_settings_of_a_project_round_trip_through_a_template(projects):
    template = Template(
        "t0001",
        "T",
        "",
        ("classification",),
        (TemplateClass("a", "#111111"),),
        {"classification": {"auto_learn": {"enabled": True, "every": 25}}},
    )
    made = create_from(projects, template, "Made", "")
    assert settings_of(projects.path_of(made.id), made) == template.settings
    assert made.instructions == ""


def test_several_classes_per_image_go_through_a_template_and_a_copied_project(workspace, projects):
    settings = {"classification": {"auto_learn": {"enabled": False, "every": 50}, "multi_label": True}}
    template = Template("t0001", "T", "", ("classification",), (TemplateClass("a", "#111111"),), settings)
    made = create_from(projects, template, "Made", "")
    assert made.multi_label is True
    assert settings_of(projects.path_of(made.id), made) == settings
    copied = create_from(projects, source_of(Templates(workspace), projects, None, made.id), "Copy", "")
    assert copied.multi_label is True


def test_a_project_made_from_a_template_gets_its_instructions_and_class_descriptions(projects):
    template = Template(
        "t0001",
        "T",
        "",
        ("classification",),
        (TemplateClass("a", "#111111", description="round spots"),),
        instructions="Look twice.",
    )
    made = projects.get(create_from(projects, template, "Made", "").id)
    assert made.instructions == "Look twice." and made.classes[0].description == "round spots"


def test_a_setting_that_is_not_valid_is_left_out(projects, tmp_path):
    project = projects.create("P")
    bad = Template(
        "t0001",
        "T",
        "",
        ("classification",),
        (),
        {"classification": {"auto_learn": {"enabled": True, "every": 1}}},
    )
    apply_settings(projects.path_of(project.id), bad)
    assert (
        settings_of(projects.path_of(project.id), project)["classification"]["auto_learn"]["enabled"] is False
    )


def test_source_of_is_none_for_an_empty_project_and_refuses_a_missing_source(workspace, projects):
    templates = Templates(workspace)
    assert source_of(templates, projects, None, None) is None
    with pytest.raises(TemplateNotFound):
        source_of(templates, projects, "t0001", None)
    with pytest.raises(ProjectNotFound):
        source_of(templates, projects, None, "p9999")


def test_only_types_that_learn_on_their_own_are_accepted():
    ensure_learning_type("classification")
    with pytest.raises(TypeNotAvailable):
        ensure_learning_type("nothing")
