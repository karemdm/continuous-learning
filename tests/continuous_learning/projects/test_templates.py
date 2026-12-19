"""Tests of projects.templates."""

import json

import pytest

from continuous_learning.core.errors_projects import (
    DamagedFile,
    NameEmpty,
    NameTaken,
    TemplateNameTaken,
    TemplateNotFound,
)
from continuous_learning.core.workspace import Workspace
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.projects import Projects
from continuous_learning.projects.templates import (
    Template,
    TemplateClass,
    Templates,
    clean_classes,
    draft_of,
    from_json,
    project_classes,
    to_json,
)


@pytest.fixture
def workspace(tmp_path):
    with Workspace.open(tmp_path / "ws") as opened:
        yield opened


@pytest.fixture
def projects(workspace):
    return Projects(workspace)


@pytest.fixture
def templates(workspace):
    return Templates(workspace)


@pytest.fixture
def source(projects):
    project = projects.create("Welds", types=["classification", "anomaly"])
    classes = Classes(projects)
    classes.add(project.id, "Porosity", "#112233")
    classes.add(project.id, "Crack", None)
    return projects.get(project.id)


def test_save_keeps_the_classes_types_and_settings_in_order(templates, source):
    saved = templates.save(
        " Weld check ", "", source, {"classification": {"auto_learn": {"enabled": True, "every": 30}}}
    )
    again = templates.get(saved.id)
    assert (again.id, again.name, again.types) == ("t0001", "Weld check", ("classification", "anomaly"))
    assert [(c.name, c.annotation_type) for c in again.classes][:2] == [
        ("Porosity", "classification"),
        ("Crack", "classification"),
    ]
    assert again.classes[0].color == "#112233"
    assert again.settings["classification"]["auto_learn"]["every"] == 30


def test_the_file_holds_no_images_labels_or_ids_of_classes(templates, source, workspace):
    saved = templates.save("T", "", source, {})
    data = json.loads((workspace.root / "templates" / f"{saved.id}.json").read_text(encoding="utf-8"))
    assert set(data) == {  # no instructions and no class descriptions: their keys are left out
        "format_version",
        "id",
        "name",
        "description",
        "created",
        "types",
        "classes",
        "settings",
    }
    assert all("id" not in item for item in data["classes"])


def test_list_is_by_name_and_skips_a_damaged_file(templates, source, workspace):
    templates.save("b second", "", source, {})
    templates.save("A first", "", source, {})
    (workspace.root / "templates" / "t0099.json").write_text("{not json", encoding="utf-8")
    assert [item.name for item in templates.list_templates()] == ["A first", "b second"]


def test_a_name_is_unique_ignoring_case_and_not_empty(templates, source):
    templates.save("Welds", "", source, {})
    with pytest.raises(TemplateNameTaken):
        templates.save("WELDS", "", source, {})
    with pytest.raises(NameEmpty):
        templates.save("  ", "", source, {})


def test_delete_and_get_of_a_missing_template(templates, source):
    saved = templates.save("T", "", source, {})
    templates.delete(saved.id)
    for call in (templates.get, templates.delete):
        with pytest.raises(TemplateNotFound):
            call(saved.id)


@pytest.mark.parametrize("bad", ["../x", "t1/../../x", "x0001", "", "t"])
def test_an_id_that_is_not_a_template_id_finds_nothing(templates, bad):
    with pytest.raises(TemplateNotFound):
        templates.get(bad)


def test_a_damaged_template_is_not_found(templates, workspace):
    (workspace.root / "templates").mkdir()
    (workspace.root / "templates" / "t0001.json").write_text('{"format_version": 1}', encoding="utf-8")
    with pytest.raises(TemplateNotFound):
        templates.get("t0001")


def test_project_classes_are_numbered_again_and_anomaly_gets_normal_first():
    template = Template(
        "t0001",
        "T",
        "",
        ("classification", "anomaly"),
        (TemplateClass("A", "#111111"), TemplateClass("Scratch", "#222222", "anomaly")),
    )
    classes, next_class = project_classes(template)
    assert [(c.id, c.name, c.annotation_type) for c in classes] == [
        ("c001", "A", "classification"),
        ("c002", "Normal", "anomaly"),
        ("c003", "Scratch", "anomaly"),
    ]
    assert next_class == 4


def test_clean_classes_refuses_repeats_and_bad_colours():
    with pytest.raises(NameTaken):
        clean_classes([TemplateClass("a", "#111111"), TemplateClass("A ", "#222222")], ["classification"])
    with pytest.raises(ValueError):
        clean_classes([TemplateClass("a", "red")], ["classification"])
    with pytest.raises(ValueError):
        clean_classes([TemplateClass("a", "#111111", "detection")], ["classification"])


def test_from_json_round_trips_and_refuses_a_broken_file(tmp_path):
    template = Template("t0001", "T", "d", ("classification",), (TemplateClass("a", "#111111"),), {}, "now")
    assert from_json(to_json(template), tmp_path / "t0001.json") == template
    with pytest.raises(DamagedFile):
        from_json({"id": "t0001", "name": "T", "types": [], "classes": []}, tmp_path / "t0001.json")


def test_draft_of_a_project_has_no_id(source):
    draft = draft_of(source)
    assert draft.id == "" and draft.name == "Welds" and len(draft.classes) == len(source.classes)


def test_a_class_named_normal_in_any_case_becomes_the_reserved_normal_first():
    template = Template(
        "t0001",
        "T",
        "",
        ("anomaly",),
        (TemplateClass("Scratch", "#222222", "anomaly"), TemplateClass("NORMAL", "#333333", "anomaly")),
    )
    classes, _ = project_classes(template)
    assert [(c.id, c.name, c.reserved) for c in classes] == [
        ("c001", "Normal", True),
        ("c002", "Scratch", False),
    ]


def test_the_descriptions_and_the_instructions_go_with_the_template(templates, projects, source, tmp_path):
    crack = next(item for item in source.classes if item.name == "Crack")
    Classes(projects).describe(source.id, crack.id, "a dark line")
    project = projects.instruct(source.id, "Label every weld.")
    saved = templates.save("T", "", project, {})
    again = templates.get(saved.id)
    assert again.instructions == "Label every weld." and again.classes[1].description == "a dark line"
    assert from_json(to_json(again), tmp_path / "t.json") == again
    classes, _ = project_classes(again)
    assert classes[1].description == "a dark line"
    assert draft_of(project).instructions == "Label every weld."
