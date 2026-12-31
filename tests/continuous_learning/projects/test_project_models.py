"""Tests of projects.project_models."""

import json
from dataclasses import replace

import pytest

from continuous_learning.core.errors_projects import (
    HiddenCharacter,
    InvalidName,
    LastType,
    MultiLabelNeedsClassification,
    NameEmpty,
    NameTaken,
    NameTooLong,
    ProjectBusy,
    TextTooLong,
    TypeExists,
    TypeNotFound,
    TypeRequired,
    TypeUnknown,
)
from continuous_learning.projects.project_models import (
    DESCRIPTION_MAX,
    KNOWN_TYPES,
    NAME_MAX,
    Project,
    ProjectClass,
    changed_type,
    classes_of,
    clean_name,
    clean_text,
    from_json,
    name_key,
    next_object_id,
    require_type,
    to_json,
    with_type,
)


def test_the_next_object_id_follows_the_largest_number_and_skips_other_ids():
    assert next_object_id(set()) == "o1"
    assert next_object_id({"o1", "o7", "x9", "oz"}) == "o8"


def test_the_classes_of_a_type_keep_their_order_and_leave_the_other_types_out():
    first, other, second = (
        ProjectClass(f"c{n}", f"n{n}", "#000000", kind)
        for n, kind in enumerate(("detection", "classification", "detection"))
    )
    assert classes_of((first, other, second), "detection") == (first, second)
    assert classes_of((first, other), "segmentation") == ()


def test_names_are_trimmed_limited_and_not_empty(projects):
    with pytest.raises(NameEmpty):
        projects.create("   ")
    with pytest.raises(NameTooLong):
        projects.create("x" * (NAME_MAX + 1))
    with pytest.raises(TextTooLong):
        projects.create("ok", "d" * (DESCRIPTION_MAX + 1))
    assert projects.create("x" * NAME_MAX).name == "x" * NAME_MAX


def test_description_can_be_changed_and_emptied(projects):
    project = projects.create("A", "first")
    assert projects.edit(project.id, description=" second ").description == "second"
    assert projects.edit(project.id, description="").description == ""
    with pytest.raises(TextTooLong):
        projects.edit(project.id, description="d" * (DESCRIPTION_MAX + 1))


def test_a_free_text_keeps_its_lines_and_refuses_hidden_characters():
    assert clean_text(" first\r\n\tsecond ", 50) == "first\r\n\tsecond"
    for text in ("a\x00b", "a\u202eb", "\u200b\u200b"):
        with pytest.raises(HiddenCharacter):
            clean_text(text, 50)


def test_edit_with_one_bad_value_changes_nothing(projects):
    project = projects.create("A", "old")
    projects.create("Taken")
    with pytest.raises(TextTooLong):
        projects.edit(project.id, name="ok", description="x" * (DESCRIPTION_MAX + 1))
    with pytest.raises(NameTaken):
        projects.edit(project.id, name="taken", description="new")
    assert projects.get(project.id) == project


def test_names_are_compared_in_nfc_and_stored_composed(projects):
    created = projects.create("Ação")  # composed
    with pytest.raises(NameTaken):
        projects.create("Ac\u0327a\u0303o")  # combining cedilla and tilde (NFD)
    other = projects.create("Birds")
    assert projects.edit(other.id, "Ac\u0327a\u0303o2").name == "Ação2"
    assert created.name == "Ação"
    assert name_key("Ac\u0327a\u0303o") == name_key("AÇÃO")


@pytest.mark.parametrize(
    "name", ["a\u202eb", "a\u200bb", "a\u2066b", "a\ufeffb", "a\tb", "a\u0000b", "a\u2028b", ".", ".."]
)
def test_names_with_invisible_or_control_characters_or_only_dots_are_refused(projects, name):
    with pytest.raises(InvalidName):
        projects.create(name)
    with pytest.raises(InvalidName):
        clean_name(name)


def test_create_needs_a_type_and_only_available_ones(projects):
    with pytest.raises(TypeRequired) as caught:
        projects.create("A", types=[])
    assert caught.value.code == "type_required"
    with pytest.raises(TypeUnknown):
        projects.create("A", types=["classification", "keypoints"])
    assert projects.list_projects() == []
    assert KNOWN_TYPES[0] == "classification" and len(KNOWN_TYPES) == len(set(KNOWN_TYPES))


def test_remove_type_drops_its_classes_and_goes_back_to_format_1(projects):
    project = projects.create("A", types=["classification", "detection"])
    stamp = project.created
    classes = (
        ProjectClass("c001", "Crack", "#0072b2"),
        ProjectClass("c002", "Box", "#b87800", "detection"),
    )
    projects.update(project.id, lambda current: replace(current, classes=classes, next_class=3))
    path = projects.path_of(project.id) / "project.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["classes"][1] == {"id": "c002", "name": "Box", "color": "#b87800", "type": "detection"}
    left = projects.remove_type(project.id, "detection")
    assert left.types == ("classification",) and left.classes == classes[:1] and left.next_class == 3
    assert json.loads(path.read_text(encoding="utf-8"))["format_version"] == 1 and left.created == stamp


def test_remove_type_refuses_an_unknown_the_last_and_a_busy_one(projects):
    project = projects.create("A", types=["classification", "detection"])
    with pytest.raises(TypeNotFound) as caught:
        projects.remove_type(project.id, "segmentation")
    assert (caught.value.code, caught.value.params) == ("type_not_found", {"type": "segmentation"})
    projects.mark_busy(project.id, "import")
    with pytest.raises(ProjectBusy):
        projects.remove_type(project.id, "detection")
    projects.clear_busy(project.id, "import")
    projects.remove_type(project.id, "detection")
    with pytest.raises(LastType) as last:
        projects.remove_type(project.id, "classification")
    assert last.value.code == "type_last"
    with pytest.raises(TypeNotFound):
        require_type(projects.get(project.id), "detection")


def test_several_classes_per_image_belong_to_the_classification_type(projects):
    single = projects.create("Single")
    path = projects.path_of(single.id) / "project.json"
    assert "multi_label" not in json.loads(path.read_text(encoding="utf-8"))
    project = projects.create("Scenes", types=["classification", "detection"], multi_label=True)
    path = projects.path_of(project.id) / "project.json"
    assert json.loads(path.read_text(encoding="utf-8"))["multi_label"] is True
    assert projects.get(project.id).multi_label is True
    assert projects.remove_type(project.id, "classification").multi_label is False
    assert (
        changed_type(
            "classification", "anomaly", replace(typed(["classification"]), multi_label=True)
        ).multi_label
        is False
    )
    alone = projects.create("Alone", multi_label=True)
    assert (
        json.loads((projects.path_of(alone.id) / "project.json").read_text(encoding="utf-8"))[
            "format_version"
        ]
        == 2
    )
    with pytest.raises(MultiLabelNeedsClassification):
        projects.create("Boxes", types=["detection"], multi_label=True)


def typed(types, *classes, next_class=10):
    """A project with some types and classes, as ``project.json`` holds them."""
    return Project("p0001", "A", "", tuple(types), "t", "t", tuple(classes), next_class)


def test_a_changed_type_keeps_its_place_and_its_classes():
    crack = ProjectClass("c001", "Crack", "#ff0000", "classification")
    other = ProjectClass("c002", "Box", "#00ff00", "detection")
    before = typed(["classification", "detection"], crack, other)
    project = changed_type("classification", "segmentation", before)
    assert project.types == ("segmentation", "detection")
    assert project.classes == (other, replace(crack, annotation_type="segmentation"))
    with pytest.raises(TypeExists):
        changed_type("segmentation", "detection", project)
    with pytest.raises(TypeNotFound):
        changed_type("anomaly", "classification", project)


def test_the_yolo_source_of_a_type_is_written_read_and_follows_the_type():
    bowl = ProjectClass("c001", "bowl", "#ff0000", "detection", source_number=45)
    plain = ProjectClass("c002", "cup", "#00ff00", "detection")
    project = replace(typed(["detection"], bowl, plain), source_names=(("detection", ("a", "b")),))
    data = to_json(project)
    assert data["classes"][0]["source_number"] == 45 and "source_number" not in data["classes"][1]
    assert data["source_names"] == {"detection": ["a", "b"]}
    assert from_json(data) == project
    moved = changed_type("detection", "segmentation", project)
    assert moved.source_names_of("segmentation") == ("a", "b") and moved.source_names_of("detection") == ()
    assert moved.classes_of("segmentation")[0].source_number == 45


def test_an_old_or_damaged_yolo_source_reads_as_none():
    data = to_json(typed(["detection"], ProjectClass("c001", "bowl", "#ff0000", "detection")))
    assert "source_names" not in data and from_json(data).classes[0].source_number is None
    data["classes"][0]["source_number"] = True
    data["source_names"] = {"detection": "a", "segmentation": [1]}
    project = from_json(data)
    assert project.classes[0].source_number is None and project.source_names == ()


def test_a_type_added_again_forgets_its_old_yolo_names():
    project = replace(typed(["classification"]), source_names=(("detection", ("a",)),))
    assert with_type("detection", project).source_names_of("detection") == ()


def test_the_anomaly_type_gets_its_normal_first_and_leaves_it_behind():
    fine = ProjectClass("c001", "normal", "#ff0000", "classification")
    crack = ProjectClass("c002", "Crack", "#00ff00", "classification")
    anomaly = changed_type("classification", "anomaly", typed(["classification"], crack, fine))
    assert [(item.name, item.reserved) for item in anomaly.classes] == [("Normal", True), ("Crack", False)]
    seeded = changed_type("classification", "anomaly", typed(["classification"]), "Defeito")
    assert [item.name for item in seeded.classes] == ["Normal", "Defeito"]
    added = changed_type("classification", "anomaly", typed(["classification"], crack))
    assert [(item.id, item.name) for item in added.classes] == [("c010", "Normal"), ("c002", "Crack")]
    assert added.next_class == 11
    back = changed_type("anomaly", "classification", added)
    assert [item.name for item in back.classes] == ["Crack"]  # Normal is the anomaly type's own class
