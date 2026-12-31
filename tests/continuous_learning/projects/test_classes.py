import pytest

from continuous_learning.core.errors_labels import InvalidClassOrder, InvalidColor
from continuous_learning.core.errors_projects import (
    ClassInUse,
    ClassNotFound,
    ClassReserved,
    DamagedFile,
    InvalidName,
    NameEmpty,
    NameTaken,
    ProjectBusy,
    ProjectNotFound,
    TextTooLong,
    TypeNotFound,
)
from continuous_learning.core.workspace import Workspace
from continuous_learning.projects.classes import PALETTE, Classes, clean_color, find, next_color, no_labels
from continuous_learning.projects.project_models import ANOMALY, CLASS_DESCRIPTION_MAX, NORMAL_NAME
from continuous_learning.projects.projects import Projects


@pytest.fixture
def project(projects):
    return projects.create("Flowers")


@pytest.fixture
def classes(projects):
    return Classes(projects)


def names(projects, project_id):
    return [c.name for c in projects.get(project_id).classes]


def test_add_gives_stable_ids_and_palette_colours_in_order(classes, projects, project):
    added = [classes.add(project.id, name) for name in ("Rose", "Tulip", "Daisy")]
    assert [c.id for c in added] == ["c001", "c002", "c003"]
    assert [c.color for c in added] == list(PALETTE[:3])
    assert projects.get(project.id).classes == tuple(added)


def test_names_are_trimmed_and_unique_ignoring_case(classes, project):
    assert classes.add(project.id, "  Rose ").name == "Rose"
    with pytest.raises(NameTaken):
        classes.add(project.id, "ROSE")
    with pytest.raises(NameEmpty):
        classes.add(project.id, " ")


def test_same_name_is_allowed_in_another_project(classes, projects, project):
    other = projects.create("Birds")
    classes.add(project.id, "Rose")
    assert classes.add(other.id, "Rose").id == "c001"


def test_explicit_colour_is_validated_and_lowercased(classes, project):
    assert classes.add(project.id, "A", "#AABBCC").color == "#aabbcc"
    for bad in (
        "red",
        "#abc",
        "#gggggg",
        "aabbcc",
        "",
        "#aabbcc" + chr(10),
        " #aabbcc",
        "#aabbccdd",
        "#aabbc",
    ):
        with pytest.raises(InvalidColor):
            classes.add(project.id, "B", bad)
    assert clean_color("#00FF00") == "#00ff00"


def test_palette_skips_used_colours_and_rotates_when_full(classes, project):
    classes.add(project.id, "first", PALETTE[1])
    assert classes.add(project.id, "second").color == PALETTE[0]
    assert next_color([]) == PALETTE[0]
    added = [classes.add(project.id, f"k{i}") for i in range(len(PALETTE))]
    assert all(c.color in PALETTE for c in added)


def test_palette_is_valid_hex_without_duplicates():
    assert len(set(PALETTE)) == len(PALETTE)
    assert all(clean_color(color) == color for color in PALETTE)


def test_rename_keeps_id_colour_and_position(classes, projects, project):
    a, b = classes.add(project.id, "A"), classes.add(project.id, "B")
    renamed = classes.edit(project.id, a.id, "Alpha")
    assert (renamed.id, renamed.color) == (a.id, a.color)
    assert names(projects, project.id) == ["Alpha", "B"]
    assert classes.edit(project.id, b.id, "b").name == "b"  # own name, other case
    with pytest.raises(NameTaken):
        classes.edit(project.id, b.id, "ALPHA")
    with pytest.raises(ClassNotFound):
        classes.edit(project.id, "c999", "x")


def test_edit_color(classes, projects, project):
    a = classes.add(project.id, "A")
    assert classes.edit(project.id, a.id, color="#112233").color == "#112233"
    assert projects.get(project.id).classes[0].color == "#112233"
    with pytest.raises(InvalidColor):
        classes.edit(project.id, a.id, color="blue")
    with pytest.raises(ClassNotFound):
        classes.edit(project.id, "c999", color="#112233")


def test_rename_many_swaps_names_in_one_write(classes, projects, project):
    a = classes.add(project.id, "A")
    b = classes.add(project.id, "B")
    result = classes.rename_many(project.id, {a.id: "B", b.id: " A "})
    assert [c.name for c in result] == ["B", "A"]
    assert names(projects, project.id) == ["B", "A"]


def test_rename_many_changes_nothing_when_a_name_is_refused(classes, projects, project):
    a = classes.add(project.id, "A")
    b = classes.add(project.id, "B")
    with pytest.raises(NameTaken):
        classes.rename_many(project.id, {a.id: "X", b.id: "x"})
    with pytest.raises(NameTaken):
        classes.rename_many(project.id, {a.id: "B"})
    with pytest.raises(NameEmpty):
        classes.rename_many(project.id, {a.id: "X", b.id: " "})
    with pytest.raises(ClassNotFound):
        classes.rename_many(project.id, {a.id: "X", "c999": "Y"})
    assert names(projects, project.id) == ["A", "B"]


def test_reorder_changes_only_the_order(classes, projects, project):
    ids = [classes.add(project.id, n).id for n in ("A", "B", "C")]
    result = classes.reorder(project.id, [ids[2], ids[0], ids[1]])
    assert [c.name for c in result] == ["C", "A", "B"]
    assert names(projects, project.id) == ["C", "A", "B"]
    assert [c.id for c in projects.get(project.id).classes] == [ids[2], ids[0], ids[1]]


@pytest.mark.parametrize("order", [["c001"], ["c001", "c001", "c002"], ["c001", "c002", "c009"], []])
def test_reorder_rejects_anything_but_a_permutation(classes, projects, project, order):
    for name in ("A", "B", "C"):
        classes.add(project.id, name)
    with pytest.raises(InvalidClassOrder):
        classes.reorder(project.id, order)
    assert names(projects, project.id) == ["A", "B", "C"]


def test_class_ids_are_never_reused_after_a_delete(classes, projects, project):
    a, b = classes.add(project.id, "A"), classes.add(project.id, "B")
    classes.delete(project.id, b.id)
    assert classes.add(project.id, "B").id == "c003"
    classes.delete(project.id, a.id)
    assert [c.id for c in projects.get(project.id).classes] == ["c003"]
    assert projects.get(project.id).next_class == 4


def test_delete_missing_class(classes, project):
    with pytest.raises(ClassNotFound) as caught:
        classes.delete(project.id, "c001")
    assert caught.value.params == {"project": project.id, "class": "c001"}


def test_delete_is_refused_when_the_class_has_labels(projects, project):
    counts = {"c001": 3}
    store = Classes(projects, lambda project_id, class_id, annotation_type: counts.get(class_id, 0))
    a, b = store.add(project.id, "A"), store.add(project.id, "B")
    with pytest.raises(ClassInUse) as caught:
        store.delete(project.id, a.id)
    assert caught.value.code == "class_in_use" and caught.value.params == {"name": "A", "count": 3}
    assert names(projects, project.id) == ["A", "B"]
    store.delete(project.id, b.id)
    counts["c001"] = 0
    store.delete(project.id, a.id)
    assert names(projects, project.id) == []


def test_delete_is_refused_while_the_project_is_busy(classes, projects, project):
    a = classes.add(project.id, "A")
    projects.mark_busy(project.id, "job j7")
    with pytest.raises(ProjectBusy):
        classes.delete(project.id, a.id)
    classes.add(project.id, "B")  # adding and renaming stay free
    classes.edit(project.id, a.id, "A2")
    projects.clear_busy(project.id, "job j7")
    classes.delete(project.id, a.id)


def test_classes_of_a_missing_project(classes):
    with pytest.raises(ProjectNotFound):
        classes.add("p0042", "A")


def test_classes_survive_reopen_and_a_project_rename(tmp_path):
    with Workspace.open(tmp_path) as workspace:
        projects = Projects(workspace)
        project = projects.create("Flowers")
        Classes(projects).add(project.id, "Rose")
        projects.edit(project.id, "Garden")
    with Workspace.open(tmp_path) as workspace:
        project = Projects(workspace).get("p0001")
        assert project.name == "Garden"
        assert [(c.id, c.name) for c in project.classes] == [("c001", "Rose")]


def test_damaged_project_file_surfaces_damaged_file(classes, projects, project):
    (projects.path_of(project.id) / "project.json").write_text("[]", encoding="utf-8")
    with pytest.raises(DamagedFile):
        classes.add(project.id, "A")


def test_edit_changes_name_and_colour_in_one_write(classes, project):
    item = classes.add(project.id, "Rose")
    changed = classes.edit(project.id, item.id, name=" Tulip ", color="#112233")
    assert (changed.name, changed.color) == ("Tulip", "#112233")
    assert classes.edit(project.id, item.id).name == "Tulip"
    assert classes.edit(project.id, item.id, color="#445566").name == "Tulip"


def test_edit_with_one_bad_value_changes_nothing(classes, project):
    item = classes.add(project.id, "Rose")
    classes.add(project.id, "Tulip")
    with pytest.raises(InvalidColor):
        classes.edit(project.id, item.id, name="Daisy", color="red")
    with pytest.raises(NameTaken):
        classes.edit(project.id, item.id, name="tulip", color="#112233")
    with pytest.raises(ClassNotFound):
        classes.edit(project.id, "c999", name="x")
    assert classes.projects.get(project.id).classes[0] == item


def test_class_names_are_compared_in_nfc_and_refuse_invisible_characters(classes, project):
    classes.add(project.id, "Ação")
    with pytest.raises(NameTaken):
        classes.add(project.id, "Ac\u0327a\u0303o")
    with pytest.raises(InvalidName):
        classes.add(project.id, "a\u202eb")
    with pytest.raises(InvalidName):
        classes.add(project.id, "..")


@pytest.fixture
def two_types(projects):
    """A project with the classification and detection types."""
    return projects.create("Tiles", types=["classification", "detection"])


def test_classes_belong_to_one_type_with_ids_shared_by_the_project(classes, projects, two_types):
    crack = classes.add(two_types.id, "Crack")
    box = classes.add(two_types.id, "Crack", annotation_type="detection")  # the same name in another type
    free = classes.add(two_types.id, "Free")
    assert [(c.id, c.annotation_type) for c in (crack, box, free)] == [
        ("c001", "classification"),
        ("c002", "detection"),
        ("c003", "classification"),
    ]
    assert box.color == PALETTE[0]  # the palette is per type
    project = projects.get(two_types.id)
    assert project.classes_of("detection") == (box,) and project.classes_of("classification") == (crack, free)
    with pytest.raises(NameTaken):
        classes.add(two_types.id, "crack", annotation_type="detection")


def test_a_class_is_found_only_in_its_type(classes, projects, two_types):
    box = classes.add(two_types.id, "Box", annotation_type="detection")
    with pytest.raises(ClassNotFound):
        classes.edit(two_types.id, box.id, "Other")
    with pytest.raises(ClassNotFound):
        find(projects.get(two_types.id), box.id, "classification")
    assert find(projects.get(two_types.id), box.id) == box
    renamed = classes.edit(two_types.id, box.id, "Other", annotation_type="detection")
    assert renamed.name == "Other"
    assert classes.edit(two_types.id, box.id, color="#123456", annotation_type="detection").color == "#123456"


def test_a_type_the_project_does_not_have_is_type_not_found(classes, project):
    with pytest.raises(TypeNotFound):
        classes.add(project.id, "Box", annotation_type="detection")
    with pytest.raises(TypeNotFound):
        classes.reorder(project.id, [], annotation_type="detection")
    with pytest.raises(TypeNotFound):
        classes.delete(project.id, "c001", annotation_type="detection")


def test_reorder_moves_only_the_classes_of_the_type(classes, projects, two_types):
    a = classes.add(two_types.id, "A")
    box = classes.add(two_types.id, "Box", annotation_type="detection")
    b = classes.add(two_types.id, "B")
    assert classes.reorder(two_types.id, [b.id, a.id]) == (b, a)
    assert projects.get(two_types.id).classes == (b, box, a)  # the detection class keeps its place
    with pytest.raises(InvalidClassOrder):
        classes.reorder(two_types.id, [b.id, a.id, box.id])


def test_delete_counts_the_labels_of_the_class_in_its_type(projects, two_types):
    asked = []
    store = Classes(projects, lambda project_id, class_id, kind: asked.append(kind) or 0)
    box = store.add(two_types.id, "Box", annotation_type="detection")
    store.delete(two_types.id, box.id, annotation_type="detection")
    assert asked == ["detection"] and projects.get(two_types.id).classes == ()
    assert no_labels(two_types.id, box.id, "detection") == 0


def anomaly_project(projects):
    """Create a project with the anomaly type.

    Args:
        projects: the project store.

    Returns:
        The project.
    """
    return projects.create("A", types=[ANOMALY])


def test_a_new_anomaly_type_has_normal_first_and_a_defect_class(projects):
    project = anomaly_project(projects)
    normal, defect = project.classes_of(ANOMALY)
    assert (normal.name, normal.reserved, defect.name, defect.reserved) == (
        NORMAL_NAME,
        True,
        "Defect",
        False,
    )
    assert project.next_class == 3 and projects.get(project.id) == project


def test_adding_the_type_later_seeds_it_after_the_other_classes(projects, classes):
    project = projects.create("A")
    classes.add(project.id, "Crack")
    added = projects.add_type(project.id, ANOMALY)
    assert [c.id for c in added.classes_of(ANOMALY)] == ["c002", "c003"]
    assert [c.name for c in added.classes_of("classification")] == ["Crack"]


def test_the_reserved_class_cannot_be_renamed_deleted_or_moved(projects, classes):
    project = anomaly_project(projects)
    normal, defect = project.classes_of(ANOMALY)
    with pytest.raises(ClassReserved) as caught:
        classes.edit(project.id, normal.id, "Fine", annotation_type=ANOMALY)
    assert caught.value.code == "class_reserved"
    with pytest.raises(ClassReserved):
        classes.delete(project.id, normal.id, annotation_type=ANOMALY)
    with pytest.raises(ClassReserved):
        classes.reorder(project.id, [defect.id, normal.id], annotation_type=ANOMALY)
    with pytest.raises(InvalidClassOrder):
        classes.reorder(project.id, [normal.id], annotation_type=ANOMALY)


def test_the_reserved_class_can_change_colour_and_defects_are_free(projects, classes):
    project = anomaly_project(projects)
    normal, defect = project.classes_of(ANOMALY)
    assert classes.edit(project.id, normal.id, color="#112233", annotation_type=ANOMALY).color == "#112233"
    assert classes.edit(project.id, normal.id, NORMAL_NAME, annotation_type=ANOMALY).name == NORMAL_NAME
    assert classes.edit(project.id, defect.id, "Scratch", annotation_type=ANOMALY).name == "Scratch"
    extra = classes.add(project.id, "Dent", annotation_type=ANOMALY)
    order = [normal.id, extra.id, defect.id]
    assert [c.id for c in classes.reorder(project.id, order, annotation_type=ANOMALY)] == order
    classes.delete(project.id, extra.id, annotation_type=ANOMALY)


def test_no_other_class_can_take_the_name_normal(projects, classes):
    project = anomaly_project(projects)
    _, defect = project.classes_of(ANOMALY)
    with pytest.raises(NameTaken):
        classes.add(project.id, "normal", annotation_type=ANOMALY)
    with pytest.raises(NameTaken):
        classes.edit(project.id, defect.id, "NORMAL", annotation_type=ANOMALY)


def test_a_classification_class_called_normal_is_not_reserved(projects, classes):
    project = projects.create("A", types=["classification", ANOMALY])
    item = classes.add(project.id, "Normal")
    assert item.reserved is False
    classes.edit(project.id, item.id, "Fine")


def test_describe_sets_and_clears_the_description_of_a_class_and_keeps_it_on_disk(classes, projects, project):
    rose = classes.add(project.id, "Rose")
    described = classes.describe(project.id, rose.id, "  Whole flower, stem not included  ")
    assert described.description == "Whole flower, stem not included"
    assert projects.get(project.id).classes[0].description == "Whole flower, stem not included"
    assert classes.edit(project.id, rose.id, name="Red rose").description == "Whole flower, stem not included"
    assert classes.describe(project.id, rose.id, "").description == ""


def test_describe_refuses_a_text_over_the_limit(classes, project):
    rose = classes.add(project.id, "Rose")
    with pytest.raises(TextTooLong):
        classes.describe(project.id, rose.id, "x" * (CLASS_DESCRIPTION_MAX + 1))


def test_deleting_a_class_drops_its_references_only_after_the_delete_is_allowed(projects, project):
    dropped = []
    store = Classes(
        projects,
        lambda project_id, class_id, annotation_type: 2 if class_id == "c001" else 0,
        lambda project_id, class_id, annotation_type: dropped.append((class_id, annotation_type)) or 1,
    )
    a, b = store.add(project.id, "A"), store.add(project.id, "B")
    with pytest.raises(ClassInUse):
        store.delete(project.id, a.id)
    assert dropped == []
    store.delete(project.id, b.id)
    assert dropped == [("c002", "classification")]


def test_the_yolo_numbers_are_kept_once_and_never_given_twice(classes, projects):
    pid = projects.create("Boxes", types=["detection"]).id
    bowl = classes.add(pid, "bowl", annotation_type="detection").id
    cup = classes.add(pid, "cup", annotation_type="detection").id
    classes.keep_source(pid, ["a", "b", "c"], {bowl: 2}, "detection")
    classes.keep_source(pid, ["x", "y", "z"], {bowl: 0, cup: 2}, "detection")
    project = projects.get(pid)
    assert [item.source_number for item in project.classes_of("detection")] == [2, None]
    assert project.source_names_of("detection") == ("a", "b", "c")
