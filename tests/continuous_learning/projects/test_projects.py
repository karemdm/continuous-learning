import json
import threading
from dataclasses import replace

import pytest

from continuous_learning.core.errors import (
    DamagedFile,
    InvalidName,
    LastType,
    NameEmpty,
    NameTaken,
    NameTooLong,
    ProjectBusy,
    ProjectNotFound,
    TypeExists,
    TypeNotAvailable,
    TypeNotFound,
    TypeRequired,
    WriteFailed,
)
from continuous_learning.core.workspace import Workspace
from continuous_learning.projects import projects as projects_module
from continuous_learning.projects.projects import (
    AVAILABLE_TYPES,
    DESCRIPTION_MAX,
    KNOWN_TYPES,
    NAME_MAX,
    ProjectClass,
    Projects,
    clean_name,
    name_key,
    require_type,
)


@pytest.fixture
def workspace(tmp_path):
    with Workspace.open(tmp_path / "ws") as opened:
        yield opened


@pytest.fixture
def projects(workspace):
    return Projects(workspace)


def deny(source, target):
    raise PermissionError


def fail(current):
    raise NameEmpty


def test_create_writes_the_project_file(projects, workspace):
    project = projects.create("  Flowers ", "Petals", "classification")
    assert (project.id, project.name, project.description) == ("p0001", "Flowers", "Petals")
    assert project.types == ("classification",) and project.classes == ()
    data = json.loads((workspace.root / "projects" / "p0001" / "project.json").read_text(encoding="utf-8"))
    assert data["format_version"] == 1 and data["types"] == ["classification"] and "tasks" not in data
    assert projects.get("p0001") == project


@pytest.mark.parametrize("annotation_type", ["keypoints", "segmentation", "", "panoptic_segmentation"])
def test_other_types_are_rejected_with_a_clear_code(projects, annotation_type):
    with pytest.raises(TypeNotAvailable) as caught:
        projects.create("A", annotation_type=annotation_type)
    assert caught.value.code == "type_not_available"
    assert caught.value.params["available"] == (
        "classification, detection, instance_segmentation, semantic_segmentation, anomaly"
    )
    assert projects.list_projects() == []


def test_names_are_trimmed_limited_and_not_empty(projects):
    with pytest.raises(NameEmpty):
        projects.create("   ")
    with pytest.raises(NameTooLong):
        projects.create("x" * (NAME_MAX + 1))
    with pytest.raises(NameTooLong):
        projects.create("ok", "d" * (DESCRIPTION_MAX + 1))
    assert projects.create("x" * NAME_MAX).name == "x" * NAME_MAX


def test_names_are_unique_ignoring_case(projects):
    projects.create("Flowers")
    with pytest.raises(NameTaken):
        projects.create(" fLOWERS ")
    other = projects.create("Birds")
    with pytest.raises(NameTaken):
        projects.rename(other.id, "FLOWERS")
    assert projects.rename(other.id, "BIRDS").name == "BIRDS"  # own name, other case


def test_rename_keeps_the_id_and_the_folder(projects):
    project = projects.create("Old")
    renamed = projects.rename(project.id, "New")
    assert renamed.id == project.id and projects.get(project.id).name == "New"
    assert [p.id for p in projects.list_projects()] == [project.id]


def test_description_can_be_changed_and_emptied(projects):
    project = projects.create("A", "first")
    assert projects.set_description(project.id, " second ").description == "second"
    assert projects.set_description(project.id, "").description == ""
    with pytest.raises(NameTooLong):
        projects.set_description(project.id, "d" * (DESCRIPTION_MAX + 1))


def test_get_and_update_of_a_missing_project(projects):
    with pytest.raises(ProjectNotFound) as caught:
        projects.get("p0042")
    assert caught.value.params == {"project": "p0042"}
    with pytest.raises(ProjectNotFound):
        projects.rename("p0042", "x")


def test_list_is_ordered_by_id_and_empty_at_first(projects):
    assert projects.list_projects() == []
    for name in ("b", "a", "c"):
        projects.create(name)
    assert [p.name for p in projects.list_projects()] == ["b", "a", "c"]


def test_ids_are_never_reused_after_a_delete(projects):
    first = projects.create("A")
    projects.delete(first.id)
    again = projects.create("A")  # the name is free again, the id is not
    assert (first.id, again.id) == ("p0001", "p0002")


def test_delete_moves_the_folder_to_the_trash(projects, workspace):
    project = projects.create("A")
    (projects.path_of(project.id) / "extra.txt").write_text("keep me", encoding="utf-8")
    target = projects.delete(project.id)
    assert not projects.path_of(project.id).exists()
    assert target.parent == workspace.root / "trash" and target.name.startswith("p0001-")
    assert (target / "extra.txt").read_text(encoding="utf-8") == "keep me"
    assert (target / "project.json").is_file()
    with pytest.raises(ProjectNotFound):
        projects.get(project.id)


def test_two_deleted_projects_keep_both_copies(projects, workspace):
    project = projects.create("A")
    projects.delete(project.id)
    projects.create("A")
    projects.delete("p0002")
    assert len(list((workspace.root / "trash").iterdir())) == 2


def test_busy_project_cannot_be_deleted(projects):
    project = projects.create("A")
    projects.mark_busy(project.id, "job j1")
    with pytest.raises(ProjectBusy) as caught:
        projects.delete(project.id)
    assert caught.value.code == "project_busy" and caught.value.params["reason"] == "job j1"
    assert caught.value.params["project"] == "A" and caught.value.params["project_id"] == project.id
    assert project.id not in str(caught.value)  # the text names the project, not its id
    assert projects.get(project.id).name == "A"
    projects.clear_busy(project.id, "job j1")
    projects.delete(project.id)


def test_busy_marks_add_up_and_clear_one_by_one(projects):
    project = projects.create("A")
    projects.mark_busy(project.id, "job j1")
    projects.mark_busy(project.id, "job j1")
    projects.mark_busy(project.id, "job j2")
    assert projects.busy_reason(project.id) == "job j1, job j2"
    projects.clear_busy(project.id, "job j2")
    projects.clear_busy(project.id, "job j1")
    assert projects.busy_reason(project.id) == "job j1"
    projects.clear_busy(project.id, "job j1")
    projects.clear_busy(project.id, "job j1")  # clearing too much does nothing
    projects.clear_busy("p9999", "none")
    assert projects.busy_reason(project.id) is None
    projects.delete(project.id)


def test_a_failed_move_surfaces_write_failed(projects, monkeypatch):
    project = projects.create("A")
    monkeypatch.setattr("continuous_learning.projects.projects.os.replace", deny)
    with pytest.raises(WriteFailed):
        projects.delete(project.id)


def test_projects_persist_across_reopen(tmp_path):
    with Workspace.open(tmp_path) as workspace:
        Projects(workspace).create("Flowers", "d")
    with Workspace.open(tmp_path) as workspace:
        store = Projects(workspace)
        assert [p.name for p in store.list_projects()] == ["Flowers"]
        assert store.create("Birds").id == "p0002"


def test_damaged_project_file_surfaces_damaged_file(projects):
    project = projects.create("A")
    (projects.path_of(project.id) / "project.json").write_text("{oops", encoding="utf-8")
    with pytest.raises(DamagedFile):
        projects.get(project.id)
    with pytest.raises(DamagedFile):
        projects.list_projects()


def test_update_that_raises_writes_nothing(projects):
    project = projects.create("A")
    with pytest.raises(NameEmpty):
        projects.update(project.id, fail)
    assert projects.get(project.id) == project


def test_concurrent_creates_get_distinct_ids_and_one_wins_a_name(projects):
    results: list[str] = []
    errors: list[Exception] = []

    def make(name):
        try:
            results.append(projects.create(name).id)
        except NameTaken as error:
            errors.append(error)

    threads = [threading.Thread(target=make, args=("same" if i < 4 else f"n{i}",)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(results) == len(set(results)) == 5 and len(errors) == 3


def test_lock_is_reentrant_and_per_project(projects):
    with projects.lock("p0001"), projects.lock("p0001"), projects.lock("p0002"):
        pass


def test_scan_of_an_empty_workspace_is_empty(projects):
    listing = projects.scan()
    assert listing.projects == [] and listing.damaged == []


def test_scan_separates_damaged_folders_and_keeps_the_good_projects(projects):
    good = projects.create("Good")
    bad = projects.create("Bad")
    newer = projects.create("Newer")
    shape = projects.create("Shape")
    (projects.path_of(bad.id) / "project.json").write_text("{oops", encoding="utf-8")
    (projects.path_of(newer.id) / "project.json").write_text('{"format_version": 99}', encoding="utf-8")
    (projects.path_of(shape.id) / "project.json").write_text('{"format_version": 1}', encoding="utf-8")
    (projects.folder / "p0099").mkdir()
    (projects.folder / "stray.txt").write_text("x", encoding="utf-8")
    listing = projects.scan()
    assert [p.id for p in listing.projects] == [good.id]
    assert [(d.id, d.code) for d in listing.damaged] == [
        (bad.id, "damaged_file"),
        (newer.id, "unsupported_format_version"),
        (shape.id, "damaged_file"),
        ("p0099", "damaged_file"),
    ]


def test_a_damaged_project_does_not_block_creating_another(projects):
    bad = projects.create("Bad")
    (projects.path_of(bad.id) / "project.json").write_text("{oops", encoding="utf-8")
    assert projects.create("Other").name == "Other"


def test_edit_changes_name_and_description_in_one_write(projects):
    project = projects.create("A", "old")
    changed = projects.edit(project.id, name=" B ", description="new")
    assert (changed.name, changed.description) == ("B", "new")
    assert projects.edit(project.id).name == "B"
    assert projects.edit(project.id, description="").description == ""


def test_edit_with_one_bad_value_changes_nothing(projects):
    project = projects.create("A", "old")
    projects.create("Taken")
    with pytest.raises(NameTooLong):
        projects.edit(project.id, name="ok", description="x" * (DESCRIPTION_MAX + 1))
    with pytest.raises(NameTaken):
        projects.edit(project.id, name="taken", description="new")
    assert projects.get(project.id) == project


def test_names_are_compared_in_nfc_and_stored_composed(projects):
    created = projects.create("Ação")  # composed
    with pytest.raises(NameTaken):
        projects.create("Ac\u0327a\u0303o")  # combining cedilla and tilde (NFD)
    other = projects.create("Birds")
    assert projects.rename(other.id, "Ac\u0327a\u0303o2").name == "Ação2"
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


def test_ordinary_names_with_symbols_and_emoji_are_still_fine(projects):
    assert projects.create("a/b").name == "a/b"
    assert projects.create("😀").name == "😀"
    assert projects.create("v1.2").name == "v1.2"


@pytest.fixture
def with_detection(monkeypatch):
    """Make ``detection`` available, as the release that brings boxes will."""
    monkeypatch.setattr(projects_module, "AVAILABLE_TYPES", ("classification", "detection"))


def test_the_released_project_file_reads_as_the_classification_type(released_workspace):
    with Workspace.open(released_workspace) as opened:
        project = Projects(opened).get("p0001")
    assert project.types == ("classification",)
    assert [(c.id, c.name, c.annotation_type) for c in project.classes] == [
        ("c001", "Crack", "classification"),
        ("c002", "Free", "classification"),
    ]
    assert project.classes_of("classification") == project.classes and project.classes_of("detection") == ()


def test_a_change_writes_format_1_with_types_and_the_released_class_shape(released_workspace):
    path = released_workspace / "projects" / "p0001" / "project.json"
    before = json.loads(path.read_text(encoding="utf-8"))
    with Workspace.open(released_workspace) as opened:
        Projects(opened).set_description("p0001", "Tiles of a press")
    after = json.loads(path.read_text(encoding="utf-8"))
    assert after["format_version"] == 1 and after["types"] == ["classification"] and "tasks" not in after
    assert after["classes"] == before["classes"]  # no "type" key for classification: the released shape
    assert set(after) == set(before) - {"tasks"} | {"types"}


def test_types_win_over_the_legacy_key_and_a_bad_list_is_a_damaged_file(projects):
    project = projects.create("A")
    path = projects.path_of(project.id) / "project.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["tasks"] = ["something else"]
    path.write_text(json.dumps(data), encoding="utf-8")
    assert projects.get(project.id).types == ("classification",)
    for bad in ([], ["classification", "classification"], [3]):
        data["types"] = bad
        path.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(DamagedFile):
            projects.get(project.id)


def test_a_project_file_without_any_type_list_is_classification(projects):
    project = projects.create("A")
    path = projects.path_of(project.id) / "project.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["types"]
    path.write_text(json.dumps(data), encoding="utf-8")
    assert projects.get(project.id).types == ("classification",)


def test_create_with_several_types_keeps_the_order_and_counts_a_repeat_once(projects, with_detection):
    project = projects.create("A", types=["detection", "classification", "detection"])
    assert project.types == ("detection", "classification")
    data = json.loads((projects.path_of(project.id) / "project.json").read_text(encoding="utf-8"))
    assert data["format_version"] == 2 and data["types"] == ["detection", "classification"]
    assert projects.get(project.id) == project


def test_create_needs_a_type_and_only_available_ones(projects):
    with pytest.raises(TypeRequired) as caught:
        projects.create("A", types=[])
    assert caught.value.code == "type_required"
    with pytest.raises(TypeNotAvailable):
        projects.create("A", types=["classification", "keypoints"])
    assert projects.list_projects() == []
    assert KNOWN_TYPES[0] == "classification" and set(AVAILABLE_TYPES) <= set(KNOWN_TYPES)


def test_add_type_appends_it_once_and_refuses_the_rest(projects, with_detection):
    project = projects.create("A")
    with pytest.raises(TypeNotAvailable):
        projects.add_type(project.id, "keypoints")
    assert projects.add_type(project.id, "detection").types == ("classification", "detection")
    with pytest.raises(TypeExists) as caught:
        projects.add_type(project.id, "detection")
    assert (caught.value.code, caught.value.params) == ("type_exists", {"type": "detection"})


def test_remove_type_drops_its_classes_and_goes_back_to_format_1(projects, with_detection):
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


def test_remove_type_refuses_an_unknown_the_last_and_a_busy_one(projects, with_detection):
    project = projects.create("A", types=["classification", "detection"])
    with pytest.raises(TypeNotFound) as caught:
        projects.remove_type(project.id, "semantic_segmentation")
    assert (caught.value.code, caught.value.params) == ("type_not_found", {"type": "semantic_segmentation"})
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


def test_a_busy_source_adds_its_reasons_to_the_marks(projects):
    project = projects.create("Flowers")
    projects.add_busy_source(lambda project_id: ["ml_train j7"] if project_id == project.id else [])
    assert projects.busy_reason(project.id) == "ml_train j7"
    projects.mark_busy(project.id, "export")
    assert projects.busy_reason(project.id) == "export, ml_train j7"
    assert projects.busy_reason("p9999") is None
    with pytest.raises(ProjectBusy):
        projects.delete(project.id)
