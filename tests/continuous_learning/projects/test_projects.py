"""Tests of projects.projects."""

import json
import os
import threading

import pytest

from continuous_learning.core.errors_projects import (
    DamagedFile,
    NameEmpty,
    NameTaken,
    ProjectBusy,
    ProjectNotFound,
    TextTooLong,
    TypeExists,
    TypeUnknown,
    WriteFailed,
)
from continuous_learning.core.workspace import Workspace
from continuous_learning.projects import projects as projects_module
from continuous_learning.projects.project_models import INSTRUCTIONS_MAX
from continuous_learning.projects.projects import Projects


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
    project = projects.create("  Flowers ", "Petals", types=["classification"])
    assert (project.id, project.name, project.description) == ("p0001", "Flowers", "Petals")
    assert project.types == ("classification",) and project.classes == ()
    data = json.loads((workspace.root / "projects" / "p0001" / "project.json").read_text(encoding="utf-8"))
    assert data["format_version"] == 1 and data["types"] == ["classification"] and "tasks" not in data
    assert projects.get("p0001") == project


@pytest.mark.parametrize(
    "annotation_type", ["keypoints", "instance_segmentation", "", "semantic_segmentation"]
)
def test_other_types_are_rejected_with_a_clear_code(projects, annotation_type):
    with pytest.raises(TypeUnknown) as caught:
        projects.create("A", types=[annotation_type])
    assert caught.value.code == "type_unknown"
    assert caught.value.params["available"] == ("classification, detection, segmentation, anomaly")
    assert projects.list_projects() == []


def test_names_are_unique_ignoring_case(projects):
    projects.create("Flowers")
    with pytest.raises(NameTaken):
        projects.create(" fLOWERS ")
    other = projects.create("Birds")
    with pytest.raises(NameTaken):
        projects.edit(other.id, "FLOWERS")
    assert projects.edit(other.id, "BIRDS").name == "BIRDS"  # own name, other case


def test_rename_keeps_the_id_and_the_folder(projects):
    project = projects.create("Old")
    renamed = projects.edit(project.id, "New")
    assert renamed.id == project.id and projects.get(project.id).name == "New"
    assert [p.id for p in projects.list_projects()] == [project.id]


def test_get_parses_the_project_file_again_only_after_it_changed(projects, workspace, monkeypatch):
    project = projects.create("Old")
    read = []
    real = projects_module.read_json
    monkeypatch.setattr(projects_module, "read_json", lambda *args, **kw: read.append(1) or real(*args, **kw))
    assert projects.get(project.id) == projects.get(project.id)
    assert projects.edit(project.id, "New") == projects.get(project.id)
    assert read == []
    Projects(workspace).edit(project.id, "Other name")  # another process writes the file
    assert projects.get(project.id).name == "Other name" and len(read) == 2  # its write, then this read


class WriteDuringRead:
    """Stands for ``read_json``: the first call reads the file, then writes before giving the content."""

    def __init__(self, real, write):
        self.real = real
        self.write = write
        self.done = False

    def __call__(self, *args, **kwargs):
        data = self.real(*args, **kwargs)
        if not self.done:
            self.done = True
            self.write()
        return data


def same_stamp(info):
    return (1, 1)


def test_a_read_that_a_write_of_this_process_overtakes_is_not_kept(projects, monkeypatch):
    monkeypatch.setattr(projects_module, "file_stamp", same_stamp)
    project = projects.create("Old")
    projects.forget(project.id)
    overtake = WriteDuringRead(projects_module.read_json, lambda: projects.edit(project.id, "New"))
    monkeypatch.setattr(projects_module, "read_json", overtake)
    assert projects.get(project.id).name == "Old"  # this read started before the write
    assert projects.get(project.id).name == "New"


def test_a_project_restored_from_the_trash_is_read_again_with_the_same_stamp(projects, monkeypatch):
    monkeypatch.setattr(projects_module, "file_stamp", same_stamp)
    project = projects.create("Old")
    target = projects.delete(project.id)
    data = json.loads((target / "project.json").read_text(encoding="utf-8"))
    (target / "project.json").write_text(json.dumps({**data, "name": "New"}), encoding="utf-8")
    projects.restore(target, project.id)
    assert projects.get(project.id).name == "New"


def test_a_project_can_be_restored_under_a_new_name_only_when_the_name_is_free(projects):
    first = projects.create("Same")
    target = projects.delete(first.id)
    projects.create("Same")
    with pytest.raises(NameTaken):
        projects.restore(target, first.id)
    with pytest.raises(NameTaken):
        projects.restore(target, first.id, "same")
    assert projects.restore(target, first.id, "  Same (2) ") == "Same (2)"
    assert projects.get(first.id).name == "Same (2)"
    assert target.exists() is False


def test_get_and_update_of_a_missing_project(projects):
    with pytest.raises(ProjectNotFound) as caught:
        projects.get("p0042")
    assert caught.value.params == {"project": "p0042"}
    with pytest.raises(ProjectNotFound):
        projects.edit("p0042", "x")


@pytest.mark.parametrize(
    "alias", ["..\\projects\\p0001", "../projects/p0001", "p0001/.", "P0001", "p1", "p0001\n"]
)
def test_an_id_not_shaped_like_a_project_id_names_no_project(projects, alias):
    projects.create("a")
    with pytest.raises(ProjectNotFound):
        projects.get(alias)
    with pytest.raises(ProjectNotFound):
        projects.path_of(alias)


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


def test_a_project_is_busy_only_inside_the_block_even_when_it_raises(projects):
    project = projects.create("A")
    with pytest.raises(RuntimeError), projects.busy(project.id, "export"):
        assert projects.busy_reason(project.id) == "export"
        raise RuntimeError
    assert projects.busy_reason(project.id) is None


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
    assert projects.list_projects() == []


def test_the_name_of_a_project_with_a_damaged_data_file_stays_taken(projects):
    project = projects.create("A")
    (projects.path_of(project.id) / "tasks.json").write_text("{oops", encoding="utf-8")
    with pytest.raises(NameTaken):
        projects.create("a")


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
    assert {d.file for d in listing.damaged} == {"project.json"}


def test_scan_reads_a_data_file_again_only_after_it_changed(projects):
    project = projects.create("A")
    tasks = projects.path_of(project.id) / "tasks.json"
    tasks.write_text('{"tasks": []}', encoding="utf-8")
    assert [p.id for p in projects.scan().projects] == [project.id]
    tasks.write_text("{trunc", encoding="utf-8")
    assert [(d.id, d.file) for d in projects.scan().damaged] == [(project.id, "tasks.json")]
    tasks.write_text('{"tasks": [1]}', encoding="utf-8")
    assert projects.scan().damaged == []


def test_a_damaged_project_can_still_be_moved_to_the_trash(projects):
    project = projects.create("A")
    (projects.path_of(project.id) / "project.json").write_text("{oops", encoding="utf-8")
    target = projects.delete(project.id)
    assert target.is_dir() and not projects.path_of(project.id).exists()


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


def test_ordinary_names_with_symbols_and_emoji_are_still_fine(projects):
    assert projects.create("a/b").name == "a/b"
    assert projects.create("😀").name == "😀"
    assert projects.create("v1.2").name == "v1.2"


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
        Projects(opened).edit("p0001", description="Tiles of a press")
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


def test_create_with_several_types_keeps_the_order_and_counts_a_repeat_once(projects):
    project = projects.create("A", types=["detection", "classification", "detection"])
    assert project.types == ("detection", "classification")
    data = json.loads((projects.path_of(project.id) / "project.json").read_text(encoding="utf-8"))
    assert data["format_version"] == 2 and data["types"] == ["detection", "classification"]
    assert projects.get(project.id) == project


def test_add_type_appends_it_once_and_refuses_the_rest(projects):
    project = projects.create("A")
    with pytest.raises(TypeUnknown):
        projects.add_type(project.id, "keypoints")
    assert projects.add_type(project.id, "detection").types == ("classification", "detection")
    with pytest.raises(TypeExists) as caught:
        projects.add_type(project.id, "detection")
    assert (caught.value.code, caught.value.params) == ("type_exists", {"type": "detection"})


def test_a_busy_source_adds_its_reasons_to_the_marks(projects):
    project = projects.create("Flowers")
    projects.add_busy_source(lambda project_id: ["ml_train j7"] if project_id == project.id else [])
    assert projects.busy_reason(project.id) == "ml_train j7"
    projects.mark_busy(project.id, "export")
    assert projects.busy_reason(project.id) == "export, ml_train j7"
    projects.mark_busy(project.id, "import")
    projects.add_busy_source(
        lambda project_id: ["import_images", "export_dataset"] if project_id == project.id else []
    )
    assert projects.busy_reason(project.id) == "export, import, ml_train j7"
    assert projects.busy_reason("p9999") is None
    with pytest.raises(ProjectBusy):
        projects.delete(project.id)


def test_instruct_keeps_the_labeling_instructions_and_an_empty_text_clears_them(projects, workspace):
    created = projects.create("Flowers")
    assert projects.instruct(created.id, " Box every open flower.\nSkip buds. ").instructions == (
        "Box every open flower.\nSkip buds."
    )
    assert projects.get(created.id).instructions == "Box every open flower.\nSkip buds."
    with pytest.raises(TextTooLong):
        projects.instruct(created.id, "x" * (INSTRUCTIONS_MAX + 1))
    assert projects.instruct(created.id, "").instructions == ""


def test_the_listing_shows_the_later_of_the_edit_and_the_last_write_of_the_data(projects, workspace):
    project = projects.create("Flowers")
    folder = projects.path_of(project.id)
    later = 4_000_000_000  # 2096: after any edit made now
    (folder / "images.json").write_text("{}", encoding="utf-8")
    os.utime(folder / "images.json", (later, later))
    listed = projects.scan().projects[0]
    assert listed.updated > project.updated and listed.updated.startswith("2096")
    assert projects.get(project.id).updated == project.updated  # nothing is written
    assert projects.with_data_changes(projects.get(project.id)).updated == listed.updated


def test_a_job_that_only_reads_the_images_is_left_out_when_the_files_stay(projects):
    project = projects.create("Flowers")
    projects.add_busy_source(
        lambda project_id: ["curation_health", "ml_embed"] if project_id == project.id else []
    )
    assert projects.busy_reason(project.id) == "curation_health, ml_embed"
    assert projects.busy_reason(project.id, reading_ok=True) == "ml_embed"
