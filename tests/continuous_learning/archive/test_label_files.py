import json
import zipfile

import pytest
from tests.continuous_learning.archive.test_importer import never, no_progress, rewrite

from continuous_learning.archive.importer import import_archive
from continuous_learning.archive.label_files import (
    INT_MAX,
    bounded_int,
    check_label_file,
    class_ids_of,
    read_json,
)
from continuous_learning.archive.writer import write_archive
from continuous_learning.core.errors_archive import ArchiveDamaged
from continuous_learning.core.workspace import Workspace
from continuous_learning.projects.projects import Projects

CLASSES = {"classification": frozenset({"c001"})}
STAMP = {"class": "c001", "source": "human", "at": "2026-01-01T00:00:00Z"}
GUESS = {"class": "c001", "level": "likely", "score": 0.9}


def label(**changes):
    block = {"format_version": 1, "image_id": "ab", "rev": 1, "image_classes": [], "suggestions": [GUESS]}
    return json.dumps({**block, **changes}).encode()


def test_a_label_of_the_project_is_accepted():
    check_label_file("labels/ab.json", label(image_classes=[STAMP]), CLASSES)


@pytest.mark.parametrize(
    "changes",
    [
        {"image_classes": ["c001"]},
        {"image_classes": [{**STAMP, "class": "c404"}]},
        {"suggestions": [{**GUESS, "class": "c999"}]},
        {"suggestions": [{**GUESS, "level": "bogus"}]},
        {"suggestions": [{**GUESS, "score": "high"}]},
        {"format_version": 99},
    ],
)
def test_a_label_the_app_could_not_read_or_with_an_unknown_class_or_level_is_refused(changes):
    with pytest.raises((KeyError, TypeError, ValueError, AttributeError)):
        check_label_file("labels/ab.json", label(**changes), CLASSES)


@pytest.mark.parametrize("relative", ["a/b/c.json", "x.json"])
def test_a_label_path_that_is_not_folder_and_file_is_ignored(relative):
    check_label_file(relative, b"not even json", CLASSES)


def test_without_the_classes_of_the_project_only_the_shape_is_checked():
    check_label_file("labels/ab.json", label(suggestions=[{**GUESS, "class": "c999"}]), None)
    with pytest.raises(AttributeError):
        check_label_file("labels/ab.json", label(image_classes=["c001"]), None)


def test_the_classes_are_read_by_annotation_type():
    project = {"classes": [{"id": "c001"}, {"id": "c002", "type": "anomaly"}]}
    found = class_ids_of(json.dumps(project).encode())
    assert found == {"classification": {"c001"}, "anomaly": {"c002"}}
    assert class_ids_of(b"[") is None
    assert class_ids_of(b"[" * 100_000 + b"]" * 100_000) is None


def test_an_integer_no_file_of_the_app_holds_is_refused():
    assert bounded_int(str(INT_MAX)) == INT_MAX and bounded_int(str(-INT_MAX)) == -INT_MAX
    with pytest.raises(ValueError):
        bounded_int(str(INT_MAX + 1))


@pytest.mark.parametrize("data", [b"[" * 100_000 + b"]" * 100_000, b'{"a": 1' + b"0" * 300 + b"}", b"\xff"])
def test_json_nested_too_deep_with_a_huge_integer_or_not_utf8_is_a_value_error(data):
    with pytest.raises(ValueError):
        read_json(data)


def nested_label(_):
    return b"[" * 100_000 + b"]" * 100_000


def test_a_label_with_an_integer_no_file_of_the_app_holds_is_refused():
    with pytest.raises(ValueError):
        check_label_file("labels/ab.json", label(rev=10**300), CLASSES)


def test_an_archive_with_a_label_nested_too_deep_is_damaged(kit, tmp_path):
    write_archive(kit.projects, kit.pid, tmp_path / "a.zip")
    with zipfile.ZipFile(tmp_path / "a.zip") as archive:
        member = next(name for name in archive.namelist() if name.startswith("project/labels/"))
    rewrite(tmp_path / "a.zip", tmp_path / "b.zip", member, nested_label)
    with Workspace.open(tmp_path / "other") as workspace:
        projects = Projects(workspace)
        with pytest.raises(ArchiveDamaged) as error:
            import_archive(projects, tmp_path / "b.zip", no_progress, never)
        assert member in str(error.value.params)
        assert projects.list_projects() == []


@pytest.mark.parametrize(
    "tamper",
    [
        lambda data: {**data, "image_classes": ["c404"]},
        lambda data: {**data, "suggestions": [{**GUESS, "class": "c999"}]},
        lambda data: {**data, "suggestions": [{**GUESS, "level": "bogus"}]},
    ],
)
def test_an_archive_with_a_label_naming_an_unknown_class_or_level_is_refused_before_any_write(
    kit, tmp_path, tamper
):
    write_archive(kit.projects, kit.pid, tmp_path / "a.zip")
    with zipfile.ZipFile(tmp_path / "a.zip") as archive:
        member = next(name for name in archive.namelist() if name.startswith("project/labels/"))
    rewrite(
        tmp_path / "a.zip",
        tmp_path / "b.zip",
        member,
        lambda raw: json.dumps(tamper(json.loads(raw))).encode(),
    )
    with Workspace.open(tmp_path / "other") as workspace:
        projects = Projects(workspace)
        with pytest.raises(ArchiveDamaged) as error:
            import_archive(projects, tmp_path / "b.zip", no_progress, never)
        assert member in str(error.value.params)
        assert projects.list_projects() == []
