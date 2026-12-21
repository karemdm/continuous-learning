import json

import pytest

from continuous_learning.core.errors_projects import DamagedFile, UnsupportedFormatVersion
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media import side_files as side_files_module
from continuous_learning.data.media.side_files import SideFile, SideFormat, read_value, refuse_unreadable
from continuous_learning.projects.projects import Projects


def test_a_missing_or_readable_file_may_be_replaced(tmp_path):
    path = tmp_path / "tags.json"
    refuse_unreadable(path, 1)
    path.write_text(json.dumps({"format_version": 1}), encoding="utf-8")
    refuse_unreadable(path, 1)


def test_a_damaged_or_newer_file_is_refused(tmp_path):
    path = tmp_path / "tags.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(DamagedFile):
        refuse_unreadable(path, 1)
    path.write_text(json.dumps({"format_version": 2}), encoding="utf-8")
    with pytest.raises(UnsupportedFormatVersion):
        refuse_unreadable(path, 1)


def _parse(data):
    return dict(data["items"])


def _dump(value):
    return {"items": value} if value else None


def _forget(value, gone):
    before = len(value)
    for key in gone:
        value.pop(key, None)
    return len(value) != before


FORMAT = SideFormat("items.json", 1, _parse, _dump, dict, dict, _forget)


@pytest.fixture
def projects(tmp_path):
    with Workspace.open(tmp_path / "ws") as workspace:
        yield Projects(workspace)


def test_a_side_file_is_written_read_back_and_removed_when_empty(projects):
    pid = projects.create("Flowers").id
    side = SideFile(projects, FORMAT)
    assert side.load(pid) == {}
    side.save(pid, {"a": 1})
    assert json.loads(side.path(pid).read_text(encoding="utf-8")) == {"format_version": 1, "items": {"a": 1}}
    loaded = side.load(pid)
    loaded["b"] = 2
    assert side.load(pid) == {"a": 1}  # the caller changes a copy, not the cache
    side.save(pid, {})
    assert not side.path(pid).exists()


def test_a_damaged_side_file_reads_as_empty_and_is_never_replaced(projects):
    pid = projects.create("Flowers").id
    side = SideFile(projects, FORMAT)
    side.path(pid).write_text("{not json", encoding="utf-8")
    assert side.load(pid) == {}
    side.discard(pid, ["a"])
    with pytest.raises(DamagedFile):
        side.save(pid, {"a": 1})
    assert side.path(pid).read_text(encoding="utf-8") == "{not json"


def test_discard_forgets_only_the_given_images(projects):
    pid = projects.create("Flowers").id
    side = SideFile(projects, FORMAT)
    side.save(pid, {"a": 1, "b": 2})
    side.discard(pid, ["a", "z"])
    assert side.load(pid) == {"b": 2}
    side.discard(pid, ["b"])
    assert not side.path(pid).exists()


def test_read_value_reads_a_file_without_a_store(tmp_path):
    path = tmp_path / "items.json"
    assert read_value(path, FORMAT) == {}
    path.write_text(json.dumps({"format_version": 1, "items": {"a": 1}}), encoding="utf-8")
    assert read_value(path, FORMAT) == {"a": 1}
    path.write_text(json.dumps({"format_version": 2, "items": {"a": 1}}), encoding="utf-8")
    assert read_value(path, FORMAT) == {}


def test_a_write_or_a_removal_is_read_back_even_with_the_same_stamp(projects, monkeypatch):
    monkeypatch.setattr(side_files_module, "file_stamp", lambda info: (1, 1))
    pid = projects.create("Flowers").id
    side = SideFile(projects, FORMAT)
    side.save(pid, {"a": 1})
    assert side.load(pid) == {"a": 1}
    side.save(pid, {"b": 2})
    assert side.load(pid) == {"b": 2}
    side.save(pid, {})
    side.path(pid).write_text(json.dumps({"format_version": 1, "items": {"c": 3}}), encoding="utf-8")
    assert side.load(pid) == {"c": 3}  # written by another program after the removal
