import json

import pytest

from continuous_learning.core.errors_projects import DamagedFile
from continuous_learning.data.media.image_trash_file import (
    TRASH_FILE,
    Trashed,
    read_trash,
    read_trash_tasks,
    write_trash,
)
from continuous_learning.projects.image_records import ImageRecord
from continuous_learning.projects.task_models import Task


def entry(key):
    return Trashed(
        ImageRecord(key, f"{key}.jpg", (), ".jpg", "x", 10, 4, 3, "2026-01-01", "g"), "2026-02-02T00:00:00Z"
    )


def test_a_project_without_a_trash_file_has_an_empty_trash(tmp_path):
    assert read_trash(tmp_path) == {}


def test_what_is_written_is_read_back_in_order(tmp_path):
    placed = Trashed(entry("b" * 16).record, "2026-02-02T00:00:00Z", (3, "c" * 16))
    items = {"a" * 16: entry("a" * 16), "b" * 16: placed}
    write_trash(tmp_path, items)
    assert read_trash(tmp_path) == items
    assert list(read_trash(tmp_path)) == ["a" * 16, "b" * 16]


def test_a_trashed_task_is_kept_while_one_of_its_images_is_in_the_trash(tmp_path):
    kept, gone = Task(1, "A", "t", None, ("a" * 16, "z" * 16)), Task(2, "B", "t", None, ("y" * 16,))
    write_trash(tmp_path, {"a" * 16: entry("a" * 16)}, [kept, gone])
    assert read_trash_tasks(tmp_path) == {1: kept}
    write_trash(tmp_path, {"a" * 16: entry("a" * 16)})
    assert read_trash_tasks(tmp_path) == {}


def test_an_empty_trash_leaves_no_file(tmp_path):
    write_trash(tmp_path, {"a" * 16: entry("a" * 16)})
    write_trash(tmp_path, {})
    assert not (tmp_path / TRASH_FILE).exists()


def test_a_file_with_a_wrong_shape_is_damaged(tmp_path):
    (tmp_path / TRASH_FILE).write_text(json.dumps({"format_version": 1, "images": {"x": {"name": "a"}}}))
    with pytest.raises(DamagedFile):
        read_trash(tmp_path)
