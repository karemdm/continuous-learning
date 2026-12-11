import json

import pytest

from continuous_learning.core.errors_projects import DamagedFile
from continuous_learning.data.media.image_records import ImageRecord
from continuous_learning.data.media.image_trash_file import TRASH_FILE, Trashed, read_trash, write_trash


def entry(key):
    return Trashed(
        ImageRecord(key, f"{key}.jpg", (), ".jpg", "x", 10, 4, 3, "2026-01-01", "g"), "2026-02-02T00:00:00Z"
    )


def test_a_project_without_a_trash_file_has_an_empty_trash(tmp_path):
    assert read_trash(tmp_path) == {}


def test_what_is_written_is_read_back_in_order(tmp_path):
    items = {"a" * 16: entry("a" * 16), "b" * 16: entry("b" * 16)}
    write_trash(tmp_path, items)
    assert read_trash(tmp_path) == items
    assert list(read_trash(tmp_path)) == ["a" * 16, "b" * 16]


def test_an_empty_trash_leaves_no_file(tmp_path):
    write_trash(tmp_path, {"a" * 16: entry("a" * 16)})
    write_trash(tmp_path, {})
    assert not (tmp_path / TRASH_FILE).exists()


def test_a_file_with_a_wrong_shape_is_damaged(tmp_path):
    (tmp_path / TRASH_FILE).write_text(json.dumps({"format_version": 1, "images": {"x": {"name": "a"}}}))
    with pytest.raises(DamagedFile):
        read_trash(tmp_path)
