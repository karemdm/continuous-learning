import json

import pytest

from continuous_learning.core.errors_projects import DamagedFile, UnsupportedFormatVersion
from continuous_learning.data.media.side_files import refuse_unreadable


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
