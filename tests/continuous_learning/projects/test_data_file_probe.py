from continuous_learning.projects.data_changes import folder_entries
from continuous_learning.projects.data_file_probe import DataFileProbe, readable


def test_readable_needs_a_json_object(tmp_path):
    path = tmp_path / "tasks.json"
    path.write_text('{"tasks": []}', encoding="utf-8")
    assert readable(path)
    path.write_text("[]", encoding="utf-8")
    assert not readable(path)
    path.write_bytes(b"\xff{")
    assert not readable(path)
    assert not readable(tmp_path / "missing.json")


def test_first_damaged_names_the_file_and_skips_the_missing_ones(tmp_path):
    probe = DataFileProbe()
    assert probe.first_damaged(tmp_path, folder_entries(tmp_path)) is None
    (tmp_path / "tasks.json").write_text("{}", encoding="utf-8")
    (tmp_path / "images.json").write_text("{trunc", encoding="utf-8")
    assert probe.first_damaged(tmp_path, folder_entries(tmp_path)) == "images.json"
    (tmp_path / "tasks.json").write_text("{trunc", encoding="utf-8")
    assert probe.first_damaged(tmp_path, folder_entries(tmp_path)) == "tasks.json"
