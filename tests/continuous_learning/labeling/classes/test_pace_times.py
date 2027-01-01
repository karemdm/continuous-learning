from continuous_learning.labeling.classes.pace_times import PaceTimes, load_rows, pace_name, save_rows
from continuous_learning.projects.data_changes import is_index


def test_the_times_file_is_named_as_a_label_index_so_an_archive_leaves_it_out():
    assert pace_name("detection") == "labels.detection.pace.index.json"
    assert is_index(pace_name("classification"))


def test_saved_rows_read_back_and_a_damaged_file_reads_as_nothing(tmp_path):
    path = tmp_path / pace_name("detection")
    assert load_rows(path) == {}
    rows = {"a": ((5, 10), "2026-12-01T10:00:00+00:00"), "b": ((6, 11), "")}
    save_rows(path, rows)
    assert load_rows(path) == rows
    path.write_text('{"format_version": 1, "rows": {"a": [1]}}', encoding="utf-8")
    assert load_rows(path) == {}
    path.write_text("[]", encoding="utf-8")
    assert load_rows(path) == {}
    path.write_text('{"format_version": 99, "rows": {}}', encoding="utf-8")
    assert load_rows(path) == {}


def test_the_rows_are_read_once_and_saved_only_when_they_change(tmp_path):
    path = tmp_path / pace_name("detection")
    rows = {"a": ((5, 10), "")}
    save_rows(path, rows)
    times = PaceTimes()
    assert times.rows(path) == rows
    path.unlink()
    assert times.rows(path) == rows  # kept in memory
    times.keep(path, dict(rows))
    assert not path.exists()  # unchanged: not saved
    times.keep(path, {})
    assert load_rows(path) == {}
    assert path.exists()
