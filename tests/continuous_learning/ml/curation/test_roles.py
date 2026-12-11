from continuous_learning.ml.curation.roles import ROLES_FILE, record_role_change, role_changed_at


def test_nothing_changed_until_a_role_is_recorded_and_the_time_is_read_back(tmp_path):
    assert role_changed_at(tmp_path) is None
    stamp = record_role_change(tmp_path)
    assert role_changed_at(tmp_path) == stamp


def test_a_damaged_file_reads_as_never_changed(tmp_path):
    (tmp_path / ROLES_FILE).parent.mkdir(parents=True)
    (tmp_path / ROLES_FILE).write_text("not json")
    assert role_changed_at(tmp_path) is None
