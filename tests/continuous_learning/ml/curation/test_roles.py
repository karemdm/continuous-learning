import json

from continuous_learning.ml.curation.roles import ROLES_FILE, RoleChange, record_role_change, role_changes


def test_nothing_changed_until_a_role_is_recorded_and_each_type_keeps_its_own_change(tmp_path):
    assert role_changes(tmp_path).of("detection") is None
    stamp = record_role_change(tmp_path, "detection", ["b", "a"])
    assert role_changes(tmp_path).of("detection") == RoleChange(stamp, frozenset({"a", "b"}))
    assert role_changes(tmp_path).of("segmentation") is None  # another type did not change
    later = record_role_change(tmp_path, "segmentation", [])
    found = role_changes(tmp_path)
    assert found.of("segmentation") == RoleChange(later, frozenset())
    assert found.of("detection").changed == stamp


def test_the_project_wide_time_of_an_older_file_counts_for_every_type_without_its_own(tmp_path):
    (tmp_path / ROLES_FILE).parent.mkdir(parents=True)
    old = "2026-01-01T00:00:00+00:00"
    (tmp_path / ROLES_FILE).write_text(json.dumps({"format_version": 1, "changed": old}))
    assert role_changes(tmp_path).of("classification") == RoleChange(old, None)
    stamp = record_role_change(tmp_path, "classification", ["a"])
    found = role_changes(tmp_path)
    assert found.of("classification") == RoleChange(stamp, frozenset({"a"}))
    assert found.of("detection") == RoleChange(old, None)  # kept for the types it may concern


def test_a_damaged_file_reads_as_never_changed(tmp_path):
    (tmp_path / ROLES_FILE).parent.mkdir(parents=True)
    (tmp_path / ROLES_FILE).write_text("not json")
    assert role_changes(tmp_path).of("classification") is None
    (tmp_path / ROLES_FILE).write_text(json.dumps({"format_version": 1, "types": {"detection": {"x": 1}}}))
    assert role_changes(tmp_path).of("detection") is None
