from continuous_learning.core import threads
from continuous_learning.core.app_settings import AppSettings

DEFAULTS = {"clear_weights_after_learning": False, "learning_pace": "balanced"}


def test_everything_is_off_until_the_person_changes_it(tmp_path):
    settings = AppSettings(tmp_path)
    assert settings.read() == DEFAULTS
    assert settings.clear_weights_after_learning() is False


def test_a_change_is_written_and_read_again_by_a_new_instance(tmp_path):
    assert AppSettings(tmp_path).update(True) == {**DEFAULTS, "clear_weights_after_learning": True}
    assert AppSettings(tmp_path).clear_weights_after_learning() is True
    AppSettings(tmp_path).update(False)
    assert AppSettings(tmp_path).clear_weights_after_learning() is False


def test_a_damaged_file_means_off(tmp_path):
    (tmp_path / "settings.json").write_text("not json")
    assert AppSettings(tmp_path).read() == DEFAULTS


def test_the_pace_is_kept_applied_on_open_and_an_unknown_one_is_ignored(tmp_path):
    try:
        assert AppSettings(tmp_path).update(learning_pace="fastest")["learning_pace"] == "fastest"
        assert threads.pace() == "fastest"
        threads.set_pace("balanced")
        settings = AppSettings(tmp_path)
        assert threads.pace() == "fastest" and settings.clear_weights_after_learning() is False
        assert settings.update(learning_pace="turbo")["learning_pace"] == "fastest"
    finally:
        threads.set_pace("balanced")
