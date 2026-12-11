from continuous_learning.core.app_settings import AppSettings


def test_everything_is_off_until_the_person_changes_it(tmp_path):
    settings = AppSettings(tmp_path)
    assert settings.read() == {"clear_weights_after_learning": False}
    assert settings.clear_weights_after_learning() is False


def test_a_change_is_written_and_read_again_by_a_new_instance(tmp_path):
    assert AppSettings(tmp_path).update(True) == {"clear_weights_after_learning": True}
    assert AppSettings(tmp_path).clear_weights_after_learning() is True
    AppSettings(tmp_path).update(False)
    assert AppSettings(tmp_path).clear_weights_after_learning() is False


def test_a_damaged_file_means_off(tmp_path):
    (tmp_path / "settings.json").write_text("not json")
    assert AppSettings(tmp_path).read() == {"clear_weights_after_learning": False}
