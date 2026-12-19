import pytest

from continuous_learning.core import threads
from continuous_learning.core.app_settings import AppSettings, job_max_seconds

DEFAULTS = {"clear_weights_after_learning": False, "learning_pace": "balanced", "job_max_minutes": 0}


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


def test_the_pace_is_kept_applied_on_open_and_an_unknown_one_is_refused(tmp_path):
    try:
        assert AppSettings(tmp_path).update(learning_pace="fastest")["learning_pace"] == "fastest"
        assert threads.pace() == "fastest"
        threads.set_pace("balanced")
        settings = AppSettings(tmp_path)
        assert threads.pace() == "fastest" and settings.clear_weights_after_learning() is False
        with pytest.raises(ValueError):
            settings.update(learning_pace="turbo")
        assert settings.read()["learning_pace"] == "fastest"
    finally:
        threads.set_pace("balanced")


def test_the_time_limit_of_a_job_is_kept_in_minutes_and_read_in_seconds(tmp_path):
    assert job_max_seconds(tmp_path) == 0.0
    assert AppSettings(tmp_path).update(job_max_minutes=90)["job_max_minutes"] == 90
    assert job_max_seconds(tmp_path) == 5400.0
    for wrong in (-1, 7 * 24 * 60 + 1):
        with pytest.raises(ValueError):
            AppSettings(tmp_path).update(job_max_minutes=wrong)
    assert AppSettings(tmp_path).read()["job_max_minutes"] == 90
    assert AppSettings(tmp_path).update(job_max_minutes=0)["job_max_minutes"] == 0
