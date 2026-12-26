import sys
from pathlib import Path

import pytest

from continuous_learning.core import config
from continuous_learning.core.errors_projects import (
    InvalidLanguage,
    InvalidLogLevel,
    InvalidPort,
    InvalidWorkspace,
)


def test_defaults_without_environment():
    settings = config.load_settings({})
    assert settings.workspace == Path.home() / ".continuous-learning"
    assert settings.host == "127.0.0.1"
    assert settings.port == 8095
    assert settings.language == "en"
    assert settings.test_families is False


def test_reads_the_environment(tmp_path):
    env = {
        config.ENV_HOME: str(tmp_path / "ws"),
        config.ENV_PORT: " 8096 ",
        config.ENV_LANGUAGE: "PT",
    }
    settings = config.load_settings(env)
    assert settings.workspace == tmp_path / "ws"
    assert settings.port == 8096
    assert settings.language == "pt"


def test_reads_os_environ_by_default(monkeypatch, tmp_path):
    monkeypatch.setenv(config.ENV_HOME, str(tmp_path))
    monkeypatch.delenv(config.ENV_PORT, raising=False)
    monkeypatch.delenv(config.ENV_LANGUAGE, raising=False)
    assert config.load_settings().workspace == tmp_path


def test_home_expands_the_user_folder():
    assert config.load_settings({config.ENV_HOME: "~/x"}).workspace == Path.home() / "x"


def test_relative_home_becomes_absolute():
    assert config.load_settings({config.ENV_HOME: "rel"}).workspace.is_absolute()


@pytest.mark.parametrize("value", ["", "  ", "a\0b"])
def test_invalid_home(value):
    with pytest.raises(InvalidWorkspace) as raised:
        config.load_settings({config.ENV_HOME: value})
    assert raised.value.code == "invalid_workspace"


def test_a_home_that_is_a_file_is_refused(tmp_path):
    file = tmp_path / "notes.txt"
    file.write_text("x", encoding="utf-8")
    with pytest.raises(InvalidWorkspace):
        config.load_settings({config.ENV_HOME: str(file)})


@pytest.mark.parametrize("value", ["", "abc", "80", "1023", "65536", "-1", "80.5", "٨٠٩٥"])
def test_invalid_port(value):
    with pytest.raises(InvalidPort) as raised:
        config.load_settings({config.ENV_PORT: value})
    assert raised.value.code == "invalid_port"
    assert raised.value.params == {"value": value, "where": config.ENV_PORT}


@pytest.mark.parametrize("value", ["1024", "8095", "65535"])
def test_valid_port_limits(value):
    assert config.parse_port(value) == int(value)


def test_invalid_language():
    with pytest.raises(InvalidLanguage) as raised:
        config.load_settings({config.ENV_LANGUAGE: "fr"})
    assert raised.value.code == "invalid_language"
    assert "pt, en" in str(raised.value)


@pytest.mark.parametrize(("value", "language"), [(None, "en"), (" PT ", "pt"), ("fr", "en")])
def test_chosen_language_is_the_one_set_or_the_default(value, language):
    assert config.chosen_language({} if value is None else {config.ENV_LANGUAGE: value}) == language


def test_settings_are_immutable():
    settings = config.Settings(workspace=Path("x"))
    with pytest.raises(AttributeError):
        settings.port = 1  # type: ignore[misc]


def test_the_ml_python_defaults_to_the_python_of_the_server(tmp_path):
    settings = config.load_settings({"CONTINUOUS_LEARNING_HOME": str(tmp_path)})
    assert settings.ml_python is None
    assert settings.ml_python_path() == Path(sys.executable)


def test_the_ml_python_can_point_at_another_environment(tmp_path):
    settings = config.load_settings({"CONTINUOUS_LEARNING_ML_PYTHON": f" {tmp_path / 'py.exe'} "})
    assert settings.ml_python_path() == (tmp_path / "py.exe").absolute()
    assert config.load_settings({"CONTINUOUS_LEARNING_ML_PYTHON": "  "}).ml_python is None


@pytest.mark.parametrize(
    ("value", "expected"), [("1", True), (" TRUE ", True), ("on", True), ("0", False), ("", False)]
)
def test_the_test_families_are_offered_only_when_asked(value, expected):
    assert config.load_settings({config.ENV_TEST_FAMILIES: value}).test_families is expected


def test_log_level_defaults_to_info_and_comes_from_the_environment():
    assert config.load_settings({}).log_level == "info"
    assert config.load_settings({config.ENV_LOG_LEVEL: " DEBUG "}).log_level == "debug"


def test_invalid_log_level():
    with pytest.raises(InvalidLogLevel) as raised:
        config.load_settings({config.ENV_LOG_LEVEL: "loud"})
    assert raised.value.code == "invalid_log_level"
    assert "debug, info, warning, error" in str(raised.value)
