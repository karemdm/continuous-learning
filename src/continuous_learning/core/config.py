"""Settings read from the environment (``CONTINUOUS_LEARNING_*``)."""

import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from continuous_learning.core.errors import DEFAULT_LANGUAGE, LANGUAGES
from continuous_learning.core.errors_projects import (
    InvalidLanguage,
    InvalidLogLevel,
    InvalidPort,
    InvalidWorkspace,
)
from continuous_learning.core.logs import DEFAULT_LEVEL, LEVELS

ENV_HOME = "CONTINUOUS_LEARNING_HOME"
ENV_PORT = "CONTINUOUS_LEARNING_PORT"
ENV_LANGUAGE = "CONTINUOUS_LEARNING_LANGUAGE"
ENV_ML_PYTHON = "CONTINUOUS_LEARNING_ML_PYTHON"
ENV_TEST_FAMILIES = "CONTINUOUS_LEARNING_TEST_FAMILIES"
ENV_LOG_LEVEL = "CONTINUOUS_LEARNING_LOG_LEVEL"
ENV_CONTAINER = (
    "CONTINUOUS_LEARNING_CONTAINER"  # set by the Docker image, where serving all interfaces is allowed
)
TRUE_TEXTS = frozenset({"1", "true", "yes", "on"})

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8095
MIN_PORT = 1024
MAX_PORT = 65535


@dataclass(frozen=True)
class Settings:
    """Process settings.

    Attributes:
        workspace: the root folder of the workspace.
        host: the address the server listens on; always the loopback address.
        port: the port the server listens on.
        language: the default language of the interface, ``pt`` or ``en``.
        ml_python: the Python that runs the ML workers; None means the Python of the server (see
            ``ml_python_path``).
        test_families: the screens offer the test families (``fake-*``), for trying the app without a
            network; never set for a person's work.
        log_level: the lowest level written to the log (``core/logs.py``).
    """

    workspace: Path
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    language: str = DEFAULT_LANGUAGE
    ml_python: Path | None = None
    test_families: bool = False
    log_level: str = DEFAULT_LEVEL

    def ml_python_path(self) -> Path:
        """Give the Python that runs the ML workers when the application manages no environment.

        The order is: the setting ``CONTINUOUS_LEARNING_ML_PYTHON``, else the Python running the server. The
        environment the application manages comes between the two (``ml/envs/envs.py``,
        ``resolve_ml_python``).

        Returns:
            The path of the interpreter.
        """
        return self.ml_python if self.ml_python is not None else Path(sys.executable)


def default_workspace() -> Path:
    """Give the default workspace folder.

    Returns:
        ``~/.continuous-learning``.
    """
    return Path.home() / ".continuous-learning"


def parse_port(value: str, where: str = ENV_PORT) -> int:
    """Validate a port number.

    Args:
        value: the text of the port.
        where: where it was given, named by the error: ``CONTINUOUS_LEARNING_PORT`` or ``--port``.

    Returns:
        The port as a number.

    Raises:
        InvalidPort: if it is not a whole number from 1024 to 65535.
    """
    text = value.strip()
    if not (text.isascii() and text.isdigit()) or not MIN_PORT <= int(text) <= MAX_PORT:
        raise InvalidPort(value, where)
    return int(text)


def parse_language(value: str) -> str:
    """Validate a language.

    Args:
        value: the language code.

    Returns:
        The code in lower case.

    Raises:
        InvalidLanguage: if it is not one of the supported languages.
    """
    language = value.strip().lower()
    if language not in LANGUAGES:
        raise InvalidLanguage(value)
    return language


def parse_log_level(value: str) -> str:
    """Validate a log level.

    Args:
        value: the level name, in any case.

    Returns:
        The name in lower case.

    Raises:
        InvalidLogLevel: if it is not one of the levels of the log.
    """
    level = value.strip().lower()
    if level not in LEVELS:
        raise InvalidLogLevel(value)
    return level


def parse_workspace(value: str) -> Path:
    """Validate the workspace path.

    Args:
        value: the text of the path; ``~`` is expanded.

    Returns:
        The absolute path.

    Raises:
        InvalidWorkspace: if the text is empty, cannot be a path or names a file.
    """
    text = value.strip()
    if not text or "\0" in text:
        raise InvalidWorkspace(value)
    path = Path(text).expanduser().absolute()
    if path.exists() and not path.is_dir():
        raise InvalidWorkspace(value)
    return path


def parse_ml_python(value: str) -> Path | None:
    """Read the path of the ML Python.

    A path that does not lead to a Python is not refused here: the device probe reports it
    (``ml_python_unavailable``) and the rest of the app works without the workers.

    Args:
        value: the text of the path; ``~`` is expanded.

    Returns:
        The absolute path, or None when the text is empty (the Python of the server is used).
    """
    text = value.strip()
    if not text or "\0" in text:
        return None
    return Path(text).expanduser().absolute()


def chosen_language(env: Mapping[str, str] | None = None) -> str:
    """Give the language of the error texts a command writes, as ``load_settings`` reads it.

    Args:
        env: the variables to read; None reads ``os.environ``.

    Returns:
        The code of ``ENV_LANGUAGE``, or ``DEFAULT_LANGUAGE`` when it is not set or not supported.
    """
    language = (os.environ if env is None else env).get(ENV_LANGUAGE, "").strip().lower()
    return language if language in LANGUAGES else DEFAULT_LANGUAGE


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    """Read the settings from the environment.

    Args:
        env: the variables to read; None reads ``os.environ``.

    Returns:
        The settings, with defaults for what is not set.
    """
    source = os.environ if env is None else env
    home = source.get(ENV_HOME)
    port = source.get(ENV_PORT)
    language = source.get(ENV_LANGUAGE)
    ml_python = source.get(ENV_ML_PYTHON)
    test_families = source.get(ENV_TEST_FAMILIES, "").strip().lower() in TRUE_TEXTS
    log_level = source.get(ENV_LOG_LEVEL)
    return Settings(
        workspace=default_workspace() if home is None else parse_workspace(home),
        port=DEFAULT_PORT if port is None else parse_port(port),
        language=DEFAULT_LANGUAGE if language is None else parse_language(language),
        ml_python=None if ml_python is None else parse_ml_python(ml_python),
        test_families=test_families,
        log_level=DEFAULT_LEVEL if log_level is None else parse_log_level(log_level),
    )
