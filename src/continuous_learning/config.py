"""Settings read from the environment (``CONTINUOUS_LEARNING_*``)."""

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from continuous_learning.errors import (
    DEFAULT_LANGUAGE,
    LANGUAGES,
    InvalidLanguage,
    InvalidPort,
    InvalidWorkspace,
)

ENV_HOME = "CONTINUOUS_LEARNING_HOME"
ENV_PORT = "CONTINUOUS_LEARNING_PORT"
ENV_LANGUAGE = "CONTINUOUS_LEARNING_LANGUAGE"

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
    """

    workspace: Path
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    language: str = DEFAULT_LANGUAGE


def default_workspace() -> Path:
    """Give the default workspace folder.

    Returns:
        ``~/.continuous-learning``.
    """
    return Path.home() / ".continuous-learning"


def parse_port(value: str) -> int:
    """Validate a port number.

    Args:
        value: the text of the port.

    Returns:
        The port as a number.

    Raises:
        InvalidPort: if it is not a whole number from 1024 to 65535.
    """
    text = value.strip()
    if not (text.isascii() and text.isdigit()) or not MIN_PORT <= int(text) <= MAX_PORT:
        raise InvalidPort(value)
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


def parse_workspace(value: str) -> Path:
    """Validate the workspace path.

    Args:
        value: the text of the path; ``~`` is expanded.

    Returns:
        The absolute path.

    Raises:
        InvalidWorkspace: if the text is empty or cannot be a path.
    """
    text = value.strip()
    if not text or "\0" in text:
        raise InvalidWorkspace(value)
    return Path(text).expanduser().absolute()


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
    return Settings(
        workspace=default_workspace() if home is None else parse_workspace(home),
        port=DEFAULT_PORT if port is None else parse_port(port),
        language=DEFAULT_LANGUAGE if language is None else parse_language(language),
    )
