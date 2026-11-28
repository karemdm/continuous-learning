"""Application errors: a stable code plus parameters, translated by the UI.

Every error the user can see has a ``code`` and ``params``; the API returns them as ``{detail, code, params}``
and the texts live in ``i18n/pt.json`` and ``i18n/en.json`` under ``error.<code>``.
"""

import json
from functools import lru_cache
from importlib import resources
from pathlib import Path

LANGUAGES: tuple[str, ...] = ("pt", "en")
DEFAULT_LANGUAGE = "en"
UNKNOWN_CODE = "unknown"

Params = dict[str, str | int]


class _SafeParams(dict[str, str | int]):
    """Keeps an unknown ``{placeholder}`` as written instead of failing."""

    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


@lru_cache(maxsize=len(LANGUAGES))
def _texts(lang: str) -> dict[str, str]:
    """Read the texts of one language from the package data.

    Args:
        lang: a language in ``LANGUAGES``.

    Returns:
        The map of text key to text.
    """
    raw = resources.files("continuous_learning").joinpath("i18n", f"{lang}.json").read_text(encoding="utf-8")
    texts: dict[str, str] = json.loads(raw)
    return texts


def message(code: str, params: Params | None = None, lang: str = DEFAULT_LANGUAGE) -> str:
    """Translate an error code.

    Args:
        code: the error code.
        params: values for the ``{param}`` placeholders of the text.
        lang: ``pt`` or ``en``; any other value falls back to the default language.

    Returns:
        The text; an unregistered code gives the generic text of the code ``unknown``.
    """
    texts = _texts(lang if lang in LANGUAGES else DEFAULT_LANGUAGE)
    values = _SafeParams(params or {})
    template = texts.get(f"error.{code}")
    if template is None:
        template = texts[f"error.{UNKNOWN_CODE}"]
        values["code"] = code
    return template.format_map(values)


class AppError(Exception):
    """Base of the errors shown to the user.

    Attributes:
        code: the stable error code.
        params: the values the text of the code needs.
    """

    def __init__(self, code: str, params: Params | None = None) -> None:
        self.code = code
        self.params: Params = dict(params or {})
        super().__init__(message(code, self.params))

    def translate(self, lang: str = DEFAULT_LANGUAGE) -> str:
        """Translate this error.

        Args:
            lang: ``pt`` or ``en``.

        Returns:
            The text of the error in that language.
        """
        return message(self.code, self.params, lang)


class DamagedFile(AppError):
    """A file is unreadable or is not valid JSON of the expected shape."""

    def __init__(self, path: Path) -> None:
        super().__init__("damaged_file", {"path": str(path)})


class UnsupportedFormatVersion(AppError):
    """A file was written by a newer version, or no migration reaches the current one."""

    def __init__(self, path: Path, found: int, supported: int) -> None:
        super().__init__(
            "unsupported_format_version", {"path": str(path), "found": found, "supported": supported}
        )


class WriteFailed(AppError):
    """A file stayed locked by another program through every retry."""

    def __init__(self, path: Path) -> None:
        super().__init__("write_failed", {"path": str(path)})


class DiskFull(AppError):
    """There is no space left on the disk."""

    def __init__(self, path: Path) -> None:
        super().__init__("disk_full", {"path": str(path)})


class InvalidPort(AppError):
    """The configured port is not a valid port number."""

    def __init__(self, value: str) -> None:
        super().__init__("invalid_port", {"value": value})


class InvalidLanguage(AppError):
    """The configured language is not supported."""

    def __init__(self, value: str) -> None:
        super().__init__("invalid_language", {"value": value, "allowed": ", ".join(LANGUAGES)})


class InvalidWorkspace(AppError):
    """The configured workspace path is not a valid folder path."""

    def __init__(self, value: str) -> None:
        super().__init__("invalid_workspace", {"value": value})


# Every code that can be raised; the i18n parity test requires a text in each language for all of them.
ERROR_CODES: frozenset[str] = frozenset(
    {
        UNKNOWN_CODE,
        "damaged_file",
        "unsupported_format_version",
        "write_failed",
        "disk_full",
        "invalid_port",
        "invalid_language",
        "invalid_workspace",
    }
)
