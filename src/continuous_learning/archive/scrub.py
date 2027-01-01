r"""Keep local paths and the user name out of a project archive.

The files of a project hold a few paths of this computer: the ``source`` of an image and of its masks is the
full path it was imported from, the ``group`` of an image is the folder it came from, and a failure text in a
run log may name a file. An archive is handed to other people, so every JSON value goes through ``Scrubber``:

- a value that is a whole path keeps only its last part (``C:\\Users\\ana\\photos\\1.png`` gives ``1.png``);
- the ``group`` of an image becomes ``folder-1``, ``folder-2``, ... (the same folder gives the same name in
  the whole archive, so the images of one folder still draw together, and near-duplicate groups and the
  group of the frames of a video, ``video:<id>``, stay as they are);
- a path inside a longer text keeps only its last part too;
- the name of the user of this computer, where it is left as a whole word or path part, becomes ``user``
  (never inside a longer word, and never in an id: a hex image id, ``j<N>`` or ``c<N>``).

URLs (``https://...``) are not paths and stay.
"""

import getpass
import json
import re
from collections.abc import Iterable
from pathlib import Path

from continuous_learning.core.storage import JsonObject
from continuous_learning.data.groups import NEAR_PREFIX
from continuous_learning.projects.image_records import ID_LENGTH, VIDEO_GROUP_PREFIX

GROUP_KEY = "group"
GROUP_NAME = "folder-{number}"
USER_WORD = "user"
USER_MIN = 3  # a user name shorter than this is too likely to be part of an ordinary word

# A Windows path (``C:\...``, ``C:/...``, ``\\server\...``) or a POSIX path of at least two parts (``/a/b``),
# never the ``//host/path`` of a URL.
_WINDOWS_PATH = re.compile(r"(?:\b[A-Za-z]:[\\/]|\\\\)[^\s\"'<>|*?]*")
_POSIX_PATH = re.compile(r"(?<![\w.:/~\\])/(?:[^\s\"'<>|/\\]+/)+[^\s\"'<>|/\\]*")
_HOME_PATH = re.compile(r"(?<![\w.:/~\\])~[\\/][^\s\"'<>|*?]*")
_SEPARATORS = re.compile(r"[\\/]+")
# The ids the project files use: an image (hex), a job (``j<N>``) or a class (``c<N>``)
_ID = re.compile(rf"[0-9a-f]{{{ID_LENGTH}}}|[jc]\d+")
# The group of near-copies and that of the frames of a video: a prefix and an id (a folder path never looks
# like this)
_NEAR_GROUP = re.compile(rf"{re.escape(NEAR_PREFIX)}[0-9a-f]{{{ID_LENGTH}}}")
_VIDEO_GROUP = re.compile(rf"{re.escape(VIDEO_GROUP_PREFIX)}[0-9a-f]{{{ID_LENGTH}}}")


def user_names() -> tuple[str, ...]:
    """Name the user of this computer, as the system and the home folder give it.

    Returns:
        The distinct names, without the ones shorter than ``USER_MIN``.
    """
    names = {Path.home().name}
    try:
        names.add(getpass.getuser())
    except (KeyError, OSError):  # no user database entry (some containers)
        pass
    return tuple(sorted(name for name in names if len(name) >= USER_MIN))


def last_part(path: str) -> str:
    """Keep the last part of a path written with either separator.

    Args:
        path: the path.

    Returns:
        The file or folder name at its end (empty for a root).
    """
    parts = [part for part in _SEPARATORS.split(path) if part]
    return parts[-1] if parts else ""


def is_path(text: str) -> bool:
    """Tell whether a whole value is a path of a file system.

    Args:
        text: the value.

    Returns:
        True for an absolute Windows or POSIX path, or one that starts at the home folder.
    """
    return any(pattern.fullmatch(text) for pattern in (_WINDOWS_PATH, _POSIX_PATH, _HOME_PATH))


class Scrubber:
    """Removes local paths and user names from the JSON files of one archive (one instance per archive).

    Attributes:
        users: the user names to replace, compared ignoring case.
    """

    def __init__(self, users: Iterable[str] | None = None) -> None:
        self.users = tuple(user_names() if users is None else users)
        self._user_pattern = (
            re.compile(
                r"(?<!\w)(?:" + "|".join(re.escape(name) for name in self.users) + r")(?!\w)",
                re.IGNORECASE,
            )
            if self.users
            else None
        )
        self._groups: dict[str, str] = {}

    def text(self, value: str, key: str | None = None) -> str:
        """Clean one string value.

        Args:
            value: the value.
            key: the key it is stored under, when it is in an object (``group`` is named, not shortened).

        Returns:
            The value without paths and user names (an id is kept as it is).
        """
        if _ID.fullmatch(value):
            return value
        if key == GROUP_KEY and value and not (_NEAR_GROUP.fullmatch(value) or _VIDEO_GROUP.fullmatch(value)):
            return self._group(value)
        if is_path(value):
            value = last_part(value)
        else:
            for pattern in (_WINDOWS_PATH, _POSIX_PATH, _HOME_PATH):
                value = pattern.sub(lambda found: last_part(found.group(0)), value)
        if self._user_pattern is not None:
            value = self._user_pattern.sub(USER_WORD, value)
        return value

    def value(self, data: object, key: str | None = None) -> object:
        """Clean a JSON value and everything inside it.

        Args:
            data: a JSON value (object, list, string, number, boolean or null).
            key: the key it is stored under, when it is in an object.

        Returns:
            A cleaned copy (keys of objects are cleaned too: an index may be keyed by a name).
        """
        if isinstance(data, str):
            return self.text(data, key)
        if isinstance(data, list):
            return [self.value(item, key) for item in data]
        if isinstance(data, dict):
            return {self.text(str(name)): self.value(item, str(name)) for name, item in data.items()}
        return data

    def json_bytes(self, raw: bytes) -> bytes:
        """Clean the bytes of a JSON file.

        Args:
            raw: the file, UTF-8.

        Returns:
            The cleaned file, indented as the workspace writes it.

        Raises:
            ValueError: if the bytes are not UTF-8 JSON.
        """
        data = self.value(json.loads(raw.decode("utf-8")))
        return (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")

    def jsonl_bytes(self, raw: bytes) -> bytes:
        """Clean the bytes of a JSON lines file (one JSON value per line; blank lines stay out).

        Args:
            raw: the file, UTF-8.

        Returns:
            The cleaned file.

        Raises:
            ValueError: if a line is not JSON or the bytes are not UTF-8.
        """
        lines = [line for line in raw.decode("utf-8").splitlines() if line.strip()]
        cleaned = [json.dumps(self.value(json.loads(line)), ensure_ascii=False) for line in lines]
        return "".join(line + "\n" for line in cleaned).encode("utf-8")

    def object(self, data: JsonObject) -> JsonObject:
        """Clean a JSON object (the manifest uses it for what it copies from the project).

        Args:
            data: the object.

        Returns:
            The cleaned copy.
        """
        cleaned = self.value(data)
        return cleaned if isinstance(cleaned, dict) else {}

    def _group(self, value: str) -> str:
        """Give the neutral name of an import folder, the same each time it comes back.

        Args:
            value: the folder as the project stores it.

        Returns:
            ``folder-<n>``, numbered in the order the folders are met.
        """
        if value not in self._groups:
            self._groups[value] = GROUP_NAME.format(number=len(self._groups) + 1)
        return self._groups[value]
