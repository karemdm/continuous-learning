"""Image tags: free words a person puts on images ("bad lighting", "supplier B") to find them again.

A tag is not a label: it never changes what a model learns or measures, and no reader that learns or counts
reads it; the measure by group (``ml/measure/by_group_read.py``) only splits a measure by tag. Tags are per
project, free text up to ``NAME_MAX`` characters, and case-insensitive: "Night"
and "night" are one tag, written as it was first typed. A tag exists while some image has it. They are stored
in ``<project>/tags.json``::

    {"format_version": 1, "names": {"<key>": "<name>"}, "images": {"<id>": ["<key>", ...]}}

where ``<key>`` is the name folded to lower case (``tag_key``). The file is written atomically and is not part
of the ``rev`` of any label file. Moving an image to the trash keeps its tags (an image put back has them
again, and so does an image imported again, whose id is the hash of its bytes); deleting it for good removes
them (``discard``, a removal listener).
"""

import threading
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_data import TagNameEmpty, TagNameSeparator, TagNameTooLong, TagNotFound
from continuous_learning.core.storage import read_json, write_json
from continuous_learning.data.media.side_files import refuse_unreadable
from continuous_learning.projects.projects import Projects

TAGS_FILE = "tags.json"
FORMAT_VERSION = 1
NAME_MAX = 40
SEPARATOR = ";"


@dataclass(frozen=True)
class TagFile:
    """The tags of a project as the file holds them.

    Attributes:
        names: the name of each tag, by key.
        images: the keys of the tags of each image, by image id.
    """

    names: dict[str, str]
    images: dict[str, list[str]]


def tag_name(text: str) -> str:
    """Clean a tag typed by a person: spaces at the ends removed, runs of spaces made one.

    Args:
        text: what was typed.

    Returns:
        The name.

    Raises:
        TagNameEmpty: if nothing is left.
        TagNameTooLong: if it has more than ``NAME_MAX`` characters.
        TagNameSeparator: if it has ``;``, which joins the tags of an image in the CSV export.
    """
    name = " ".join(text.split())
    if not name:
        raise TagNameEmpty()
    if len(name) > NAME_MAX:
        raise TagNameTooLong(len(name), NAME_MAX)
    if SEPARATOR in name:
        raise TagNameSeparator(SEPARATOR)
    return name


def tag_key(name: str) -> str:
    """Give the key of a tag: one key for every way of writing it in upper or lower case.

    Args:
        name: a clean name (``tag_name``).

    Returns:
        The name folded to lower case.
    """
    return name.casefold()


class Tags:
    """The tags of the images of every project of a workspace; thread-safe, one small file per project."""

    def __init__(self, projects: Projects) -> None:
        self.projects = projects
        self._guard = threading.Lock()
        self._cache: dict[str, tuple[tuple[int, int], TagFile]] = {}

    def counts(self, project_id: str) -> list[tuple[str, int]]:
        """List the tags of a project with how many images have each.

        Args:
            project_id: the project id.

        Returns:
            ``(name, images)`` pairs, sorted by name without regard to case.
        """
        found = self._load(project_id)
        counts: dict[str, int] = dict.fromkeys(found.names, 0)
        for keys in found.images.values():
            for key in keys:
                counts[key] = counts.get(key, 0) + 1
        return sorted(
            ((found.names.get(key, key), n) for key, n in counts.items()), key=lambda p: tag_key(p[0])
        )

    def of_images(self, project_id: str) -> dict[str, list[str]]:
        """Give the tags of each image that has some.

        Args:
            project_id: the project id.

        Returns:
            The names, sorted without regard to case, by image id.
        """
        found = self._load(project_id)
        return {
            image: sorted((found.names.get(key, key) for key in keys), key=tag_key)
            for image, keys in found.images.items()
        }

    def matching(self, project_id: str, texts: Iterable[str], every: bool = False) -> set[str]:
        """Give the images that have any (or every) one of some tags.

        Args:
            project_id: the project id.
            texts: the tags, in any case; one that is empty or too long matches nothing.
            every: True for the images that have all of them, False for those that have at least one.

        Returns:
            The image ids.
        """
        wanted = {tag_key(" ".join(text.split())) for text in texts}
        found = self._load(project_id)
        if every:
            return {image for image, keys in found.images.items() if wanted <= set(keys)}
        return {image for image, keys in found.images.items() if wanted & set(keys)}

    def add(self, project_id: str, image_ids: Iterable[str], text: str) -> list[str]:
        """Put a tag on images; a tag that exists in another case keeps its name.

        Args:
            project_id: the project id.
            image_ids: the ids; the caller keeps to ids the project lists.
            text: the tag as typed.

        Returns:
            The ids that got the tag now.

        Raises:
            TagNameEmpty: if the tag is empty.
            TagNameTooLong: if it is too long.
            TagNameSeparator: if the tag has ``;``.
        """
        name = tag_name(text)
        key = tag_key(name)
        with self.projects.lock(project_id):
            found = self._load(project_id)
            added = [image for image in dict.fromkeys(image_ids) if key not in found.images.get(image, [])]
            for image in added:
                found.images.setdefault(image, []).append(key)
            if added:
                found.names.setdefault(key, name)
                self._write(project_id, found)
            return added

    def remove(self, project_id: str, image_ids: Iterable[str], text: str) -> list[str]:
        """Take a tag off images.

        Args:
            project_id: the project id.
            image_ids: the ids; ids without the tag are ignored.
            text: the tag, in any case.

        Returns:
            The ids that had the tag.

        Raises:
            TagNameEmpty: if the tag is empty.
            TagNameTooLong: if it is too long.
            TagNameSeparator: if the tag has ``;``.
        """
        key = tag_key(tag_name(text))
        with self.projects.lock(project_id):
            found = self._load(project_id)
            removed = [image for image in dict.fromkeys(image_ids) if key in found.images.get(image, [])]
            for image in removed:
                found.images[image].remove(key)
            if removed:
                self._write(project_id, found)
            return removed

    def rename(self, project_id: str, text: str, new_text: str) -> tuple[str, int]:
        """Rename a tag on every image; renaming it to another tag that exists joins the two.

        Args:
            project_id: the project id.
            text: the tag, in any case.
            new_text: the new name as typed (a change of case alone is a rename too).

        Returns:
            The name the images have now and how many images have the tag renamed.

        Raises:
            TagNotFound: if no image has the tag.
            TagNameEmpty: if a name is empty.
            TagNameTooLong: if a name is too long.
            TagNameSeparator: if a name has ``;``.
        """
        key = tag_key(tag_name(text))
        new_name = tag_name(new_text)
        new_key = tag_key(new_name)
        with self.projects.lock(project_id):
            found = self._load(project_id)
            tagged = [image for image, keys in found.images.items() if key in keys]
            if not tagged:
                raise TagNotFound(text)
            for image in tagged:
                keys = [item for item in found.images[image] if item != key]
                found.images[image] = [*keys, new_key] if new_key not in keys else keys
            name = found.names.get(new_key, new_name) if new_key != key else new_name
            found.names.pop(key, None)
            found.names[new_key] = name
            self._write(project_id, found)
            return name, len(tagged)

    def discard(self, project_id: str, image_ids: Iterable[str]) -> None:
        """Forget the tags of images deleted for good (the image store calls it as a removal listener).

        Args:
            project_id: the project id.
            image_ids: the ids; ids without tags are ignored.
        """
        with self.projects.lock(project_id):
            found = self._load(project_id)
            gone = [image for image in dict.fromkeys(image_ids) if image in found.images]
            for image in gone:
                del found.images[image]
            if gone:
                self._write(project_id, found)

    def _path(self, project_id: str) -> Path:
        """Give the file of a project.

        Args:
            project_id: the project id.

        Returns:
            ``<project>/tags.json``.
        """
        return self.projects.path_of(project_id) / TAGS_FILE

    def _load(self, project_id: str) -> TagFile:
        """Read the tags of a project, from the cache while the file is unchanged.

        Args:
            project_id: the project id.

        Returns:
            A copy the caller may change; empty when the project has no file or it cannot be read.
        """
        path = self._path(project_id)
        try:
            stat = path.stat()
        except OSError:
            return TagFile({}, {})
        stamp = (stat.st_mtime_ns, stat.st_size)
        with self._guard:
            cached = self._cache.get(project_id)
        if cached is None or cached[0] != stamp:
            cached = (stamp, _read(path))
            with self._guard:
                self._cache[project_id] = cached
        found = cached[1]
        return TagFile(dict(found.names), {image: list(keys) for image, keys in found.images.items()})

    def _write(self, project_id: str, found: TagFile) -> None:
        """Write the file of a project, leaving out images without tags and tags without images.

        Args:
            project_id: the project id.
            found: the tags.

        Raises:
            DamagedFile: if the file on disk cannot be read (it is kept as it is).
            UnsupportedFormatVersion: if the file on disk was written by a newer version (it is kept).
        """
        path = self._path(project_id)
        refuse_unreadable(path, FORMAT_VERSION)
        images = {image: keys for image, keys in found.images.items() if keys}
        used = {key for keys in images.values() for key in keys}
        if not images:
            path.unlink(missing_ok=True)
            return
        names: Mapping[str, str] = {key: found.names.get(key, key) for key in sorted(used)}
        write_json(path, {"format_version": FORMAT_VERSION, "names": dict(names), "images": images})


def _read(path: Path) -> TagFile:
    """Read a file.

    Args:
        path: the file.

    Returns:
        The tags; empty when the file is damaged (a write then refuses to replace it).
    """
    try:
        data = read_json(path, FORMAT_VERSION)
        names = {str(key): str(name) for key, name in data["names"].items()}
        images = {str(image): [str(key) for key in keys] for image, keys in data["images"].items()}
    except (AppError, KeyError, TypeError, AttributeError):
        return TagFile({}, {})
    return TagFile(names, images)
