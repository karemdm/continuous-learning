"""Find the files of the image store that no project lists, so a clean-up can free them.

The store keeps one file per id under a folder named by the first two hex digits of the id
(``store/<id[:2]>/<id><ext>``, ``store/masks/<id[:2]>/<id><ext>``, ``cache/thumbs/<id[:2]>/<id>.webp``).
A file counts only when its name starts with an id and a dot; any other file or folder is left alone.
"""

from collections.abc import Iterator, Set
from pathlib import Path

from continuous_learning.data.media.image_records import ID_LENGTH, ID_PATTERN


def file_id(path: Path) -> str | None:
    """Read the id a stored file is named by.

    Args:
        path: a file of the store.

    Returns:
        The id, or None when the name does not start with an id followed by a dot.
    """
    name = path.name
    head = name[:ID_LENGTH]
    if len(name) <= ID_LENGTH or name[ID_LENGTH] != "." or not ID_PATTERN.match(head):
        return None
    return head


def unlisted(folder: Path, keep: Set[str]) -> Iterator[tuple[str, Path]]:
    """List the files of a store folder whose id is not kept.

    Args:
        folder: ``store``, ``store/masks`` or ``cache/thumbs``.
        keep: the ids some project lists.

    Yields:
        ``(id, path)`` for each file of a two-digit subfolder whose id is not in ``keep``.
    """
    if not folder.is_dir():
        return
    for bucket in sorted(folder.iterdir()):
        if len(bucket.name) != 2 or not bucket.is_dir() or bucket.is_symlink():
            continue
        for path in sorted(bucket.iterdir()):
            found = file_id(path) if path.is_file() and not path.is_symlink() else None
            if found is not None and found[:2] == bucket.name and found not in keep:
                yield found, path
