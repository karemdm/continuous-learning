"""The PNG files of the masks of a project: ``<project>/masks/<image_id>/<object_id>-<hash>.png``.

One 1-bit PNG per object (``shapes.py`` names it after a hash of its pixels). A label write puts the new
files first, each one atomically (a temporary file moved over the target), and only then the label file that
points at them, so a label never points at a missing or half-written mask. The files of the image that
neither the label nor its backup copy (``<name>.bak``) point at any more (a mask that changed twice, an object
deleted before the last write, a write that stopped in the middle) are removed after the label file is
written (``prune``). Removing an image from the project removes its
folder (``remove_image``).
"""

import errno
import os
import shutil
import tempfile
from collections.abc import Collection
from pathlib import Path, PurePosixPath

from continuous_learning.core.errors_projects import DiskFull
from continuous_learning.core.storage import replace_file

MASKS_FOLDER = "masks"
MASK_SUFFIX = ".png"


def relative_path(image_id: str, name: str) -> str:
    """Give the path of a mask file as a label stores it (relative to the project, with ``/``).

    Args:
        image_id: the image id.
        name: the file name (``mask_pixels.mask_name``).

    Returns:
        ``masks/<image_id>/<name>``.
    """
    return f"{MASKS_FOLDER}/{image_id}/{name}"


def resolve(project_dir: Path, image_id: str, stored: str) -> Path | None:
    """Turn the ``png`` of a stored object into the file, refusing anything outside the folder of the image.

    Args:
        project_dir: the folder of the project.
        image_id: the image id.
        stored: the ``png`` of the object.

    Returns:
        The file, or None when the path is not ``masks/<image_id>/<name>.png``.
    """
    parts = PurePosixPath(stored).parts
    if len(parts) != 3 or parts[:2] != (MASKS_FOLDER, image_id) or not parts[2].endswith(MASK_SUFFIX):
        return None
    if parts[2].startswith(".") or "\\" in parts[2]:
        return None
    return project_dir / MASKS_FOLDER / image_id / parts[2]


def write_mask(project_dir: Path, image_id: str, name: str, data: bytes) -> None:
    """Write the PNG of a mask atomically; a file of that name that holds the same bytes stays.

    The name carries a hash of the pixels, so a file of that name is normally the same mask; it is still
    compared, so an empty or damaged file left by an earlier failure is written again.

    Args:
        project_dir: the folder of the project.
        image_id: the image id.
        name: the file name (``mask_pixels.mask_name``).
        data: the bytes of the PNG.

    Raises:
        DiskFull: if the disk has no space left.
        WriteFailed: if the target stays locked by another program.
        OSError: for any other failure of the disk.
    """
    folder = project_dir / MASKS_FOLDER / image_id
    target = folder / name
    if _holds(target, data):
        return
    folder.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(dir=folder, prefix=f".{name}.", suffix=".tmp")
    temp = Path(temp_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        replace_file(temp, target)
    except OSError as error:
        temp.unlink(missing_ok=True)
        if error.errno == errno.ENOSPC:
            raise DiskFull(target) from error
        raise
    except BaseException:
        temp.unlink(missing_ok=True)
        raise


def _holds(path: Path, data: bytes) -> bool:
    """Tell whether a file exists and holds exactly some bytes.

    Args:
        path: the file.
        data: the expected bytes.

    Returns:
        True when the file can be read and its bytes are ``data``.
    """
    try:
        return path.is_file() and path.read_bytes() == data
    except OSError:
        return False


def prune(project_dir: Path, image_id: str, keep: Collection[str]) -> int:
    """Remove the mask files of an image that no label points at; the folder goes when it is left empty.

    A file that another program keeps open stays (the next write of the image tries again).

    Args:
        project_dir: the folder of the project.
        image_id: the image id.
        keep: the ``png`` paths the label file of the image and its backup point at
            (``masks/<image_id>/<name>``).

    Returns:
        The number of files removed.
    """
    folder = project_dir / MASKS_FOLDER / image_id
    if not folder.is_dir():
        return 0
    wanted = {PurePosixPath(item).name for item in keep}
    removed = 0
    for path in folder.iterdir():
        if path.name in wanted or not path.is_file():
            continue
        try:
            path.unlink()
        except OSError:
            continue
        removed += 1
    try:
        folder.rmdir()
    except OSError:
        pass  # not empty, or in use: it stays
    return removed


def remove_image(project_dir: Path, image_id: str) -> None:
    """Remove every mask file of an image (the image left the project).

    Args:
        project_dir: the folder of the project.
        image_id: the image id.
    """
    shutil.rmtree(project_dir / MASKS_FOLDER / image_id, ignore_errors=True)
