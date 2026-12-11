"""The cache of patch grids of a family that learns a head on frozen patch tokens (``sem-memory-dense``).

When the person turns on ``keep_patches`` the worker keeps the patch tokens of every image it reads, one
``<image id>.npz`` of float16 tokens each, in a folder named after what changes them (the backbone, its
variant and the input size), so another choice never reads them::

    <home>/cache/embeddings/patches/<component>-<variant>-<size>/<image id>.npz

The folder is under the cache of embeddings, so clearing that cache clears it too (``ml/core/caches.py``). The
images are named by their content, so a file never goes stale. After each job the whole ``patches`` folder is
brought back under its ceiling: the files least recently used go first (the worker touches a file it reads),
and the images of the support stay.
"""

from collections.abc import Iterable
from pathlib import Path

from continuous_learning.core.storage import JsonObject
from continuous_learning.ml.embeddings.embeddings import EMBEDDINGS_FOLDER

PATCHES_FOLDER = EMBEDDINGS_FOLDER / "patches"
DEFAULT_CEILING = 2 * 1024**3  # bytes for the whole folder
KEEP_PARAM = "keep_patches"
SUFFIX = ".npz"

__all__ = [
    "DEFAULT_CEILING",
    "KEEP_PARAM",
    "PATCHES_FOLDER",
    "drop_patches",
    "enforce_ceiling",
    "patch_cache_folder",
]


def patch_cache_folder(root: Path, params: JsonObject, component: JsonObject) -> Path | None:
    """Give the cache folder of a job, when the person asked to keep the patches.

    Args:
        root: the workspace.
        params: the resolved parameters of the job (``keep_patches``, ``resolution``).
        component: the backbone spec of the job (``id``, ``variant``).

    Returns:
        The folder, or None when ``keep_patches`` is off or there is no backbone.
    """
    if not params.get(KEEP_PARAM) or not component:
        return None
    name = f"{component['id']}-{component['variant']}-{int(params.get('resolution', 448))}"
    return root / PATCHES_FOLDER / name


def drop_patches(root: Path, image_ids: Iterable[str]) -> int:
    """Remove the patch grids of some images, whatever the backbone and size they were made for.

    Args:
        root: the workspace.
        image_ids: the image ids.

    Returns:
        How many files were removed.
    """
    folder = root / PATCHES_FOLDER
    if not folder.is_dir():
        return 0
    removed = 0
    for key in image_ids:
        for path in folder.glob(f"*/{key}{SUFFIX}"):
            try:
                path.unlink()
            except OSError:  # open by another program: it stays
                continue
            removed += 1
    return removed


def enforce_ceiling(root: Path, keep: Iterable[str] = (), ceiling: int = DEFAULT_CEILING) -> int:
    """Remove the least recently used patch grids until the folder fits under the ceiling.

    Args:
        root: the workspace.
        keep: image ids whose files stay (the support of the job).
        ceiling: the most bytes the whole ``patches`` folder may take.

    Returns:
        How many files were removed.
    """
    folder = root / PATCHES_FOLDER
    if not folder.is_dir():
        return 0
    kept = set(keep)
    files: list[tuple[float, int, Path]] = []
    for path in folder.glob(f"*/*{SUFFIX}"):
        try:
            found = path.stat()
        except OSError:
            continue
        files.append((found.st_mtime, found.st_size, path))
    total = sum(size for _, size, _ in files)
    removed = 0
    for _, size, path in sorted(files):
        if total <= ceiling:
            break
        if path.name.removesuffix(SUFFIX) in kept:
            continue
        try:
            path.unlink()
        except OSError:
            continue
        total -= size
        removed += 1
    return removed
