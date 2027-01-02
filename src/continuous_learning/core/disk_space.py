"""Refuse work that would fill the disk before it starts, with a plain message instead of a failure halfway.

A job that writes (a training, an import, an export, an install, a download) is refused when the drive of the
workspace has less than ``MIN_FREE_BYTES`` free, and a weights download also when its file would not fit with
that margin left. The message names no size: the person frees some space and tries again.
"""

import shutil
from pathlib import Path

from continuous_learning.core.errors_projects import DiskSpaceLow

MIN_FREE_BYTES = 1024**3  # what a job may write besides its known files: checkpoints, caches, logs

WRITING_KINDS = frozenset(
    {
        "ml_train",
        "ml_predict",
        "ml_embed",
        "ml_sam_encode",
        "ml_video_propagate",
        "ml_export_model",
        "ml_install_extra",
        "ml_env_create",
        "ml_env_rebuild",
        "learn_and_suggest",
        "import_images",
        "import_tracks",
        "import_project",
        "export_project",
        "export_dataset",
        "example_download",
    }
)


def free_bytes(path: Path) -> int | None:
    """Give the free space of the drive of a path.

    Args:
        path: a file or folder; the nearest folder that exists is asked when it does not exist yet.

    Returns:
        The free bytes, or None when the drive cannot be asked.
    """
    for folder in (path, *path.parents):
        if folder.exists():
            try:
                return shutil.disk_usage(folder).free
            except OSError:
                return None
    return None


def require_free_space(path: Path, needed: int = 0) -> None:
    """Refuse when the drive of a path cannot hold ``needed`` bytes and still keep ``MIN_FREE_BYTES`` free.

    Args:
        path: where the files go.
        needed: the bytes known to be written (0 when unknown).

    Raises:
        DiskSpaceLow: if the space is short; nothing is refused when the drive cannot be asked.
    """
    free = free_bytes(path)
    if free is not None and free < needed + MIN_FREE_BYTES:
        raise DiskSpaceLow(path)
