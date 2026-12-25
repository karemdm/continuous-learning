"""The caches the application keeps under its home, and clearing each one safely.

A *kind* is one of an allowlist; the interface never names a folder:

- ``weights``: the downloaded pretrained networks no version uses (``ml/core/cleanup.py``);
- ``pip``: the package cache of the installs (``<home>/cache/pip``);
- ``hub``: the caches of the model hubs and of torch (``<home>/cache/hf`` and ``<home>/cache/torch``);
- ``embeddings``: one vector per image and extractor (``<home>/cache/embeddings``);
- ``thumbs``: the thumbnails (``<home>/cache/thumbs``), made again when an image is shown;
- ``runs``: the run folders of the jobs (``<home>/runs``); each job removes its own when it ends, so what is
  left there belongs to no job once the queue is idle;
- ``trash``: the deleted projects (``<home>/trash``); emptying it also deletes the originals, masks and
  thumbnails no project lists any more (``purge.free_store``).

Only folders inside the home are cleared: each folder is resolved and must stay inside the resolved home and
must not be a symbolic link or a junction (``CacheNotClearable``); a link found inside a folder is removed as
a link and never followed. The cache of ``pip`` of the person (outside the home) is never touched. Nothing is
cleared while a job is queued or running (``CacheBusy``). The report names the folder of each kind and the
trash (``paths``), how many files each folder cache holds (``files``) and, for the weights and the embeddings,
each file and each project (``ml/core/cleanup.py``). Clearing the embeddings can be narrowed to one project
(the vectors of its images); every clear answers the bytes it freed in the folders of its kind.
"""

import os
import shutil
from pathlib import Path

from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.core.errors_projects import CacheNotClearable
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.media.images import Images
from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.catalog.install import CACHE_FOLDER
from continuous_learning.ml.catalog.weights import WEIGHTS_FOLDER
from continuous_learning.ml.core import cleanup, purge
from continuous_learning.ml.core.cleanup import folder_bytes
from continuous_learning.ml.core.run_folder import RUNS_DIR
from continuous_learning.ml.embeddings.embeddings import EMBEDDINGS_FOLDER
from continuous_learning.projects.image_records import THUMBS_FOLDER
from continuous_learning.projects.project_models import TRASH_FOLDER

WEIGHTS = "weights"
PIP = "pip"
HUB = "hub"
EMBEDDINGS = "embeddings"
THUMBS = "thumbs"
RUNS = "runs"
TRASH = "trash"
KINDS: tuple[str, ...] = (WEIGHTS, PIP, HUB, EMBEDDINGS, THUMBS, RUNS, TRASH)
FOLDERS: dict[str, tuple[Path, ...]] = {
    PIP: (Path(*CACHE_FOLDER),),
    HUB: (Path("cache") / "hf", Path("cache") / "torch"),
    EMBEDDINGS: (EMBEDDINGS_FOLDER,),
    THUMBS: (THUMBS_FOLDER,),
    RUNS: (Path(RUNS_DIR),),
    TRASH: (Path(TRASH_FOLDER),),
}


def is_link(path: Path) -> bool:
    """Tell whether a path is a symbolic link or a Windows junction.

    Args:
        path: the path.

    Returns:
        True for a link of either kind (it is not followed).
    """
    return path.is_symlink() or os.path.isjunction(path)


def safe_folder(root: Path, relative: Path) -> Path | None:
    """Resolve a cache folder of the home, refusing a link or a place outside the home.

    Args:
        root: the home of the application.
        relative: the folder under the home.

    Returns:
        The resolved folder, or None when it does not exist.

    Raises:
        CacheNotClearable: if the folder, or a folder above it inside the home, is a link, or it resolves
            outside the home.
    """
    base = root.resolve()
    place = root
    for part in relative.parts:
        place = place / part
        if is_link(place):
            raise CacheNotClearable(relative.name)
    if not place.exists():
        return None
    resolved = place.resolve()
    if resolved == base or not resolved.is_relative_to(base) or not place.is_dir():
        raise CacheNotClearable(relative.name)
    return resolved


def has_content(root: Path, kind: str) -> bool:
    """Tell whether a folder cache holds anything.

    Args:
        root: the home of the application.
        kind: ``pip``, ``hub``, ``embeddings``, ``thumbs``, ``runs`` or ``trash``.

    Returns:
        True when one of its folders exists, is a plain folder and is not empty.
    """
    for relative in FOLDERS[kind]:
        try:
            folder = safe_folder(root, relative)
        except CacheNotClearable:
            continue
        if folder is not None and any(folder.iterdir()):
            return True
    return False


def content_files(root: Path, kind: str) -> int:
    """Count the files a folder cache holds; a link is one file, never followed.

    Args:
        root: the home of the application.
        kind: ``pip``, ``hub``, ``embeddings``, ``thumbs``, ``runs`` or ``trash``.

    Returns:
        The number of files in its plain folders (0 when none exists).
    """
    total = 0
    for relative in FOLDERS[kind]:
        try:
            folder = safe_folder(root, relative)
        except CacheNotClearable:
            continue
        if folder is None:
            continue
        total += sum(len(names) for _, _, names in os.walk(folder))
    return total


def empty_folder(folder: Path) -> None:
    """Delete what a cache folder holds and keep the folder; a link inside is removed, never followed.

    Args:
        folder: the resolved cache folder.
    """
    for child in folder.iterdir():
        if is_link(child):
            try:
                child.unlink()
            except OSError:
                child.rmdir()  # a junction goes like an empty folder: its target stays
        elif child.is_file():
            child.unlink(missing_ok=True)
        else:
            shutil.rmtree(child, ignore_errors=True)


def folder_paths(root: Path) -> dict[str, list[str]]:
    """Name the folder of each cache kind and of the trash.

    Args:
        root: the home of the application.

    Returns:
        The absolute paths by ``home`` (the data folder itself), ``weights``, ``pip``, ``hub``,
        ``embeddings``, ``thumbs``, ``runs`` and ``trash`` (``hub`` has two), in their long form (never the
        short ``NAME~1`` of Windows); the folders need not exist.
    """
    home = root.resolve()
    paths = {kind: [str(home / relative) for relative in relatives] for kind, relatives in FOLDERS.items()}
    paths[WEIGHTS] = [str(home / WEIGHTS_FOLDER)]
    paths["home"] = [str(home)]
    return paths


def report(
    scheduler: Scheduler,
    root: Path,
    images: Images,
    families: Families,
    components: Components | None = None,
) -> JsonObject:
    """Say what each cache holds.

    Args:
        scheduler: the job queue.
        root: the home of the application.
        images: the image store.
        families: the family catalogue.
        components: the component catalogue, to give each weights file its revision; None gives none.

    Returns:
        ``busy`` (the kinds of the active jobs, or None); ``weights``: ``used`` and ``unused`` (how many
        files) with the ``files``, ``used_bytes`` and ``unused_bytes`` of ``cleanup.report``; ``embeddings``:
        the ``bytes``, ``vectors`` and ``projects`` of ``cleanup.report``; ``caches``: for ``pip``, ``hub``,
        ``embeddings``, ``thumbs``, ``runs`` and ``trash``, whether each ``has_content``; ``files``: how many
        files each of them holds (``content_files``); ``paths``: the folders (``folder_paths``).
    """
    detail = cleanup.report(scheduler, root, images, families, components)
    return {
        "busy": detail["busy"],
        "weights": counted(detail["weights"]),
        "embeddings": detail["embeddings"],
        "caches": {kind: has_content(root, kind) for kind in FOLDERS},
        "files": {kind: content_files(root, kind) for kind in FOLDERS},
        "paths": folder_paths(root),
    }


def counted(weights: JsonObject) -> JsonObject:
    """Add how many weights files a version uses and how many nothing uses.

    Args:
        weights: the ``weights`` of ``cleanup.weights_detail``.

    Returns:
        The same with ``used`` and ``unused`` (counts of files) first.
    """
    files = weights["files"]
    return {
        "used": sum(1 for item in files if item["used"]),
        "unused": sum(1 for item in files if not item["used"]),
        **weights,
    }


def weights_report(
    root: Path, images: Images, families: Families, components: Components | None = None
) -> JsonObject:
    """Say which weights files exist, as ``report`` does, without counting the other caches.

    Walking the thumbnails of a big project takes a third of a second; the page that only wants the weights
    does not pay for it.

    Args:
        root: the home of the application.
        images: the image store.
        families: the family catalogue.
        components: the component catalogue, to give each weights file its revision; None gives none.

    Returns:
        The ``weights`` of ``report``.
    """
    return counted(cleanup.weights_detail(root, images, families, components))


def clear(
    scheduler: Scheduler,
    root: Path,
    images: Images,
    families: Families,
    kind: str,
    project_id: str | None = None,
) -> JsonObject:
    """Clear one cache, or the part of one project of the embeddings.

    Args:
        scheduler: the job queue.
        root: the home of the application.
        images: the image store.
        families: the family catalogue.
        kind: one of ``KINDS``.
        project_id: only with ``embeddings``: the project whose images lose their vectors; None clears all.

    Returns:
        ``{"kind": kind, "bytes": freed}``: the bytes freed in the folders of the kind, measured on
        disk (for the trash, the image files no project lists any more count too).

    Raises:
        ValueError: if ``kind`` is not in ``KINDS`` (the route validates it first).
        InvalidRequest: if a project is given with another kind than ``embeddings``.
        CacheBusy: if a job is queued or running.
        ProjectNotFound: if ``project_id`` is not a project.
        CacheNotClearable: if a folder is a link or lies outside the home; nothing is deleted then.
    """
    if kind not in KINDS:
        raise ValueError(kind)
    if project_id is not None and kind != EMBEDDINGS:
        raise InvalidRequest("project")
    with cleanup.idle(scheduler):
        if kind == WEIGHTS:
            return {"kind": kind, "bytes": cleanup.clear_weights(scheduler, root, images, families)["bytes"]}
        if project_id is not None:
            freed = cleanup.clear_embeddings(scheduler, root, images, project_id)["bytes"]
            return {"kind": kind, "bytes": freed}
        folders = [safe_folder(root, relative) for relative in FOLDERS[kind]]  # every folder is checked first
        # emptying the trash also frees the image files no project lists any more: they count as freed
        counted = [*folders, images.store, images.thumbs] if kind == TRASH else folders
        before = sum(folder_bytes(folder) for folder in counted if folder is not None)
        for folder in folders:
            if folder is not None:
                empty_folder(folder)
        if kind == TRASH:
            purge.free_store(root, images)
        after = sum(folder_bytes(folder) for folder in counted if folder is not None)
        return {"kind": kind, "bytes": max(0, before - after)}
