"""The heavy, optional parts of a project archive: the original images and the weights of the versions.

- **Images** (``images/<image id><ext>``, and the masks that came with them as
  ``images/masks/<mask id><ext>``) are copied from the image store of the workspace, by content: the id is
  the hash of the bytes, so an import checks them again. An image the store has lost is counted as
  ``image_missing`` and the archive goes on; an original whose bytes no longer give its id (damaged on the
  disk) is left out and counted as ``image_damaged``, so the archive stays importable. Without the images
  the manifest says ``"images": false`` and an import reports them as missing.
- **Weights** are the files of the model of each version (its ``artefact`` and its ``weights/`` folder). The
  manifest lists, per version, its family, the files and the licences of the code and weights (from the card,
  or from the catalogue of families for a version whose card does not carry them), and ``research_only``.

Embedding caches are never exported: they are rebuilt from the images.
"""

import hashlib
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from continuous_learning.archive.manifest import CHUNK
from continuous_learning.core.errors import AppError
from continuous_learning.core.storage import JsonObject
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.detection.card import licences_of
from continuous_learning.ml.versions.models import CARD_FILE
from continuous_learning.projects.image_records import (
    ID_LENGTH,
    IMAGES_FILE,
    MASKS_FOLDER,
    STORE_FOLDER,
    stored_name_ok,
)

IMAGES_PREFIX = "images/"
MASKS_PREFIX = IMAGES_PREFIX + MASKS_FOLDER + "/"
IMAGE_MISSING = "image_missing"
IMAGE_DAMAGED = "image_damaged"
HOLD_MAX = 8 * 1024 * 1024  # a file up to this size is read whole, once (a few are held at a time)


@dataclass(frozen=True)
class StoredFile:
    """A file of the image store chosen for the archive.

    Attributes:
        name: its name in the archive.
        path: the file in the store.
    """

    name: str
    path: Path


def read_records(project_dir: Path) -> Mapping[str, JsonObject]:
    """Read the entries of ``images.json`` as they are on disk.

    Args:
        project_dir: the project folder.

    Returns:
        The entry of each image id (empty when the file is missing or cannot be read).
    """
    try:
        data = json.loads((project_dir / IMAGES_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    images = data.get("images") if isinstance(data, dict) else None
    return {str(key): value for key, value in images.items() if isinstance(value, dict)} if images else {}


def store_files(records: Mapping[str, JsonObject], workspace_root: Path) -> tuple[list[StoredFile], int]:
    """Choose the originals and masks of the images of a project in the image store.

    Args:
        records: the entries of ``images.json``.
        workspace_root: the root of the workspace.

    Returns:
        The files to copy, images first then masks, and how many of them the store does not hold (an entry
        whose id or extension does not name a file of the store counts as not held).
    """
    store = workspace_root / STORE_FOLDER
    images: list[StoredFile] = []
    masks: dict[str, StoredFile] = {}
    missing = 0
    listed: dict[Path, frozenset[str]] = {}
    for image_id, entry in sorted(records.items()):
        extension = str(entry.get("ext", ""))
        if not stored_name_ok(image_id, extension):
            missing += 1
            continue
        found = StoredFile(
            f"{IMAGES_PREFIX}{image_id}{extension}", store / image_id[:2] / f"{image_id}{extension}"
        )
        wanted = [found]
        for mask in entry.get("masks") or []:
            mask_id, mask_ext = str(mask.get("id", "")), str(mask.get("ext", ""))
            if not stored_name_ok(mask_id, mask_ext):
                missing += 1
                continue
            path = store / MASKS_FOLDER / mask_id[:2] / f"{mask_id}{mask_ext}"
            wanted.append(StoredFile(f"{MASKS_PREFIX}{mask_id}{mask_ext}", path))
        for item in wanted:
            if item.path.name not in held(item.path.parent, listed):
                missing += 1
            elif item is found:
                images.append(item)
            else:
                masks[item.name] = item
    return images + list(masks.values()), missing


def held(folder: Path, listed: dict[Path, frozenset[str]]) -> frozenset[str]:
    """Give the names of the files of a folder of the store, listed once.

    One listing costs less than a look at each file.

    Args:
        folder: the folder (``<store>/<id[:2]>`` or the same under ``masks``).
        listed: the folders listed so far, filled here.

    Returns:
        The names of its files; none when it is missing.
    """
    names = listed.get(folder)
    if names is None:
        try:
            with os.scandir(folder) as entries:
                names = frozenset(entry.name for entry in entries if entry.is_file())
        except OSError:
            names = frozenset()
        listed[folder] = names
    return names


def is_intact(item: StoredFile) -> bool:
    """Tell whether a file of the store still has the bytes its name was made from.

    Args:
        item: the file (its name starts with the first digits of the SHA-256 of its bytes).

    Returns:
        True when the bytes give its name; an import refuses an archive with a file that does not.

    Raises:
        OSError: if the file cannot be read.
    """
    digest = hashlib.sha256()
    with item.path.open("rb") as source:
        while chunk := source.read(CHUNK):
            digest.update(chunk)
    return Path(item.name).stem == digest.hexdigest()[:ID_LENGTH]


@dataclass(frozen=True)
class ReadFile:
    """A file of the store read for the archive (``read_stored``).

    Attributes:
        item: the file.
        data: its bytes, or None when it is too large to hold (it is copied a piece at a time).
        sha256: the SHA-256 of the bytes, in hex, when they were read.
        state: ``""`` when it can be written, ``IMAGE_DAMAGED`` when its bytes no longer give its name,
            ``IMAGE_MISSING`` when it left the store.
    """

    item: StoredFile
    data: bytes | None = None
    sha256: str = ""
    state: str = ""


def read_stored(item: StoredFile) -> ReadFile:
    """Read a file of the store once, to check it and write it (on a thread of the pool).

    A file up to ``HOLD_MAX`` is read whole, hashed and kept for the writer; a larger one is checked here and
    copied a piece at a time by the writer.

    Args:
        item: the file.

    Returns:
        What was read.

    Raises:
        OSError: if the file cannot be read (but when it is gone).
    """
    try:
        if item.path.stat().st_size > HOLD_MAX:
            return ReadFile(item, state="" if is_intact(item) else IMAGE_DAMAGED)
        data = item.path.read_bytes()
    except FileNotFoundError:  # removed from the store meanwhile
        return ReadFile(item, state=IMAGE_MISSING)
    digest = hashlib.sha256(data).hexdigest()
    if Path(item.name).stem != digest[:ID_LENGTH]:  # an import would refuse the whole archive
        return ReadFile(item, state=IMAGE_DAMAGED)
    return ReadFile(item, data, digest)


def family_licences(family_id: str, families: Families) -> tuple[list[str], bool]:
    """Give the licences of a family from the catalogue.

    Args:
        family_id: the family of a version.
        families: the catalogue.

    Returns:
        The licences and ``research_only``; nothing known (``[]``, False) for a family the catalogue lacks.
    """
    try:
        return licences_of(families.get(family_id))
    except AppError:
        return [], False


def version_weights(version_dir: Path, files: list[str], families: Families) -> JsonObject:
    """Describe the weights of one version for the manifest.

    Args:
        version_dir: ``models/m<N>``.
        files: the files of its model written into the archive, relative to the version folder.
        families: the catalogue, for a card without licences.

    Returns:
        ``{"version", "family", "files", "licences", "research_only"}``.
    """
    try:
        card = json.loads((version_dir / CARD_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        card = {}
    family = str(card.get("family", ""))
    licences = [str(name) for name in card.get("licences") or []]
    research_only = bool(card.get("research_only"))
    if "licences" not in card:
        licences, research_only = family_licences(family, families)
    return {
        "version": int(version_dir.name[1:]),
        "family": family,
        "files": sorted(files),
        "licences": licences,
        "research_only": research_only,
    }
