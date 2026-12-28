"""Which files of a project folder go into its archive, and which stay out and why.

Everything a person made or a version recorded goes: ``project.json`` (classes and types),
``images.json``, ``tasks.json``, the tags, marks, saved views, exclusions, the image trash, the
near-duplicate groups, the label files and the mask files they point at, the curation files, and every saved
version (``models/m<N>/``: card, examples, check set, answers, order, measure) with the run logs
(``models/runs/``) and the files of ``models/`` (current version, retired numbers, learning on its own). The
snapshots (``snapshots/``) go too.

Out stay, counted by reason in the manifest:

- ``cache``: folders named ``cache``, ``tmp`` or ``checkpoint``, the label indexes (``labels.index.json``,
  ``labels.<type>.index.json``) and the stored layouts of the similarity map (``curation/map-<fp>.npz``,
  ``curation/pca-<fp>.npz``), which the app rebuilds;
- ``embeddings``: the vectors a worker left next to a version (``vectors.npy``, ...): embedding caches are
  never exported;
- ``log``: text logs (``*.log``, ``*.txt``), which may quote paths of this computer;
- ``unfinished``: temporary files, the files of a running worker (``spec.json``, ``cancel``) and the folder of
  a version that was never written (no ``card.json``);
- ``weights``: the files of a version's model (its ``artefact`` and its ``weights/`` folder) unless asked for;
- ``unknown``: any other kind of file, and any file in a folder a project does not have (``PROJECT_FOLDERS``).
"""

import json
import os
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from continuous_learning.labeling.classes.constants import LABELS_FOLDER
from continuous_learning.labeling.classes.label_index import LABEL_SUFFIX
from continuous_learning.labeling.shapes.mask_files import MASKS_FOLDER
from continuous_learning.ml.curation.map_store import CURATION_FOLDER, is_map_file
from continuous_learning.ml.versions.models import CARD_FILE, FOLDER_PATTERN, MODELS_FOLDER
from continuous_learning.projects.data_changes import is_index

DATA = "data"
WEIGHTS = "weights"
CACHE = "cache"
EMBEDDINGS = "embeddings"
LOG = "log"
UNFINISHED = "unfinished"
UNKNOWN = "unknown"

# The folders of a project folder (its other files lie at its top)
PROJECT_FOLDERS = frozenset(
    {LABELS_FOLDER, MASKS_FOLDER, "snapshots", MODELS_FOLDER, CURATION_FOLDER, "suggestions"}
)
CACHE_FOLDERS = frozenset({"cache", "tmp", "checkpoint"})
EMBEDDING_FILES = frozenset({"vectors.npy", "normal_vectors.npy", "text.npy"})
WORKER_FILES = frozenset({"spec.json", "cancel", "reserved.json"})
TEMPORARY_SUFFIXES = (".part", ".tmp")
BACKUP_SUFFIXES = (".bak", ".damaged")
LOG_SUFFIXES = frozenset({".log", ".txt"})
TEXT_SUFFIXES = frozenset({".json", ".jsonl"})
DATA_SUFFIXES = TEXT_SUFFIXES | frozenset({".png", ".tif", ".tiff", ".webp", ".npz", ".npy"})
WEIGHTS_FOLDER = "weights"


@dataclass(frozen=True)
class Planned:
    """A file of the project chosen for the archive.

    Attributes:
        relative: its path inside the project folder, with ``/``.
        path: the file.
        role: ``data`` (always written) or ``weights`` (written only when asked for).
    """

    relative: str
    path: Path
    role: str

    @property
    def is_text(self) -> bool:
        """Tell whether the file is JSON (cleaned of paths before it is written).

        Returns:
            True for ``.json`` and ``.jsonl``.
        """
        return self.path.suffix.lower() in TEXT_SUFFIXES


@dataclass
class Plan:
    """The files of a project folder sorted for an archive.

    Attributes:
        files: the files to consider writing, in a stable order (data and weights).
        skipped: the files left out, by reason.
    """

    files: list[Planned] = field(default_factory=list)
    skipped: dict[str, int] = field(default_factory=dict)

    def skip(self, reason: str, count: int = 1) -> None:
        """Count files left out.

        Args:
            reason: why.
            count: how many (zero changes nothing).
        """
        if count:
            self.skipped[reason] = self.skipped.get(reason, 0) + count


def weight_files(version_dir: Path) -> frozenset[str]:
    """Name the files of a version that are its model, as its card lists them.

    Args:
        version_dir: ``models/m<N>``.

    Returns:
        The paths relative to the version folder, with ``/`` (empty when the card cannot be read).
    """
    try:
        card = json.loads((version_dir / CARD_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return frozenset()
    artefact = card.get("artefact") if isinstance(card, dict) else None
    files = artefact.get("files") if isinstance(artefact, dict) else None
    return frozenset(str(name) for name in files) if isinstance(files, list) else frozenset()


def file_reason(path: Path) -> str | None:
    """Say why a file is left out whatever folder it is in.

    Args:
        path: the file.

    Returns:
        The reason, or None when the file may go.
    """
    name = path.name
    lowered = name.lower()
    reason: str | None = None
    if is_index(name) or lowered.endswith(BACKUP_SUFFIXES):
        reason = CACHE
    elif name in EMBEDDING_FILES:
        reason = EMBEDDINGS
    elif name in WORKER_FILES or name.startswith(".") or lowered.endswith(TEMPORARY_SUFFIXES):
        reason = UNFINISHED
    elif path.suffix.lower() in LOG_SUFFIXES:
        reason = LOG
    return reason


def entries_of(folder: Path) -> list[os.DirEntry[str]]:
    """List a folder in a stable order (``os.scandir`` knows which entries are folders without a ``stat``).

    Args:
        folder: the folder.

    Returns:
        Its entries, sorted by path.
    """
    with os.scandir(folder) as found:
        return sorted(found, key=lambda entry: Path(entry.path))


def walk(folder: Path) -> Iterator[Path]:
    """Give the files under a folder in a stable order, without the cache folders.

    Args:
        folder: the folder.

    Yields:
        Each file, sorted by path (the files of the cache folders are counted by ``cache_count``).
    """
    for entry in entries_of(folder):
        if entry.is_dir():
            if entry.name not in CACHE_FOLDERS:
                yield from walk(Path(entry.path))
        elif entry.is_file():
            yield Path(entry.path)


def cache_count(folder: Path, inside: bool = False) -> int:
    """Count the files inside the cache folders under a folder.

    Args:
        folder: the folder.
        inside: True when the folder is itself in a cache folder.

    Returns:
        How many files the cache folders hold, at any depth.
    """
    total = 0
    for entry in entries_of(folder):
        if entry.is_dir():
            total += cache_count(Path(entry.path), inside or entry.name in CACHE_FOLDERS)
        elif inside and entry.is_file():
            total += 1
    return total


def version_of(relative: tuple[str, ...]) -> str | None:
    """Name the version folder a file is in.

    Args:
        relative: the parts of the path inside the project folder.

    Returns:
        ``m<N>`` when the file is under ``models/m<N>/``, else None.
    """
    if len(relative) > 2 and relative[0] == MODELS_FOLDER and FOLDER_PATTERN.match(relative[1]):
        return relative[1]
    return None


def plan_project(project_dir: Path) -> Plan:
    """Sort the files of a project folder for its archive.

    Args:
        project_dir: ``projects/<id>``.

    Returns:
        The files that may go and the count of those that stay out, by reason.
    """
    plan = Plan()
    plan.skip(CACHE, cache_count(project_dir))
    sort_files(project_dir, walk(project_dir), plan)
    return plan


def image_of(relative: str) -> str | None:
    """Name the image a file of the project belongs to alone: its label file or one of its masks.

    Args:
        relative: the path inside the project folder, with ``/``.

    Returns:
        The image id for ``labels/<id>.json`` and ``masks/<id>/...``, else None (a file of the whole project).
    """
    parts = relative.split("/")
    if len(parts) == 2 and parts[0] == LABELS_FOLDER and parts[1].endswith(LABEL_SUFFIX):
        return parts[1][: -len(LABEL_SUFFIX)]
    if len(parts) > 2 and parts[0] == MASKS_FOLDER:
        return parts[1]
    return None


def image_files(project_dir: Path, image_id: str) -> list[Planned]:
    """List the files of one image as they are now: its label file and its masks.

    Read under the lock of the project, so a label and the masks it names are taken at one moment even when
    the image was labeled again since the plan.

    Args:
        project_dir: ``projects/<id>``.
        image_id: the image.

    Returns:
        The files that go, in the order of ``plan_project`` (none when the image lost its label since).
    """
    label = project_dir / LABELS_FOLDER / f"{image_id}{LABEL_SUFFIX}"
    masks = project_dir / MASKS_FOLDER / image_id
    paths = [label] if label.is_file() else []
    plan = Plan()
    sort_files(project_dir, [*paths, *(walk(masks) if masks.is_dir() else [])], plan)
    return plan.files


def plan_weights(project_dir: Path) -> list[Planned]:
    """List the weight files an archive of a project would carry, walking only the folder of the versions.

    Args:
        project_dir: ``projects/<id>``.

    Returns:
        The planned files of role ``weights``, in the order of ``plan_project``.
    """
    models = project_dir / MODELS_FOLDER
    if not models.is_dir():
        return []
    plan = Plan()
    sort_files(project_dir, walk(models), plan)
    return [planned for planned in plan.files if planned.role == WEIGHTS]


def sort_files(project_dir: Path, paths: Iterable[Path], plan: Plan) -> None:
    """Add files of a project folder to a plan: kept with their role, or counted out by reason.

    Args:
        project_dir: ``projects/<id>``.
        paths: files under it.
        plan: the plan that gets them.
    """
    weights: dict[str, frozenset[str]] = {}
    for path in paths:
        relative = path.relative_to(project_dir).parts
        reason = CACHE if is_map_file(relative) else file_reason(path)
        version = version_of(relative)
        role = DATA
        if reason is None and version is not None:
            version_dir = project_dir / MODELS_FOLDER / version
            if not (version_dir / CARD_FILE).is_file():
                reason = UNFINISHED
            else:
                inside = "/".join(relative[2:])
                if version not in weights:  # the card is read once per version
                    weights[version] = weight_files(version_dir)
                listed = weights[version]
                if inside in listed or relative[2] == WEIGHTS_FOLDER:
                    role = WEIGHTS
        if reason is None and len(relative) > 1 and relative[0] not in PROJECT_FOLDERS:
            reason = UNKNOWN
        if reason is None and role == DATA and path.suffix.lower() not in DATA_SUFFIXES:
            reason = UNKNOWN
        if reason is not None:
            plan.skip(reason)
        else:
            plan.files.append(Planned("/".join(relative), path, role))
