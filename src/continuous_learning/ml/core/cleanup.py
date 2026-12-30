"""Clear what the app can rebuild: the embeddings cache and the weights no version uses.

Two kinds of files are cleared, and nothing else:

- **embeddings** (``<workspace>/cache/embeddings``): one vector per image and extractor, computed again by
  the next embed job. They can be cleared for one project (the vectors of its images, in every extractor) or
  for the whole workspace. The cache is shared by image content, so an image that two projects hold loses its
  vector for both; it is computed again where it is needed;
- **weights** (``<workspace>/cache/weights``): the pretrained networks that were downloaded. A file is
  *in use* when a version card of any project names its component and variant (a memory version predicts with
  that backbone; a fine-tuned classification version does not count, see ``keeps_own_weights``) or names a
  family variant that runs it (a segmentation or anomaly version). The networks of the click-to-segment tool
  of Label (``INTERACTIVE_FAMILIES``) are always in use: the annotator needs them whatever the versions. Every
  other file, including a half-downloaded ``.part`` file, is *unused* and can go. The next job that
  needs it downloads it again (and asks for consent again). The report names, for each file, its pinned
  revision and the versions that need it.

``verify_weights`` hashes every downloaded file of the catalogue again and deletes the ones that are no longer
the pinned file; the next job that needs one downloads it again.

Labels, images, versions, runs and projects are never touched. Nothing is cleared while a job is queued or
running (``CacheBusy``): a job may be reading the cache.
"""

import re
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from continuous_learning.core.errors_projects import CacheBusy, ProjectNotFound
from continuous_learning.core.job import ACTIVE_STATES
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.media.images import Images
from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.catalog.weights import PART, WEIGHTS_FOLDER, model_name, weights_path
from continuous_learning.ml.catalog.weights_check import is_intact
from continuous_learning.ml.core.bench_interactive import INTERACTIVE_FAMILIES
from continuous_learning.ml.core.finetune_choice import FINETUNE
from continuous_learning.ml.embeddings.embeddings import EMBEDDINGS_FOLDER, EmbeddingStore, drop_everywhere
from continuous_learning.ml.versions.models import list_cards

FLOAT_BYTES = 4  # a vector is float32
WEIGHTS_NAME = re.compile(r"^(?P<network>.+)-[0-9a-f]{8}(?:\.[^.]+)?$")
TOOL_COMPONENTS = frozenset(INTERACTIVE_FAMILIES.values())  # the networks of click-to-segment in Label


def folder_bytes(folder: Path) -> int:
    """Add up the size of the files of a folder.

    Args:
        folder: the folder.

    Returns:
        The bytes of every file inside it, subfolders included (0 when it does not exist).
    """
    return sum(item.stat().st_size for item in folder.rglob("*") if item.is_file()) if folder.is_dir() else 0


@dataclass(frozen=True)
class WeightsFile:
    """One file of the weights cache.

    Attributes:
        name: the file name (``<component>-<variant>-<sha8><suffix>``).
        network: ``<component>-<variant>``, or the name itself when it does not follow that pattern.
        bytes: the size on disk.
        used: whether a version card names this network or the click-to-segment tool of Label runs it.
        revision: the pinned revision of the file in the catalogue, or None when the catalogue does not name
            the file (or downloads it from a direct address without one).
        versions: the versions that need it (``{project, project_name, type, number}``), oldest project first.
        tool: whether the click-to-segment tool of Label runs it.
    """

    name: str
    network: str
    bytes: int
    used: bool
    revision: str | None = None
    versions: tuple[JsonObject, ...] = ()
    tool: bool = False


def busy_reason(scheduler: Scheduler) -> str | None:
    """Tell which jobs keep the caches from being cleared.

    Args:
        scheduler: the job queue.

    Returns:
        The kinds of the queued or running jobs, joined by a comma (the interface puts them in words); None
        when no job is active.
    """
    kinds = {job.kind for job in scheduler.list() if job.state in ACTIVE_STATES}
    return ", ".join(sorted(kinds)) if kinds else None


def ensure_idle(scheduler: Scheduler) -> None:
    """Refuse while a job is queued or running.

    Args:
        scheduler: the job queue.

    Raises:
        CacheBusy: if a job is active.
    """
    reason = busy_reason(scheduler)
    if reason is not None:
        raise CacheBusy(reason)


@contextmanager
def idle(scheduler: Scheduler) -> Iterator[None]:
    """Refuse while a job is queued or running, then keep any job from starting until the block ends.

    A job submitted inside the block waits in its lane, so it never runs against files being removed.

    Args:
        scheduler: the job queue.

    Yields:
        Nothing; no job starts inside the ``with`` block.

    Raises:
        CacheBusy: if a job is active (the block does not run then).
    """
    with scheduler.hold():
        ensure_idle(scheduler)
        yield


def family_networks(card: JsonObject, families: Families) -> set[str]:
    """List the networks (``<component>-<variant>``) that a version of a family names by its variant.

    The card of a segmentation or an anomaly version holds the ``family`` and the ``variant``; the manifest of
    the family says which backbones the variant runs (``component_variants``, ``component_variant``, else the
    first component with the variant of the same id).

    Args:
        card: the version card.
        families: the family catalogue.

    Returns:
        The names; empty when the card names no family or the family is no longer installed.
    """
    family = families.families.get(str(card.get("family")))
    if family is None:
        return set()
    variant = next((item for item in family.variants if item["id"] == card.get("variant")), None)
    if variant is None:
        return set()
    names = list(variant.get("component_variants") or [])
    if not names and variant.get("component_variant"):
        names = [variant["component_variant"]]
    if not names and family.components:
        names = [f"{family.components[0]}:{variant['id']}"]
    return {str(name).replace(":", "-") for name in names}


def keeps_own_weights(card: JsonObject) -> bool:
    """Tell whether a version predicts with the weights it trained, not with a downloaded pretrained network.

    A fine-tuned version (``approach`` ``finetune``: classification, detection or segmentation) keeps its
    trained weights in its own folder, so it does not pin the pretrained file it started from: its predict,
    measure and export build the network from the architecture of the component and load those weights, and
    only a new training needs the pretrained file, which is downloaded again with consent. Every other
    version keeps it: a memory or matching version predicts with the backbone, an anomaly version scores
    with it.

    Args:
        card: the version card.

    Returns:
        True when the card does not need a downloaded weights file to predict.
    """
    return card.get("approach") == FINETUNE


def card_networks(card: JsonObject, families: Families) -> set[str]:
    """List the networks (``<component>-<variant>``) one version needs to predict.

    Args:
        card: the version card.
        families: the family catalogue.

    Returns:
        The names; empty for a version that keeps its own weights.
    """
    if keeps_own_weights(card):
        return set()
    found: set[str] = set()
    extractor = card.get("extractor")
    component = card.get("component")
    if isinstance(extractor, dict):
        found.add(f"{extractor.get('component')}-{extractor.get('variant')}")
    if isinstance(component, dict):
        found.add(f"{component.get('id')}-{component.get('variant')}")
    return found | family_networks(card, families)


def versions_by_network(
    images: Images, families: Families, skip: str | None = None
) -> dict[str, list[JsonObject]]:
    """Give, for each network (``<component>-<variant>``), the versions of any project that need it.

    Args:
        images: the image store (it reaches the projects).
        families: the family catalogue (a version of a family names its variant, not its networks).
        skip: a project whose versions are not counted (the one that is about to be deleted).

    Returns:
        Network name to its versions (``{project, project_name, type, number}``); a card that cannot be read
        is left out by ``list_cards``.
    """
    found: dict[str, list[JsonObject]] = {}
    projects = images.projects
    for project in projects.list_projects():
        if project.id == skip:
            continue
        for card in list_cards(projects.path_of(project.id)):
            version = {
                "project": project.id,
                "project_name": project.name,
                "type": card.get("type"),
                "number": card.get("number"),
            }
            for network in sorted(card_networks(card, families)):
                found.setdefault(network, []).append(version)
    return found


def revisions(workspace_root: Path, components: Components) -> dict[str, str]:
    """Give the pinned revision of every weights file the catalogue names, by its file name in the cache.

    Args:
        workspace_root: the workspace.
        components: the component catalogue.

    Returns:
        File name to revision; a file downloaded from a direct address without a revision is left out.
    """
    found: dict[str, str] = {}
    for component in components.components.values():
        for variant in component.variants:
            path = weights_path(workspace_root, component, variant)
            if path is not None and variant.weights is not None and variant.weights.revision:
                found[path.name] = variant.weights.revision
    return found


def network_names(components: Components) -> dict[str, dict[str, str]]:
    """Name every network of the catalogue (``<component>-<variant>``) as the model is known, per language.

    Args:
        components: the component catalogue.

    Returns:
        Network to ``{"pt": ..., "en": ...}`` (for example ``DINOv2 with registers ViT-S/14``).
    """
    return {
        f"{component.id}-{variant.id}": {
            language: model_name(component, variant, language) for language in ("pt", "en")
        }
        for component in components.components.values()
        for variant in component.variants
    }


def weights_files(
    workspace_root: Path,
    images: Images,
    families: Families,
    skip: str | None = None,
    components: Components | None = None,
) -> list[WeightsFile]:
    """List the files of the weights cache, whether each is in use and which versions need it.

    Args:
        workspace_root: the workspace.
        images: the image store.
        families: the family catalogue.
        skip: a project whose versions are not counted (the one that is about to be deleted).
        components: the component catalogue, to give each file its revision; None gives none.

    Returns:
        The files in name order (empty when nothing was downloaded).
    """
    folder = workspace_root / WEIGHTS_FOLDER
    if not folder.is_dir():
        return []
    needed = versions_by_network(images, families, skip)
    pinned = {} if components is None else revisions(workspace_root, components)
    found: list[WeightsFile] = []
    for path in sorted(folder.iterdir()):
        if not path.is_file():
            continue
        match = WEIGHTS_NAME.match(path.name)
        network = match.group("network") if match else path.name
        partial = path.name.endswith(PART)
        versions = () if partial else tuple(needed.get(network, ()))
        tool = not partial and network.split("-", 1)[0] in TOOL_COMPONENTS
        found.append(
            WeightsFile(
                path.name,
                network,
                path.stat().st_size,
                bool(versions) or tool,
                None if partial else pinned.get(path.name),
                versions,
                tool,
            )
        )
    return found


def project_vectors(workspace_root: Path, image_ids: set[str]) -> tuple[int, int]:
    """Count the vectors of some images in the cache of every extractor.

    Args:
        workspace_root: the workspace.
        image_ids: the image ids.

    Returns:
        The vectors and their size on disk, estimated as ``vectors x dim x 4`` bytes.
    """
    base = workspace_root / EMBEDDINGS_FOLDER
    vectors = 0
    size = 0
    if not base.is_dir():
        return 0, 0
    for folder in sorted(base.iterdir()):
        if not folder.is_dir():
            continue
        store = EmbeddingStore(workspace_root, folder.name)
        hit = len(store.ids() & image_ids)
        if hit:
            vectors += hit
            size += hit * (store.stats().dim or 0) * FLOAT_BYTES
    return vectors, size


def report(
    scheduler: Scheduler,
    workspace_root: Path,
    images: Images,
    families: Families,
    components: Components | None = None,
) -> JsonObject:
    """Say what the caches hold and what clearing would free.

    Args:
        scheduler: the job queue.
        workspace_root: the workspace.
        images: the image store.
        families: the family catalogue.
        components: the component catalogue, to give each weights file its revision; None gives none.

    Returns:
        ``busy`` (why nothing can be cleared now, or None); ``embeddings``: ``bytes``, ``vectors`` and
        ``projects`` (``id``, ``name``, ``vectors``, ``bytes`` of the vectors of its images); ``weights``:
        ``files`` (``name``, ``network``, ``bytes``, ``used``, ``revision``, ``versions``, the versions
        that need it, and ``tool``, run by click-to-segment), ``used_bytes`` and ``unused_bytes``.
    """
    base = workspace_root / EMBEDDINGS_FOLDER
    folders = sorted(item for item in base.iterdir() if item.is_dir()) if base.is_dir() else []
    vectors = sum(EmbeddingStore(workspace_root, folder.name).stats().vectors for folder in folders)
    projects: list[JsonObject] = []
    for project in images.projects.list_projects():
        count, size = project_vectors(workspace_root, set(images.load(project.id)))
        projects.append({"id": project.id, "name": project.name, "vectors": count, "bytes": size})
    return {
        "busy": busy_reason(scheduler),
        "embeddings": {"bytes": folder_bytes(base), "vectors": vectors, "projects": projects},
        "weights": weights_detail(workspace_root, images, families, components),
    }


def weights_detail(
    workspace_root: Path, images: Images, families: Families, components: Components | None = None
) -> JsonObject:
    """Say which downloaded weights files exist and which version needs each, without reading the caches.

    Args:
        workspace_root: the workspace.
        images: the image store.
        families: the family catalogue.
        components: the component catalogue, to give each weights file its revision; None gives none.

    Returns:
        ``files`` (``name``, ``network``, ``label`` (the model name per language, null when the network is not
        in the catalogue), ``bytes``, ``used``, ``revision``, ``versions`` and ``tool``),
        ``used_bytes`` and ``unused_bytes``.
    """
    files = weights_files(workspace_root, images, families, components=components)
    names = {} if components is None else network_names(components)
    return {
        "files": [
            {
                "name": item.name,
                "network": item.network,
                "label": names.get(item.network),
                "bytes": item.bytes,
                "used": item.used,
                "revision": item.revision,
                "versions": list(item.versions),
                "tool": item.tool,
            }
            for item in files
        ],
        "used_bytes": sum(item.bytes for item in files if item.used),
        "unused_bytes": sum(item.bytes for item in files if not item.used),
    }


def clear_embeddings(
    scheduler: Scheduler, workspace_root: Path, images: Images, project_id: str | None = None
) -> JsonObject:
    """Delete the embeddings cache of one project or of the whole workspace.

    Args:
        scheduler: the job queue.
        workspace_root: the workspace.
        images: the image store.
        project_id: the project whose images lose their vectors; None clears the whole cache.

    Returns:
        ``{"bytes": freed}`` (measured on disk, so a file another program kept open is not counted).

    Raises:
        CacheBusy: if a job is queued or running.
        ProjectNotFound: if ``project_id`` is not a project.
    """
    with idle(scheduler):
        base = workspace_root / EMBEDDINGS_FOLDER
        if project_id is not None and project_id not in {p.id for p in images.projects.list_projects()}:
            raise ProjectNotFound(project_id)
        before = folder_bytes(base)
        if project_id is None:
            for folder in sorted(base.iterdir()) if base.is_dir() else []:
                if folder.is_dir():
                    shutil.rmtree(folder, ignore_errors=True)
        else:
            drop_everywhere(workspace_root, images.load(project_id))
        return {"bytes": max(0, before - folder_bytes(base))}


def clear_weights(
    scheduler: Scheduler, workspace_root: Path, images: Images, families: Families
) -> JsonObject:
    """Delete the weights no version and no tool of Label uses.

    Args:
        scheduler: the job queue.
        workspace_root: the workspace.
        images: the image store.
        families: the family catalogue.

    Returns:
        ``{"bytes": freed, "files": how many files went}``.

    Raises:
        CacheBusy: if a job is queued or running.
    """
    with idle(scheduler):
        freed = 0
        removed = 0
        for item in weights_files(workspace_root, images, families):
            if item.used:
                continue
            try:
                (workspace_root / WEIGHTS_FOLDER / item.name).unlink()
            except OSError:  # open by another program: it stays, and is not counted
                continue
            freed += item.bytes
            removed += 1
        return {"bytes": freed, "files": removed}


def verify_weights(scheduler: Scheduler, workspace_root: Path, components: Components) -> JsonObject:
    """Hash every downloaded weights file of the catalogue again and delete the damaged ones.

    Args:
        scheduler: the job queue.
        workspace_root: the workspace.
        components: the component catalogue.

    Returns:
        ``{"checked": files hashed, "damaged": files that did not match and were deleted}``.

    Raises:
        CacheBusy: if a job is queued or running.
    """
    with idle(scheduler):
        checked = 0
        damaged = 0
        for component in components.components.values():
            for variant in component.variants:
                path = weights_path(workspace_root, component, variant)
                if path is None or variant.weights is None or not path.is_file():
                    continue
                checked += 1
                if not is_intact(workspace_root, path, variant.weights.sha256, force=True):
                    path.unlink(missing_ok=True)
                    damaged += 1
        return {"checked": checked, "damaged": damaged}
