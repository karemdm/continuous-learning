"""The report of what the model does not know: clusters of "Don't know" and odd batches.

Reads the suggestions of the version that writes them (the index, no label file) and the cached
embeddings of that version's extractor, and groups the images that are "Don't know"
(``ml/embeddings/unknown.py``). Images kept to measure are never part of it (their level stays hidden), a
labelled image is not "Don't know" any more, and an image a person chose to *Ignore* is left out until it is
labelled or the ignore is taken back. Nothing here writes a label.
"""

import re
from pathlib import Path

from continuous_learning.core.errors_projects import DamagedFile
from continuous_learning.core.storage import JsonObject, read_json, write_json
from continuous_learning.core.workspace import now_iso
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.review import DONT_KNOW
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.embeddings.embeddings import EmbeddingStore
from continuous_learning.ml.embeddings.unknown import batch_shares, cluster_id, cluster_unknown
from continuous_learning.ml.versions.models import read_card
from continuous_learning.ml.versions.versions import suggesting_version

FORMAT_VERSION = 1
IGNORED_FILE = "unknown_ignored.json"
EVERYTHING = 10**9
SEPARATORS = re.compile(r"[\\/]+")
SAMPLE = 8  # images of a cluster shown as a preview


def folder_name(group: str) -> str:
    """Name an import batch by its folder, never by the path (a path says where the person keeps files).

    Args:
        group: the folder an image was imported from.

    Returns:
        The last part of the path, or the whole text when it has none.
    """
    parts = [part for part in SEPARATORS.split(group) if part]
    return parts[-1] if parts else group


def ignored_ids(project_dir: Path) -> set[str]:
    """Read the images a person chose to ignore.

    Args:
        project_dir: the project folder.

    Returns:
        Their ids (empty when none, or when the file cannot be read: it only hides, never labels).
    """
    path = project_dir / IGNORED_FILE
    if not path.is_file():
        return set()
    try:
        return {str(item) for item in read_json(path, FORMAT_VERSION).get("image_ids", [])}
    except DamagedFile:
        return set()


def ignore(project_dir: Path, image_ids: set[str]) -> None:
    """Add images to the ones left out of the clusters.

    Args:
        project_dir: the project folder.
        image_ids: the images to ignore.
    """
    kept = ignored_ids(project_dir) | image_ids
    write_json(
        project_dir / IGNORED_FILE,
        {"format_version": FORMAT_VERSION, "at": now_iso(), "image_ids": sorted(kept)},
    )


def unignore(project_dir: Path, image_ids: set[str]) -> None:
    """Take images back into the clusters.

    Args:
        project_dir: the project folder.
        image_ids: the images to take back.
    """
    kept = ignored_ids(project_dir) - image_ids
    write_json(
        project_dir / IGNORED_FILE,
        {"format_version": FORMAT_VERSION, "at": now_iso(), "image_ids": sorted(kept)},
    )


def unknown_report(images: Images, labels: Labels, project_id: str, annotation_type: str) -> JsonObject:
    """Build the clusters of "Don't know" images and the share of "Don't know" per import batch.

    Args:
        images: the image store.
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type.

    Returns:
        ``{model, unknown, ignored, ignored_ids, clusters, batches}``: ``model`` is the version the
        suggestions come from (None while there is none, then the rest is empty), ``unknown`` the "Don't know"
        images not ignored, ``ignored`` how many are left out (``ignored_ids`` says which), ``clusters`` the
        groups ``{id, size, images, sample}`` and ``batches`` the items of ``ml/unknown.batch_shares`` with
        the name of the folder as ``batch``, never its path.
    """
    project_dir = images.projects.path_of(project_id)
    model = suggesting_version(project_dir, annotation_type)
    empty: JsonObject = {
        "model": model,
        "unknown": 0,
        "ignored": 0,
        "ignored_ids": [],
        "clusters": [],
        "batches": [],
    }
    if model is None:
        return empty
    _, page = labels.list_images(project_id, "all", 0, EVERYTHING, annotation_type=annotation_type)
    suggested = [
        (record, entry)
        for record, entry in page
        if entry is not None
        and entry.class_id is None
        and entry.level is not None
        and not entry.in_evaluation
    ]
    batches = batch_shares(
        [record.group for record, _ in suggested], [entry.level == DONT_KNOW for _, entry in suggested]
    )
    hidden = ignored_ids(project_dir)
    unknown = sorted(record.id for record, entry in suggested if entry.level == DONT_KNOW)
    shown = [image_id for image_id in unknown if image_id not in hidden]
    fingerprint = read_card(project_dir, model).get("extractor", {}).get("fingerprint")
    clusters: list[list[str]] = []
    if fingerprint and shown:
        store = EmbeddingStore(images.projects.workspace.root, str(fingerprint))
        found, vectors = store.load(shown)
        clusters = cluster_unknown(found, vectors)
    return {
        "model": model,
        "unknown": len(shown),
        "ignored": len(unknown) - len(shown),
        "ignored_ids": [image_id for image_id in unknown if image_id in hidden],
        "clusters": [
            {"id": cluster_id(members), "size": len(members), "images": members, "sample": members[:SAMPLE]}
            for members in clusters
        ],
        "batches": [{**item, "batch": folder_name(str(item["batch"]))} for item in batches],
    }
