"""The stored label check: the result of the last check of a type, with the inputs it was made from.

The check is a few matrix products over every labelled image, which grows with the square of their number: a
few seconds for some thousands, minutes for a hundred thousand. So its result is written to
``curation/label_check.<type>.json`` with a ``signature`` of its inputs (the groups file of the embed job and
the class of every labelled image), and read again while they have not changed. The file is a cache: deleting
it only means the next Curation visit checks again. It is kept in memory while the file is unchanged.
"""

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from continuous_learning.core.errors import AppError
from continuous_learning.core.stamp_cache import StampCache, file_stamp
from continuous_learning.core.storage import JsonObject, read_json, write_json
from continuous_learning.data.groups import GROUPS_FILE, load_groups, measure_groups
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.curation.label_check import LabelCheck, Suspect, check_labels
from continuous_learning.ml.embeddings.embeddings import EmbeddingStore

FORMAT_VERSION = 1
FOLDER = "curation"
STORED: StampCache[str, "StoredCheck"] = StampCache()  # the files read, while unchanged


@dataclass(frozen=True)
class CheckInputs:
    """What a label check reads, and the signature that says whether a stored check still answers.

    Attributes:
        taught: the class of every labelled image that is checked, in import order (the images kept to measure
            are left out).
        signature: the digest of the groups file and of ``taught``.
    """

    taught: dict[str, str]
    signature: str


@dataclass(frozen=True)
class StoredCheck:
    """A label check as written, with the signature of its inputs.

    Attributes:
        signature: the signature of the inputs it was made from.
        check: the result.
    """

    signature: str
    check: LabelCheck


def check_path(project_dir: Path, annotation_type: str) -> Path:
    """Give the file of the stored check of a type.

    Args:
        project_dir: the project folder.
        annotation_type: the annotation type.

    Returns:
        ``curation/label_check.<type>.json``.
    """
    return project_dir / FOLDER / f"label_check.{annotation_type}.json"


def check_inputs(images: Images, labels: Labels, project_id: str, annotation_type: str) -> CheckInputs | None:
    """Read the inputs of the label check of a type from the label index, reading no embedding.

    Args:
        images: the image store.
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type.

    Returns:
        The inputs, or None before the first embed (there is no groups file).
    """
    groups = images.projects.path_of(project_id) / GROUPS_FILE
    try:
        stamp = file_stamp(groups.stat())
    except OSError:
        return None
    reference = labels.reference_ids(project_id, annotation_type)
    known = images.active(project_id)
    _, page = labels.list_images(
        project_id, "labeled", 0, max(1, len(known)), annotation_type=annotation_type
    )
    taught = {
        item.id: entry.class_id
        for item, entry in page
        if entry and entry.class_id and item.id not in reference
    }
    digest = hashlib.sha256(json.dumps([list(stamp), list(taught.items())]).encode("utf-8"))
    return CheckInputs(taught, digest.hexdigest())


def run_check(
    images: Images,
    project_id: str,
    annotation_type: str,
    inputs: CheckInputs,
    report: Callable[[int, int], None],
) -> StoredCheck:
    """Check the labels from the stored embeddings and write the result.

    Args:
        images: the image store.
        project_id: the project.
        annotation_type: the annotation type.
        inputs: what ``check_inputs`` read.
        report: called with the images done and the total as the check goes; it may raise to stop it.

    Returns:
        The check as written.
    """
    folder = images.projects.path_of(project_id)
    groups = load_groups(folder)
    if groups is None:
        result = LabelCheck(False, 0, ())
    else:
        store = EmbeddingStore(images.projects.workspace.root, groups.extractor_fp)
        ids, vectors = store.load(list(inputs.taught))
        classes = [inputs.taught[item] for item in ids]
        together = measure_groups(folder)  # the frames of a video are no independent evidence either
        result = check_labels(ids, vectors, classes, [together.get(item, item) for item in ids], report)
    stored = StoredCheck(inputs.signature, result)
    write_check(check_path(folder, annotation_type), stored)
    return stored


def write_check(path: Path, stored: StoredCheck) -> None:
    """Write a stored check.

    Args:
        path: its file.
        stored: the check.
    """
    check = stored.check
    suspects = [
        [
            item.image_id,
            item.label,
            item.suggested,
            round(item.score, 4),
            round(item.share, 4),
            [list(n) for n in item.neighbours],
        ]
        for item in check.suspects
    ]
    data: JsonObject = {
        "format_version": FORMAT_VERSION,
        "signature": stored.signature,
        "enough": check.enough,
        "checked": check.checked,
        "suspects": suspects,
    }
    write_json(path, data)
    STORED.drop(str(path))


def read_check(path: Path) -> StoredCheck | None:
    """Read a stored check, from memory while its file is unchanged.

    Args:
        path: its file.

    Returns:
        The check, or None when there is none or it cannot be read (the next check writes it again).
    """
    try:
        stamp = file_stamp(path.stat())
    except OSError:
        return None
    kept = STORED.get(str(path), stamp)
    if kept is not None:
        return kept
    token = STORED.token()
    try:
        data = read_json(path, FORMAT_VERSION)
        suspects = tuple(
            Suspect(
                str(i),
                str(label),
                str(other),
                float(score),
                float(share),
                tuple((str(a), str(b), float(c)) for a, b, c in near),
            )
            for i, label, other, score, share, near in data["suspects"]
        )
        stored = StoredCheck(
            str(data["signature"]), LabelCheck(bool(data["enough"]), int(data["checked"]), suspects)
        )
    except (AppError, KeyError, TypeError, ValueError):
        return None
    STORED.put_read(str(path), stamp, token, stored)
    return stored
