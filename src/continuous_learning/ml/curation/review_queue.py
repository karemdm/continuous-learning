"""The review queue of Curation: images a person sent to review, kept in ``<project>/curation/review.json``.

Only images that wait for an answer to a suggestion can be sent (the ones a version suggested a class for and
nobody has labelled). The queue is a list of ids; what the screens read is the part still pending, so an image
labelled, excluded or removed since is no longer in it. The Label screen opens it with the ``ids`` filter of
the image list.
"""

from collections.abc import Sequence
from pathlib import Path

from continuous_learning.core.errors import AppError
from continuous_learning.core.storage import read_json, utc_now, write_json
from continuous_learning.labeling.labels import Labels

FORMAT_VERSION = 1
REVIEW_FILE = Path("curation") / "review.json"


def write_queue(project_dir: Path, ids: Sequence[str]) -> None:
    """Replace the queue (an empty one removes the file).

    Args:
        project_dir: the project folder.
        ids: the images, in the order to review them.
    """
    path = project_dir / REVIEW_FILE
    if not ids:
        path.unlink(missing_ok=True)
        return
    write_json(path, {"format_version": FORMAT_VERSION, "at": utc_now(), "ids": list(ids)})


def read_queue(project_dir: Path) -> list[str]:
    """Read the queue.

    Args:
        project_dir: the project folder.

    Returns:
        The ids; empty when there is none or the file cannot be read.
    """
    path = project_dir / REVIEW_FILE
    if not path.is_file():
        return []
    try:
        return [str(item) for item in read_json(path, FORMAT_VERSION)["ids"]]
    except (AppError, KeyError, TypeError):
        return []


def pending_ids(labels: Labels, project_id: str, annotation_type: str, ids: Sequence[str]) -> list[str]:
    """Keep the images that wait for an answer to a suggestion of a type.

    Args:
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type.
        ids: the images asked about.

    Returns:
        The pending ones, in the order of the image list.
    """
    _, pending = labels.list_images(
        project_id,
        "all",
        0,
        max(1, len(ids)),
        annotation_type=annotation_type,
        only=list(ids),
        suggested=True,
    )
    return [item.id for item, _ in pending]


def send_to_queue(
    labels: Labels, project_id: str, annotation_type: str, ids: Sequence[str]
) -> tuple[list[str], list[str]]:
    """Replace the queue with the images asked that wait for an answer to a suggestion.

    Args:
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type.
        ids: the images sent (a repeated id counts once).

    Returns:
        The queue written and the ids left out (no pending suggestion), in the order asked.
    """
    wanted = list(dict.fromkeys(ids))
    queue = pending_ids(labels, project_id, annotation_type, wanted)
    write_queue(labels.projects.path_of(project_id), queue)
    queued = set(queue)
    return queue, [item for item in wanted if item not in queued]


def pending_queue(labels: Labels, project_id: str, annotation_type: str) -> list[str]:
    """Give the part of the queue that still waits for an answer.

    Args:
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type.

    Returns:
        The queued images still pending.
    """
    return pending_ids(labels, project_id, annotation_type, read_queue(labels.projects.path_of(project_id)))
