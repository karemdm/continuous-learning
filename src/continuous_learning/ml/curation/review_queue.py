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
