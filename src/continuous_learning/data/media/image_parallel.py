"""The parts of an import that run on several threads: how many threads, and what each one gives back.

Reading, hashing, copying, decoding and writing the thumbnail of a file release the interpreter lock, so a few
threads go through a folder several times faster than one. Only this work is shared: the import itself (which
image is new, which repeats another, the report, the progress, the cancel check and the index) stays on the
thread of the job, which takes the results in the order of the files while the threads work a few files ahead.
"""

import os
from dataclasses import dataclass

from continuous_learning.core.errors_data import ImageRefused
from continuous_learning.data.media.thumbnails import ImageInfo

MAX_WORKERS = 8
AHEAD_PER_WORKER = 4


def worker_count() -> int:
    """Choose how many threads an import uses: the cores but one, at least one, at most ``MAX_WORKERS``.

    Returns:
        The number of threads.
    """
    return max(1, min(MAX_WORKERS, (os.cpu_count() or 2) - 1))


@dataclass(frozen=True)
class Probe:
    """What the first look at a file found: its image id and its size, or why it cannot be imported.

    Attributes:
        image_id: the id of its bytes; empty when ``refused`` is set.
        size: its size in bytes.
        refused: the refusal, or None.
    """

    image_id: str = ""
    size: int = 0
    refused: ImageRefused | None = None


@dataclass(frozen=True)
class Prepared:
    """A file hashed and, when the project did not have its bytes, stored with its thumbnail.

    Attributes:
        probe: its id and size, or its refusal.
        stored: its size as displayed and format; the failure of the store, which the job thread reports or
            raises; or None when it was not stored (refused, or the project already had its bytes).
    """

    probe: Probe
    stored: ImageInfo | Exception | None = None
