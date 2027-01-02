"""What each file of an import gives back from the threads that prepare it.

Reading, hashing, copying, decoding and writing the thumbnail of a file release the interpreter lock, so a
few threads go through a folder several times faster than one (``in_order`` of ``core/threads.py``). Only this
work is shared: the import itself (which image is new, which repeats another, the report, the progress, the
cancel check and the index) stays on the thread of the job, which takes the results in the order of the files.
"""

from dataclasses import dataclass

from continuous_learning.core.errors_data import ImageRefused
from continuous_learning.data.media.thumbnails import ImageInfo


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
