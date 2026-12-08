"""The images of the workspace: a content-addressed store, a per-project index and the import.

On disk (see ``docs/ARCHITECTURE.md``)::

    <workspace>/store/<id[:2]>/<id>.<ext>        the original, copied once per workspace
    <workspace>/store/masks/<id[:2]>/<id>.<ext>  a segmentation mask found next to an image, same idea
    <workspace>/cache/thumbs/<id[:2]>/<id>.webp  256 px thumbnail, disposable
    <workspace>/projects/<project>/images.json   the images of one project

The id is the first 16 hex digits of the SHA-256 of the bytes, so the same bytes under other names (or in
another project) are one stored file. The index of a project says which images it uses and keeps the file
names they came with: a second copy of an image becomes an alias (an extra name), not a new image.

An import (``Images.ingest``) takes a progress callback and a cancel check so a job queue can run it. It
writes the index in batches and always before it returns, and only lists an image after its original and
thumbnail are in place, so a cancel, a crash or a full disk leaves a consistent index.

A PNG or TIFF that is the segmentation mask of an image of the same import (see ``masks.py``) is not an image:
it is stored under ``store/masks`` and listed in the ``masks`` of the image it belongs to, ready for the
segmentation types, and it never reaches the grid. ``detect_masks=False`` imports everything as images.

Removing an image from a project only edits that project's index. The original stays in the store (another
project may use it); freeing unreferenced originals is the job of the garbage collection of the disk budget.
Deleting a task or a job (``remove(..., free=True)``) also frees the files of the images that no other project
lists (and no project in the trash): the original, the masks and the thumbnail, and the free listeners (the
embedding cache) are told, so what a delete leaves is only what something else still uses.
"""

from continuous_learning.data.media.image_ingest import ImageIngest


class Images(ImageIngest):
    """The images of an open workspace: import, listing, removal and the files of the store.

    Attributes:
        projects: the projects of the workspace.
    """
