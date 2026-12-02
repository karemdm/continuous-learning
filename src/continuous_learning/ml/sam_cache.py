"""The cache of image embeddings of SAM 2.1: the encoder runs once per image, every prompt reuses its output.

The image encoder is the slow half of SAM (seconds on a CPU); the decoder that turns a click, a box or a grid
of points into a mask takes milliseconds. So the embedding of an image is kept on disk and the decoder
reads it: the second click on an image, or the matching families that decode a grid of points, never
encode it again.

Layout: ``<workspace>/cache/sam/<component>/<variant>/<image id>.<precision>.npz``. The key is the image id,
the component (the family of the network) and the variant, plus the precision: ``f32`` keeps the arrays as the
encoder gives them, ``f16`` halves the size (about 8 MB instead of 17 MB per image for SAM 2.1 tiny) at a
small
loss that the decoder does not notice. Another variant, component or precision is another file, never mixed.

The **disk ceiling** bounds the whole ``cache/sam`` folder. When a write takes it over, the files least
recently used go first (a read refreshes the time of a file), but never the ones the job is working on. The
cache holds only what can be computed again, so evicting is always safe.

This module is pure: no torch, no NumPy. The worker (``workers/sam.py``) writes the files; the server decides
where they go and what to keep.
"""

import os
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

PRECISIONS = ("f32", "f16")
DEFAULT_PRECISION = "f16"
SUFFIX = ".npz"
TEMPORARY = ".part"
SAM_FOLDER = Path("cache") / "sam"
DEFAULT_CEILING = 4 * 1024**3  # bytes; about 250 images of SAM 2.1 tiny in half precision
STALE_SECONDS = 3600.0  # an unfinished write older than this is abandoned

Encoder = Callable[[str, Path], None]


@dataclass(frozen=True)
class CacheStats:
    """What the cache holds.

    Attributes:
        files: embeddings of this component and variant.
        bytes: their size on disk.
        total_bytes: the size of the whole ``cache/sam`` folder (every component and variant).
        ceiling: the disk ceiling.
    """

    files: int
    bytes: int
    total_bytes: int
    ceiling: int


@dataclass
class Fetch:
    """The outcome of ``SamCache.fetch``.

    Attributes:
        path: the file that holds the embedding.
        hit: True when it was already there (the encoder did not run).
    """

    path: Path
    hit: bool


def _size(path: Path) -> int:
    """Give the size of a file, 0 when it is gone.

    Args:
        path: the file.

    Returns:
        Its size in bytes.
    """
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _plain(name: str) -> bool:
    """Tell whether a name is one path part (it cannot leave its folder).

    Args:
        name: the name.

    Returns:
        True for a non-empty name without separators that does not start with a dot.
    """
    return bool(name) and "/" not in name and "\\" not in name and not name.startswith(".")


class SamCache:
    """The embeddings of one component variant at one precision, inside the shared ceiling.

    Args:
        workspace_root: the workspace.
        component: the component id (``sam21``).
        variant: the variant id (``tiny``).
        precision: ``f32`` or ``f16``.
        ceiling: the disk ceiling of the whole ``cache/sam`` folder, in bytes.

    Raises:
        ValueError: if the precision is unknown, the ceiling is not positive or an id is not a plain name.
    """

    def __init__(
        self,
        workspace_root: Path,
        component: str,
        variant: str,
        precision: str = DEFAULT_PRECISION,
        ceiling: int = DEFAULT_CEILING,
    ) -> None:
        if precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}, not {precision}")
        if ceiling < 1:
            raise ValueError("the ceiling must be positive")
        for name in (component, variant):
            if not _plain(name):
                raise ValueError(f"{name!r} is not a plain name")
        self.root = workspace_root / SAM_FOLDER
        self.folder = self.root / component / variant
        self.precision = precision
        self.ceiling = ceiling
        self.hits = 0
        self.misses = 0

    def path_of(self, image_id: str) -> Path:
        """Give where the embedding of an image is kept.

        Args:
            image_id: the image id.

        Returns:
            ``<folder>/<image id>.<precision>.npz``.

        Raises:
            ValueError: if the id is not a plain name (it would leave the folder).
        """
        if not _plain(image_id):
            raise ValueError(f"{image_id!r} is not a plain image id")
        return self.folder / f"{image_id}.{self.precision}{SUFFIX}"

    def temporary_of(self, image_id: str) -> Path:
        """Give the name an encoder writes to before it replaces the final file.

        Args:
            image_id: the image id.

        Returns:
            ``<final path>.part``.
        """
        target = self.path_of(image_id)
        return target.with_name(target.name + TEMPORARY)

    def has(self, image_id: str) -> bool:
        """Tell whether an image has its embedding.

        Args:
            image_id: the image id.

        Returns:
            True when the file exists and is not empty.
        """
        return _size(self.path_of(image_id)) > 0

    def missing(self, image_ids: Iterable[str]) -> list[str]:
        """Pick the images without an embedding.

        Args:
            image_ids: the images asked for.

        Returns:
            Those that need the encoder, in the same order.
        """
        return [image_id for image_id in image_ids if not self.has(image_id)]

    def touch(self, image_id: str) -> None:
        """Mark an embedding as used just now (the files least recently used are evicted first).

        Args:
            image_id: the image id.
        """
        try:
            os.utime(self.path_of(image_id))
        except OSError:  # evicted by another job in between: the next read encodes it again
            return

    def fetch(self, image_id: str, encode: Encoder) -> Fetch:
        """Give the embedding of an image, encoding it only when it is not cached.

        Args:
            image_id: the image id.
            encode: called with the image id and the target path on a miss; it must leave the finished
                embedding at that path (write ``temporary_of`` and replace, so a crash leaves no half file).

        Returns:
            The file and whether it was a hit.

        Raises:
            FileNotFoundError: if ``encode`` returned without writing the file.
        """
        target = self.path_of(image_id)
        if self.has(image_id):
            self.hits += 1
            self.touch(image_id)
            return Fetch(target, True)
        self.misses += 1
        target.parent.mkdir(parents=True, exist_ok=True)
        encode(image_id, target)
        if _size(target) == 0:
            raise FileNotFoundError(f"the encoder wrote nothing for {image_id}")
        return Fetch(target, False)

    def _all(self) -> list[Path]:
        """List every embedding file of the whole cache folder.

        Returns:
            The finished files (not the unfinished writes).
        """
        if not self.root.is_dir():
            return []
        return [path for path in self.root.rglob(f"*{SUFFIX}") if path.is_file()]

    def stats(self) -> CacheStats:
        """Count what the cache holds.

        Returns:
            The counts and sizes.
        """
        own = (
            [path for path in self.folder.glob(f"*{SUFFIX}") if path.is_file()]
            if self.folder.is_dir()
            else []
        )
        return CacheStats(
            files=len(own),
            bytes=sum(_size(path) for path in own),
            total_bytes=sum(_size(path) for path in self._all()),
            ceiling=self.ceiling,
        )

    def prune(self, now: float | None = None) -> int:
        """Remove the unfinished writes an earlier job left behind.

        Only files older than ``STALE_SECONDS`` go, so a write in progress on another lane is never touched.

        Args:
            now: the current time (seconds since the epoch); None reads the clock.

        Returns:
            The number of files removed.
        """
        moment = time.time() if now is None else now
        removed = 0
        if not self.root.is_dir():
            return 0
        for path in self.root.rglob(f"*{TEMPORARY}"):
            try:
                if moment - path.stat().st_mtime > STALE_SECONDS:
                    path.unlink()
                    removed += 1
            except OSError:  # finished or removed by its own job in between
                continue
        return removed

    def enforce_ceiling(self, keep: Iterable[str] = ()) -> int:
        """Evict the files least recently used until the cache is under the ceiling.

        Args:
            keep: image ids of this variant and precision that must stay (the ones the job just made).

        Returns:
            The number of files removed.
        """
        protected = {self.path_of(image_id) for image_id in keep}
        entries = []
        for path in self._all():
            try:
                status = path.stat()
            except OSError:
                continue
            entries.append((status.st_mtime, path, status.st_size))
        total = sum(size for _, _, size in entries)
        removed = 0
        for _, path, size in sorted(entries):
            if total <= self.ceiling:
                break
            if path in protected:
                continue
            try:
                path.unlink()
            except OSError:
                continue
            total -= size
            removed += 1
        return removed
