"""The embedding cache of the workspace: one vector per (image hash, extractor fingerprint), NumPy only.

The image id is the hash of its bytes (``images.py``) and the extractor fingerprint names the network, weights
and preprocessing (``components.extractor_fingerprint``), so an embedding is computed once per workspace and
shared by every project and family that uses the same extractor. Changing the preprocessing gives another
fingerprint, hence another folder: the old vectors are never mixed in.

On disk::

    <workspace>/cache/embeddings/<extractor_fp>/
        extractor.json          what the fingerprint stands for (``format_version``, description)
        <segment>.npy           float32 (n, dim), one row per image
        <segment>.json          the commit of the segment: ``{format_version, ids, dim}``

A segment is written in two atomic steps: the vectors (a temporary file moved into place), then its ``.json``
(the same way). Only a segment whose ``.json`` exists and agrees with its vectors counts, so a crash or a
cancel at any moment leaves the cache consistent: what was committed stays, a half-written segment is
ignored and removed later. Segments have random names, so two jobs (two device lanes) can add to the same
folder at once. ``missing(ids)`` tells what is left to compute, which makes every embed job incremental.
"""

import json
import logging
import os
import secrets
import tempfile
import threading
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from continuous_learning.core.errors_projects import DamagedFile
from continuous_learning.core.storage import JsonObject, read_json, replace_file, write_json

LOGGER = logging.getLogger(__name__)

FORMAT_VERSION = 1
EMBEDDINGS_FOLDER = Path("cache") / "embeddings"
EXTRACTOR_FILE = "extractor.json"
NORM_TOLERANCE = 1e-3  # an L2-normalised row has a norm within this of 1
STALE_SECONDS = 3600.0  # a file left by an unfinished write is removed once it is this old


@dataclass(frozen=True)
class Stats:
    """What the cache of one extractor holds.

    Attributes:
        vectors: committed vectors (an image counted once).
        segments: committed segments.
        bytes: size on disk of the folder (every file).
        dim: the length of a vector, or None when the folder is empty.
    """

    vectors: int
    segments: int
    bytes: int
    dim: int | None


class EmbeddingStore:
    """The cached embeddings of one extractor. Thread-safe within a process.

    Args:
        workspace_root: the workspace.
        extractor_fp: the extractor fingerprint.
    """

    _locks: dict[Path, threading.Lock] = {}
    _locks_guard = threading.Lock()

    def __init__(self, workspace_root: Path, extractor_fp: str) -> None:
        self.extractor_fp = extractor_fp
        self.folder = workspace_root / EMBEDDINGS_FOLDER / extractor_fp
        with self._locks_guard:
            self._lock = self._locks.setdefault(self.folder, threading.Lock())

    def describe(self, description: dict[str, Any]) -> None:
        """Record what the fingerprint stands for (once; the file is never changed after).

        Args:
            description: the extractor description.
        """
        path = self.folder / EXTRACTOR_FILE
        if not path.exists():
            write_json(
                path, {"format_version": FORMAT_VERSION, "extractor_fp": self.extractor_fp, **description}
            )

    def description(self) -> JsonObject | None:
        """Read what the fingerprint stands for.

        Returns:
            The description, or None when it was never written or is damaged.
        """
        try:
            return read_json(self.folder / EXTRACTOR_FILE, FORMAT_VERSION)
        except DamagedFile:
            return None

    def _segments(self) -> list[tuple[Path, list[str]]]:
        """List the committed segments with their ids.

        Returns:
            ``(vectors file, ids)`` per segment, in name order; damaged commits are skipped.
        """
        found: list[tuple[Path, list[str]]] = []
        if not self.folder.is_dir():
            return found
        for commit in sorted(self.folder.glob("s*.json")):
            vectors = commit.with_suffix(".npy")
            try:
                data = read_json(commit, FORMAT_VERSION)
                ids = [str(item) for item in data["ids"]]
            except (DamagedFile, KeyError, TypeError) as error:
                LOGGER.warning("embedding segment %s skipped: %s", commit.name, error)
                continue
            if vectors.is_file():
                found.append((vectors, ids))
        return found

    def ids(self) -> set[str]:
        """List the images that have a vector.

        Returns:
            Their ids.
        """
        return {image_id for _, ids in self._segments() for image_id in ids}

    def missing(self, ids: Iterable[str]) -> list[str]:
        """Tell which images still need a vector.

        Args:
            ids: image ids, in the order wanted.

        Returns:
            Those without a committed vector, in the same order, without repeats.
        """
        present = self.ids()
        seen: set[str] = set()
        result: list[str] = []
        for image_id in ids:
            if image_id not in present and image_id not in seen:
                seen.add(image_id)
                result.append(image_id)
        return result

    def add(self, ids: Sequence[str], vectors: np.ndarray) -> int:
        """Commit a segment.

        Args:
            ids: the image ids, one per row.
            vectors: float32 (n, dim), L2-normalised rows.

        Returns:
            The number of vectors committed (0 for an empty segment, which writes nothing).

        Raises:
            ValueError: if the shape, dtype, values or norms are wrong, an id repeats, or the length differs
                from the vectors already cached.
        """
        matrix = self._check(ids, vectors)
        if not len(ids):
            return 0
        with self._lock:
            self._commit(ids, matrix)
        return len(ids)

    def _commit(self, ids: Sequence[str], matrix: np.ndarray) -> Path:
        """Write one segment in its two atomic steps (the caller holds the lock of the store).

        Args:
            ids: the image ids, one per row.
            matrix: the vectors, float32 (n, dim).

        Returns:
            The ``.json`` commit of the new segment.
        """
        self.folder.mkdir(parents=True, exist_ok=True)
        name = f"s{time.time_ns():020d}{secrets.token_hex(4)}"
        target = self.folder / f"{name}.npy"
        descriptor, temp_name = tempfile.mkstemp(dir=self.folder, prefix=f"{name}.", suffix=".tmp")
        temp = Path(temp_name)
        try:
            with os.fdopen(descriptor, "wb") as handle:
                np.save(handle, matrix)
                handle.flush()
                os.fsync(handle.fileno())
            replace_file(temp, target)
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
        commit = self.folder / f"{name}.json"
        write_json(commit, {"format_version": FORMAT_VERSION, "ids": list(ids), "dim": int(matrix.shape[1])})
        return commit

    @staticmethod
    def _forget(commit: Path) -> None:
        """Delete a segment of ours that is not wanted after all (best effort: ``prune`` removes leftovers).

        Args:
            commit: the ``.json`` commit of the segment.
        """
        for path in (commit, commit.with_suffix(".npy")):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                continue

    def drop(self, ids: Iterable[str]) -> int:
        """Delete the vectors of some images (their files were deleted from the store).

        A segment whose images all go is deleted; one that keeps some is rewritten without the others (the
        new segment is committed before the old one goes, so a failure never loses a vector that stays). A
        segment another program keeps open is left as it is.

        Args:
            ids: the image ids; ids with no vector are ignored.

        Returns:
            The number of vectors deleted.
        """
        gone = set(ids)
        dropped = 0
        with self._lock:
            for vectors_path, segment_ids in self._segments():
                hit = [image_id for image_id in segment_ids if image_id in gone]
                if not hit:
                    continue
                keep = [row for row, image_id in enumerate(segment_ids) if image_id not in gone]
                commit = vectors_path.with_suffix(".json")
                fresh: Path | None = None
                if keep:
                    matrix = np.load(vectors_path, allow_pickle=False)
                    fresh = self._commit(
                        [segment_ids[row] for row in keep], np.ascontiguousarray(matrix[keep])
                    )
                try:
                    commit.unlink()
                except OSError:
                    if fresh is not None:
                        self._forget(fresh)
                    continue
                try:
                    vectors_path.unlink(missing_ok=True)
                except OSError:  # open elsewhere: an orphan without commit, ``prune`` removes it later
                    pass
                dropped += len(hit)
        return dropped

    def adopt(self, vectors_path: Path, ids_path: Path) -> int:
        """Commit a segment a worker wrote (its ``.npy`` and its ids as a JSON list).

        Args:
            vectors_path: the vectors.
            ids_path: the ids.

        Returns:
            The number of vectors committed.

        Raises:
            ValueError: if the files cannot be read or do not form a valid segment.
        """
        try:
            ids = json.loads(ids_path.read_text(encoding="utf-8"))
            vectors = np.load(vectors_path, allow_pickle=False)
        except (OSError, ValueError) as error:
            raise ValueError(f"segment unreadable: {error}") from error
        if not isinstance(ids, list):
            raise ValueError("segment ids are not a list")
        return self.add([str(item) for item in ids], vectors)

    def _check(self, ids: Sequence[str], vectors: np.ndarray) -> np.ndarray:
        """Validate a segment before it is committed.

        Args:
            ids: the image ids.
            vectors: the vectors.

        Returns:
            The vectors as a C-contiguous float32 matrix.

        Raises:
            ValueError: if anything is wrong (see ``add``).
        """
        if vectors.ndim != 2 or vectors.shape[0] != len(ids):
            raise ValueError(f"segment shape {vectors.shape} does not match {len(ids)} ids")
        if vectors.dtype != np.float32:
            raise ValueError(f"segment dtype is {vectors.dtype}, expected float32")
        if len(set(ids)) != len(ids):
            raise ValueError("an id repeats in the segment")
        if not len(ids):
            return vectors
        if not np.all(np.isfinite(vectors)):
            raise ValueError("segment has values that are not finite")
        norms = np.linalg.norm(vectors, axis=1)
        if np.any(np.abs(norms - 1.0) > NORM_TOLERANCE):
            raise ValueError("segment rows are not L2-normalised")
        segments = self._segments()
        dim = int(np.load(segments[0][0], mmap_mode="r", allow_pickle=False).shape[1]) if segments else None
        if dim is not None and dim != vectors.shape[1]:
            raise ValueError(f"segment dim {vectors.shape[1]} differs from the cache ({dim})")
        return np.ascontiguousarray(vectors)

    def load(self, ids: Iterable[str] | None = None) -> tuple[list[str], np.ndarray]:
        """Read cached vectors.

        Args:
            ids: the images wanted, in order; None reads every cached image.

        Returns:
            The ids found (in the order asked; images without a vector are left out) and their vectors,
            float32 (n, dim). An empty cache gives ``([], (0, 0))``.
        """
        rows: dict[str, tuple[Path, int]] = {}
        for vectors_path, segment_ids in self._segments():
            for row, image_id in enumerate(segment_ids):
                rows[image_id] = (vectors_path, row)
        wanted = list(rows) if ids is None else [image_id for image_id in ids if image_id in rows]
        if not wanted:
            return [], np.zeros((0, 0), dtype=np.float32)
        matrices: dict[Path, np.ndarray] = {}
        picked: list[np.ndarray] = []
        for image_id in wanted:
            path, row = rows[image_id]
            if path not in matrices:
                matrices[path] = np.load(path, mmap_mode="r", allow_pickle=False)
            picked.append(np.asarray(matrices[path][row], dtype=np.float32))
        return wanted, np.stack(picked)

    def stats(self) -> Stats:
        """Count what the cache holds.

        Returns:
            The counts and the size on disk.
        """
        segments = self._segments()
        size = 0
        if self.folder.is_dir():
            for path in self.folder.iterdir():
                try:
                    size += path.stat().st_size
                except OSError:  # a temporary file of another lane, gone in between
                    continue
        dim: int | None = None
        if segments:
            header = np.load(segments[0][0], mmap_mode="r", allow_pickle=False)
            dim = int(header.shape[1])
        vectors = len({image_id for _, ids in segments for image_id in ids})
        return Stats(vectors=vectors, segments=len(segments), bytes=size, dim=dim)

    def prune(self, now: float | None = None) -> int:
        """Remove what unfinished writes left behind (temporary files, vectors without a commit).

        Only files older than ``STALE_SECONDS`` go, so a write in progress on another lane is never touched.

        Args:
            now: the current time (seconds since the epoch); None reads the clock.

        Returns:
            The number of files removed.
        """
        if not self.folder.is_dir():
            return 0
        moment = time.time() if now is None else now
        removed = 0
        for path in self.folder.iterdir():
            orphan = path.suffix == ".tmp" or (
                path.suffix == ".npy" and not path.with_suffix(".json").exists()
            )
            try:
                if orphan and moment - path.stat().st_mtime > STALE_SECONDS:
                    path.unlink()
                    removed += 1
            except OSError:
                continue
        return removed


def drop_everywhere(workspace_root: Path, ids: Iterable[str]) -> int:
    """Delete the vectors of some images from the cache of every extractor of a workspace.

    Args:
        workspace_root: the workspace.
        ids: the image ids.

    Returns:
        The number of vectors deleted (an image counted once per extractor).
    """
    wanted = list(ids)
    base = workspace_root / EMBEDDINGS_FOLDER
    if not wanted or not base.is_dir():
        return 0
    return sum(
        EmbeddingStore(workspace_root, folder.name).drop(wanted)
        for folder in sorted(base.iterdir())
        if folder.is_dir()
    )
