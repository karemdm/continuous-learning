"""Values read from files, kept while the file is unchanged and replaced by every write of this process.

A file changed by another program is seen by its stamp, ``(mtime_ns, size)``. The stamp alone is not enough
for the writes of this process: a file rewritten with the same size within one tick of the file system clock
keeps its stamp. So a write puts the new value in the cache itself (or drops the entry), and every write
moves a generation on: a read that started before a write and ends after it sees the generation changed and
does not put a value that may be the older one back.
"""

import os
import threading
from collections.abc import Callable

from continuous_learning.core.storage import Stamp


def file_stamp(info: os.stat_result) -> Stamp:
    """Give the stamp of a file.

    Args:
        info: the result of ``stat`` on the file.

    Returns:
        ``(mtime_ns, size)``.
    """
    return info.st_mtime_ns, info.st_size


class StampCache[K, V]:
    """A thread-safe cache of values read from files, by key, checked by the stamp of the file."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[K, tuple[Stamp, V]] = {}
        self._generation = 0

    def get(self, key: K, stamp: Stamp) -> V | None:
        """Give the value kept for a key when it was kept for the same stamp.

        Args:
            key: the key.
            stamp: the stamp the file has now.

        Returns:
            The value, or None when there is none for this stamp.
        """
        with self._lock:
            kept = self._entries.get(key)
        return kept[1] if kept is not None and kept[0] == stamp else None

    def token(self) -> int:
        """Give the generation, to take before a file is read.

        Returns:
            The generation, to pass to ``put_read``.
        """
        with self._lock:
            return self._generation

    def put_read(self, key: K, stamp: Stamp, token: int, value: V) -> None:
        """Keep a value read from a file, unless this process wrote to the cache since the read started.

        Args:
            key: the key.
            stamp: the stamp of the file the value was read from.
            token: what ``token`` gave before the read.
            value: the value read.
        """
        with self._lock:
            if self._generation == token:
                self._entries[key] = (stamp, value)

    def put_written(self, key: K, stamp: Stamp, value: V) -> None:
        """Keep the value this process has just written.

        Args:
            key: the key.
            stamp: the stamp of the file after the write.
            value: the value written.
        """
        with self._lock:
            self._generation += 1
            self._entries[key] = (stamp, value)

    def drop(self, key: K) -> None:
        """Forget the value of a key, after this process wrote, moved or removed its file.

        Args:
            key: the key.
        """
        self.drop_where(lambda each: each == key)

    def drop_where(self, matches: Callable[[K], bool]) -> None:
        """Forget the values of every key that matches, after this process changed their files.

        Args:
            matches: tells whether a key is dropped.
        """
        with self._lock:
            self._generation += 1
            for key in [key for key in self._entries if matches(key)]:
                del self._entries[key]
