"""The light index of the labels of a project: what the list, the filters and the counts read.

The truth is one JSON file per image (``labels/<image_id>.json``, see ``labels.py``). Reading 50,000 small
files for every request would be slow, so each annotation type of a project keeps an index in memory with one
small ``LabelEntry`` per file (revision, class, provenance, number of objects, boxes per class and those of
them that are not examples, the ``complete`` mark and the classes marked absent, and the reference of that
annotation type with the classes of its objects). The index is built on first use by scanning the folder and
is then kept up to date by every write, so a count or a filter never touches the files.

The index is also saved to ``labels.index.json`` (``labels.<type>.index.json`` for a type other than
classification) so a restart does not read every file again. That file is a cache and always disposable: each
row carries the ``(mtime_ns, size)`` stamp of the label file it describes, and on the next start only the
files whose stamp changed (or that are new) are read again; rows of files that no longer exist are dropped,
and so is a row of a reference of objects that an older version saved without the classes of the reference
(its file is read again), as is a row with objects that an older version saved without the objects that are
not examples, a row with rejected classes saved by format version 1 (which read a rejected "none of
these" as a rejection of its most probable class) and a row of a "none of these" that kept the suggestion it
answered (versions 1 and 2). Deleting the cache only makes the next start slower.
It is saved after a scan that read files, every ``SAVE_EVERY`` writes (or a ``SAVE_SHARE`` of its rows, when
that is more) and when the server stops, never on each write (rewriting 50,000 rows for each click would cost
more than the label itself, and an import of 100,000 labels would rewrite the whole file 200 times).
"""

import json
import logging
import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

from continuous_learning.core.errors import AppError
from continuous_learning.core.stamp_cache import file_stamp
from continuous_learning.core.storage import JsonObject, Stamp, write_json

LOGGER = logging.getLogger(__name__)

INDEX_VERSION = 3
# Version 1 counted a rejected "none of these" as a rejection of a class: its rows with rejected classes are
# read again from their files.
OLDER_VERSION = 1
# Versions 1 and 2 kept the suggestion of an image a "none of these" answered: its rows (marked complete, no
# class, a suggestion) are read again from their files.
NONE_VERSION = 2
LABEL_SUFFIX = ".json"
SAVE_EVERY = 500  # writes between two saves of the cache file, at least
SAVE_SHARE = 4  # or a quarter of its rows, so a large import rewrites the file a bounded number of times
READ_THREADS = 8  # label files a scan reads at once (the time goes into opening files, not the CPU)
SEPARATOR = "|"
BOX_REFERENCE = "boxes"  # the ``reference`` of an entry whose reference holds objects (no class id)
LIST_SEPARATOR = ";"  # between the items of a list cell (boxes per class, absent classes)
COUNT_SEPARATOR = ":"  # between a class id and its count in the boxes cell
DAMAGED_FLAG = "d"
# The cells of a row the released versions write; the number of objects, the class of the reference and
# whether a person has seen the image are optional cells after them, then the suggestion (class and
# level), for an annotation type of boxes the boxes per class, the ``complete`` mark and the absent
# classes, then the rejected classes, for a reference of objects the classes of its objects and, for an entry
# with objects, the objects per class that are not examples.
ROW_CELLS: tuple[str, ...] = ("mtime", "size", "rev", "class", "source", "flag")
# The cells of a row with the classes of a reference of objects: ``ROW_CELLS`` and ten optional ones.
SHAPED_ROW = len(ROW_CELLS) + 10
# The cells of a full row: ``SHAPED_ROW`` and the objects that are not examples.
FULL_ROW = SHAPED_ROW + 1


@dataclass(frozen=True)
class LabelEntry:
    """What the index knows about the label of one image.

    Attributes:
        image_id: the image id.
        rev: the revision of the label in the annotation type (0 when it never changed anything).
        class_id: the class of the image, or None when it has no class (also after a clear).
        source: the provenance of that class (``human``, ...), or None when there is no class.
        objects: the number of objects (boxes, polygons, masks) of the annotation type.
        reference: the class id of the reference label kept to measure (``BOX_REFERENCE`` for boxes), or None
            when the image has none.
        seen: True when a person labelled an image that has a reference (it left the evaluation).
        suggested: the class a model suggests for the image, or None.
        level: how sure the model is (``likely``, ``uncertain`` or ``dont_know``), or None.
        boxes: the number of boxes per class id, in the order of the classes first seen (boxes only).
        complete: True when a person marked every object of the image as drawn (boxes only).
        absent: the class ids a person marked "not here" on the image (boxes only).
        rejected: the classes a person rejected as the suggestion of the image, the newest last (at most
            five); the next suggestion skips them.
        reference_classes: the classes of the objects of the reference (boxes, polygons, masks), each once in
            the order they first appear; empty for a reference with a class or without objects.
        other_classes: the classes of the image after ``class_id`` when it can have several (a project with
            several classes per image); empty otherwise.
        held: the objects per class of ``boxes`` that are not examples (a model made or followed them and
            nobody chose or confirmed them), in the order of the classes first seen.
    """

    image_id: str
    rev: int
    class_id: str | None
    source: str | None
    objects: int = 0
    reference: str | None = None
    seen: bool = False
    suggested: str | None = None
    level: str | None = None
    boxes: tuple[tuple[str, int], ...] = ()
    complete: bool = False
    absent: tuple[str, ...] = ()
    rejected: tuple[str, ...] = ()
    reference_classes: tuple[str, ...] = ()
    other_classes: tuple[str, ...] = ()
    held: tuple[tuple[str, int], ...] = ()

    @property
    def class_ids(self) -> tuple[str, ...]:
        """Give every class of the image.

        Returns:
            ``class_id`` then ``other_classes``; empty when the image has no class.
        """
        return () if self.class_id is None else (self.class_id, *self.other_classes)

    @property
    def labeled(self) -> bool:
        """Tell whether the image has a label in the annotation type.

        Returns:
            True when it has a class or the ``complete`` mark (Complete, or No object when it has no object).
            An image with objects or absent classes that nobody marked complete is in progress, not labeled.
        """
        return self.class_id is not None or self.complete

    @property
    def started(self) -> bool:
        """Tell whether the image holds any work in the annotation type, finished or not.

        Returns:
            True when it is labeled or in progress (it has an object or a class marked absent).
        """
        return self.labeled or self.objects > 0 or bool(self.absent)

    def boxes_of(self, class_id: str) -> int:
        """Count the boxes of one class on the image.

        Args:
            class_id: the class id.

        Returns:
            The number of boxes of that class (0 when none).
        """
        return dict(self.boxes).get(class_id, 0)

    @property
    def in_evaluation(self) -> bool:
        """Tell whether the image is part of the reference evaluation.

        Returns:
            True when it has a reference and no person has labelled it.
        """
        return self.reference is not None and not self.seen


@dataclass
class LabelIndex:
    """The entries of a project, the stamps of their files and the files that could not be read.

    Attributes:
        entries: the readable labels by image id.
        stamps: the stamp of the file of every entry and every damaged file.
        damaged: ids whose file is damaged or has a format this version does not understand.
        unsaved: writes since the cache file was last saved.
        summaries: the values of the whole project already made (``LabelStore._kept``), by name and type, with
            what each was made from; every write empties it (read and put under the lock of the project).
    """

    entries: dict[str, LabelEntry] = field(default_factory=dict)
    stamps: dict[str, Stamp] = field(default_factory=dict)
    damaged: set[str] = field(default_factory=set)
    unsaved: int = 0
    summaries: dict[tuple[str, ...], tuple[object, object]] = field(default_factory=dict)

    def put(self, entry: LabelEntry, stamp: Stamp) -> None:
        """Record a label that was read or written.

        Args:
            entry: its entry.
            stamp: the stamp of its file after the write.
        """
        self.entries[entry.image_id] = entry
        self.stamps[entry.image_id] = stamp
        self.damaged.discard(entry.image_id)
        self.unsaved += 1
        self.summaries.clear()

    def save_due(self) -> bool:
        """Tell whether enough changed since the cache file was saved to save it again.

        Returns:
            True after ``SAVE_EVERY`` writes, or a ``SAVE_SHARE`` of the rows when that is more.
        """
        return self.unsaved >= max(SAVE_EVERY, len(self.stamps) // SAVE_SHARE)

    def drop(self, image_id: str) -> None:
        """Forget a label whose file was removed.

        Args:
            image_id: the image id; an unknown id is ignored.
        """
        self.entries.pop(image_id, None)
        self.stamps.pop(image_id, None)
        self.damaged.discard(image_id)
        self.unsaved += 1
        self.summaries.clear()


def encode_row(entry: LabelEntry | None, stamp: Stamp) -> str:
    """Turn a cache row into one line of text (one line per row keeps a 50,000-row file small).

    Args:
        entry: the entry, or None for a damaged file.
        stamp: the stamp of the file.

    Returns:
        ``mtime|size|rev|class|source|d``, with the class and source empty when absent and ``d`` for damaged
        (every class of an image that has several, ``c001;c003``),
        plus ``|objects`` when the entry has objects, ``|reference|seen`` when it has a reference and
        ``|suggested|level`` when a model suggested a class and ``|boxes|complete|absent`` when the entry
        has boxes, the ``complete`` mark or absent classes (``c001:2;c003:1``, ``1``, ``c002;c004``), then
        ``|rejected`` (``c002;c005``) when a person rejected classes, ``|reference classes`` (``c001;c002``,
        empty when it has no object) when the reference holds objects and ``|held`` (``c001:1``, the
        objects that are not examples) when it has objects, so a row without any is the row the released
        versions write and read.
    """
    if entry is None:
        return SEPARATOR.join((str(stamp[0]), str(stamp[1]), "0", "", "", DAMAGED_FLAG))
    classes = LIST_SEPARATOR.join(entry.class_ids)
    cells = [str(stamp[0]), str(stamp[1]), str(entry.rev), classes, entry.source or "", ""]
    # a reference of objects always writes its last cell, even empty: a row without it is of an older version
    held = bool(entry.boxes)  # always written with objects: a row without it is of an older version
    shaped = entry.reference == BOX_REFERENCE or bool(entry.reference_classes) or held
    rejected = bool(entry.rejected) or shaped
    boxes = bool(entry.boxes or entry.complete or entry.absent) or rejected
    suggestion = entry.suggested is not None or entry.level is not None or boxes
    if entry.objects or entry.reference is not None or suggestion:
        cells.append(str(entry.objects))
    if entry.reference is not None or suggestion:
        cells.extend((entry.reference or "", "1" if entry.seen else ""))
    if suggestion:
        cells.extend((entry.suggested or "", entry.level or ""))
    if boxes:
        cells.extend(
            (encode_counts(entry.boxes), "1" if entry.complete else "", LIST_SEPARATOR.join(entry.absent))
        )
    if rejected:
        cells.append(LIST_SEPARATOR.join(entry.rejected))
    if shaped:
        cells.append(LIST_SEPARATOR.join(entry.reference_classes))
    if held:
        cells.append(encode_counts(entry.held))
    return SEPARATOR.join(cells)


def encode_counts(counts: tuple[tuple[str, int], ...]) -> str:
    """Write a cell of objects per class.

    Args:
        counts: the number of objects per class id.

    Returns:
        ``c001:2;c003:1``, or empty.
    """
    return LIST_SEPARATOR.join(f"{class_id}{COUNT_SEPARATOR}{count}" for class_id, count in counts)


def decode_boxes(text: str) -> tuple[tuple[str, int], ...]:
    """Read the boxes cell of a cache row.

    Args:
        text: ``c001:2;c003:1``, or empty.

    Returns:
        The number of boxes per class id.

    Raises:
        ValueError: if an item has not the expected shape.
    """
    found: list[tuple[str, int]] = []
    for item in text.split(LIST_SEPARATOR) if text else ():
        class_id, count = item.split(COUNT_SEPARATOR)
        found.append((class_id, int(count)))
    return tuple(found)


def decode_row(image_id: str, text: str) -> tuple[LabelEntry | None, Stamp] | None:
    """Read a cache row written by ``encode_row``.

    Args:
        image_id: the key of the row.
        text: the row.

    Returns:
        The entry (None for a damaged file) and the stamp; None for the row of a reference of objects that an
        older version wrote without the classes of the reference, or of objects without the ones that are not
        examples, so the file is read again.

    Raises:
        ValueError: if the row has not the expected shape.
    """
    cells = text.split(SEPARATOR)
    shaped_row = len(cells) >= SHAPED_ROW
    full = len(cells) == FULL_ROW
    if len(cells) == len(ROW_CELLS):
        cells.append("0")
    if len(cells) == len(ROW_CELLS) + 1:
        cells.extend(("", ""))
    if len(cells) == len(ROW_CELLS) + 3:
        cells.extend(("", ""))
    if len(cells) == len(ROW_CELLS) + 5:
        cells.extend(("", "", ""))
    if len(cells) == len(ROW_CELLS) + 8:
        cells.append("")
    if len(cells) == len(ROW_CELLS) + 9:
        cells.append("")
    if len(cells) == SHAPED_ROW:
        cells.append("")
    mtime, size, rev, class_id, source, flag, objects, reference, seen, suggested, level, boxes = cells[:12]
    complete, absent, rejected, shaped, held = cells[12:]
    classes = class_id.split(LIST_SEPARATOR) if class_id else [""]
    stamp = (int(mtime), int(size))
    if flag == DAMAGED_FLAG:
        return None, stamp
    if (reference == BOX_REFERENCE and not shaped_row) or (boxes and not full):
        return None
    entry = LabelEntry(
        image_id,
        int(rev),
        classes[0] or None,
        source or None,
        int(objects),
        reference or None,
        seen == "1",
        suggested or None,
        level or None,
        decode_boxes(boxes),
        complete == "1",
        tuple(absent.split(LIST_SEPARATOR)) if absent else (),
        tuple(rejected.split(LIST_SEPARATOR)) if rejected else (),
        tuple(shaped.split(LIST_SEPARATOR)) if shaped else (),
        tuple(classes[1:]),
        decode_boxes(held),
    )
    return entry, stamp


def load_cache(cache_file: Path) -> dict[str, tuple[LabelEntry | None, Stamp]]:
    """Read the saved index; anything wrong with it just means "no cache".

    Args:
        cache_file: ``labels.index.json``, or ``labels.<type>.index.json`` for another annotation type.

    Returns:
        The rows by image id; empty when the file is missing, damaged or of another version. A row an older
        version wrote without a cell this version needs is left out, so its file is read again, and so is a
        row an older version saved differently (``stale``).
    """
    try:
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        version = data["format_version"]
        if version not in (OLDER_VERSION, NONE_VERSION, INDEX_VERSION):
            return {}
        rows = {key: decode_row(key, text) for key, text in data["rows"].items()}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {}
    return {key: row for key, row in rows.items() if row is not None and not stale(row[0], version)}


def stale(entry: LabelEntry | None, version: int) -> bool:
    """Tell whether a saved row must be read again from its file, as an older version saved it differently.

    Args:
        entry: the entry of the row (None for a damaged file).
        version: the format version of the saved index.

    Returns:
        True for a row with rejected classes of ``OLDER_VERSION``, and for a row marked complete with no class
        and a suggestion saved before ``INDEX_VERSION`` (a "none of these" whose answered suggestion it kept).
    """
    if entry is None:
        return False
    if version == OLDER_VERSION and entry.rejected:
        return True
    guess = entry.suggested is not None or entry.level is not None
    none_with_guess = entry.complete and entry.class_id is None and guess
    return version < INDEX_VERSION and none_with_guess


def save_cache(index: LabelIndex, cache_file: Path) -> None:
    """Save the index so the next start reads only what changed.

    A failure is logged and ignored: the cache is disposable and the labels are already safe on disk.

    Args:
        index: the index.
        cache_file: ``labels.index.json``, or ``labels.<type>.index.json`` for another annotation type.
    """
    rows = {key: encode_row(entry, index.stamps[key]) for key, entry in index.entries.items()}
    for key in index.damaged:
        rows[key] = encode_row(None, index.stamps[key])
    data: JsonObject = {"format_version": INDEX_VERSION, "rows": rows}
    try:
        write_json(cache_file, data)
    except (AppError, OSError) as error:
        LOGGER.warning("could not save the label index %s: %s", cache_file, error)
        return
    index.unsaved = 0


def read_or_none(read_entry: Callable[[Path], LabelEntry], path: Path) -> LabelEntry | None:
    """Read one label file into its entry, or None when it is damaged.

    Args:
        read_entry: reads one label file into its entry; it raises ``AppError`` when the file is damaged.
        path: the label file.

    Returns:
        The entry, or None for a damaged file.
    """
    try:
        return read_entry(path)
    except AppError:
        return None


def scan(
    folder: Path, cache_file: Path, read_entry: Callable[[Path], LabelEntry], is_id: Callable[[str], bool]
) -> tuple[LabelIndex, int]:
    """Build the index of a project from its labels folder, reusing the saved rows of unchanged files.

    The files without a saved row are read by ``READ_THREADS`` threads: the time goes into opening them, not
    into reading their few bytes.

    Args:
        folder: ``labels/`` of the project (may not exist).
        cache_file: ``labels.index.json``, or ``labels.<type>.index.json`` for another annotation type.
        read_entry: reads one label file into its entry; it raises ``AppError`` when the file is damaged.
        is_id: tells whether a file stem is an image id (anything else in the folder is ignored).

    Returns:
        The index and how many label files had to be read (0 when the cache was complete).
    """
    index = LabelIndex()
    cached = load_cache(cache_file)
    if not folder.is_dir():
        return index, 0
    entries: dict[str, LabelEntry | None] = {}
    unread: list[tuple[str, Path]] = []
    with os.scandir(folder) as found:
        for item in found:
            image_id = item.name.removesuffix(LABEL_SUFFIX)
            if image_id == item.name or not is_id(image_id):
                continue
            stamp = file_stamp(item.stat())
            row = cached.get(image_id)
            if row is not None and row[1] == stamp:
                entries[image_id] = row[0]
            else:
                entries[image_id] = None
                unread.append((image_id, Path(item.path)))
            index.stamps[image_id] = stamp
    if unread:
        with ThreadPoolExecutor(READ_THREADS, thread_name_prefix="label-index") as pool:
            read_all = pool.map(partial(read_or_none, read_entry), [path for _, path in unread])
            entries.update(zip([image_id for image_id, _ in unread], read_all, strict=True))
    for image_id, entry in entries.items():
        if entry is None:
            index.damaged.add(image_id)
        else:
            index.entries[image_id] = entry
    return index, len(unread)
