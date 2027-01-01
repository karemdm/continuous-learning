"""The records of the image store: an image, its masks and the reports of an import, with their constants."""

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from continuous_learning.core.storage import JsonObject

FORMAT_VERSION = 1

IMAGES_FILE = "images.json"

STORE_FOLDER = "store"

THUMBS_FOLDER = Path("cache") / "thumbs"

UPLOAD_FOLDER = "tmp"
STAGING_PREFIX = "import-"  # under UPLOAD_FOLDER: a project archive written there before it becomes a project

EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")

MASKS_FOLDER = "masks"  # inside the store; the folders of the originals are hex, so never the same name

ID_LENGTH = 16

ID_PATTERN = re.compile(rf"^[0-9a-f]{{{ID_LENGTH}}}$")

CHUNK = 1024 * 1024  # bytes read at a time, so a huge file is never loaded whole

IN_MEMORY_MAX = 32 * 1024 * 1024  # a copy up to this size is also kept in memory to be decoded from there

BATCH = 32  # new images between two writes of the index (more for a big index, see ``batch_size``)

IMPORT_REASON = "import"

IGNORED_KEPT = 200  # names of ignored files kept for the report; the count always covers all
NAME_MAX = 255

SUFFIX = re.compile(r"^\.[a-z0-9]{1,8}$")


def stored_name_ok(file_id: str, extension: str) -> bool:
    """Tell whether an id and an extension of a record name a file inside the image store.

    Args:
        file_id: the id of an image or mask (16 hex digits).
        extension: the extension of its stored file.

    Returns:
        True when the id has the form of a hash and the extension is a known image extension, so the path
        built from them stays in its store folder.
    """
    return bool(ID_PATTERN.match(file_id)) and extension in EXTENSIONS


def checked_name(file_id: str, extension: str) -> tuple[str, str]:
    """Give back an id and an extension of a record, refusing those that do not name a stored file.

    Args:
        file_id: the id of an image or mask.
        extension: the extension of its stored file.

    Returns:
        The id and the extension.

    Raises:
        ValueError: if ``stored_name_ok`` says no.
    """
    if not stored_name_ok(file_id, extension):
        raise ValueError(f"not a stored file: {file_id!r} {extension!r}")
    return file_id, extension


# Called with the report of an import while the project is still marked busy (the registration in a task).
Finished = Callable[["ImportReport"], None]

# The state of an image, one field (``image_state``) shared by the trash and the curation exclusions: an
# *active* image is listed and used; an *excluded* one stays in the project, hidden from learning and
# measuring (``exclusions.json``); a *trashed* one left the project and waits in its image trash. A trashed
# image keeps its exclusion; only removal for good (``ImageStore.notify_removed``) forgets it.
IMAGE_ACTIVE = "active"
IMAGE_EXCLUDED = "excluded"
IMAGE_TRASHED = "trashed"

# The group of the frames of a video: this and the id of the video. Frames of one video stay on one side of
# whatever decides what teaches and what measures (``data/groups.measure_groups``).
VIDEO_GROUP_PREFIX = "video:"
# A project with too few videos to keep each one whole cuts them into segments, ``video:<id>#<n>``; the frames
# between two segments are a gap, ``<group of one>|<group of the other>``, that neither teaches nor measures
SEGMENT_MARK = "#"
GAP_MARK = "|"

# (project id, removed image ids) after images left a project
RemovalListener = Callable[[str, list[str]], None]

# (freed image ids) after the files of images no project uses were deleted from the store
FreeListener = Callable[[list[str]], object]


def is_video_group(group: str) -> bool:
    """Tell whether a group holds the frames of a video.

    Args:
        group: a group of an image, or a group id of ``data/groups.measure_groups``.

    Returns:
        True for ``video:<id>``.
    """
    return group.startswith(VIDEO_GROUP_PREFIX)


def is_gap_group(group: str) -> bool:
    """Tell whether a group holds the frames of a video left between two of its segments.

    Args:
        group: a group of an image, or a group id of ``data/groups.measure_groups``.

    Returns:
        True for ``<segment>|<segment>``.
    """
    return is_video_group(group) and GAP_MARK in group


def gap_sides(group: str) -> tuple[str, str]:
    """Give the groups of the two segments a gap lies between.

    Args:
        group: a gap (``is_gap_group``).

    Returns:
        The group of the segment before the gap and the one after it.
    """
    before, _, after = group.partition(GAP_MARK)
    return before, after


@dataclass(frozen=True)
class MaskRef:
    """A segmentation mask kept for an image, as listed in the ``masks`` of its entry in ``images.json``.

    Attributes:
        id: first 16 hex digits of the SHA-256 of the mask file.
        ext: extension of the stored file (``.png`` or ``.tiff``).
        source: the full path (or upload name) the mask came from.
    """

    id: str
    ext: str
    source: str

    def to_json(self) -> JsonObject:
        """Turn the reference into its JSON object.

        Returns:
            The JSON object.
        """
        return {"id": self.id, "ext": self.ext, "source": self.source}

    @classmethod
    def from_json(cls, data: JsonObject) -> "MaskRef":
        """Build a reference from its JSON object.

        Args:
            data: the object.

        Returns:
            The reference.

        Raises:
            ValueError: if the id or the extension do not name a file of the store.
        """
        mask_id, extension = checked_name(str(data["id"]), str(data["ext"]))
        return cls(id=mask_id, ext=extension, source=str(data.get("source", "")))


@dataclass(frozen=True)
class VideoFrame:
    """Where an image taken from a video comes from, as the ``video``, ``frame`` and ``time`` of its entry.

    Attributes:
        video: the id of the video (first 16 hex digits of the SHA-256 of its bytes).
        frame: the number of the frame in the video, from 0.
        time: the time of the frame in the video, in seconds.
    """

    video: str
    frame: int
    time: float

    def to_json(self) -> JsonObject:
        """Turn the origin into the fields it adds to the entry of the image.

        Returns:
            ``video``, ``frame`` and ``time``.
        """
        return {"video": self.video, "frame": self.frame, "time": self.time}

    @classmethod
    def from_json(cls, data: JsonObject) -> "VideoFrame | None":
        """Read the origin from the entry of an image.

        Args:
            data: the entry.

        Returns:
            The origin, or None for an image that did not come from a video.
        """
        if "video" not in data:
            return None
        return cls(video=str(data["video"]), frame=int(data["frame"]), time=float(data["time"]))


@dataclass(frozen=True)
class ImageRecord:
    """An image of a project, as written in ``images.json``.

    Attributes:
        id: first 16 hex digits of the SHA-256 of the bytes.
        name: the file name it was first imported with.
        aliases: other file names the same bytes came with, in order of arrival.
        extension: extension of the stored original (the real format: ``.jpg``, ``.png``, ...).
        source: the full path (or upload name) of the first import.
        bytes: size of the file.
        width: width in pixels as displayed (EXIF orientation applied).
        height: height in pixels as displayed.
        added: import time, ISO 8601 UTC.
        group: the folder it was imported from; the images of a group are the candidates for near-duplicates.
        masks: the segmentation masks that came with it, in order of arrival (empty for most images).
        video: the video and the frame it was taken from, or None.
    """

    id: str
    name: str
    aliases: tuple[str, ...]
    extension: str
    source: str
    bytes: int
    width: int
    height: int
    added: str
    group: str
    masks: tuple[MaskRef, ...] = ()
    video: VideoFrame | None = None

    @property
    def folder(self) -> str:
        """Give the folder of the first import, to tell apart files that came with the same name.

        Returns:
            The folder of ``source`` written with ``/`` (the subfolder of a browser upload, or the folder of a
            path), empty for a loose upload.
        """
        return self.source.replace("\\", "/").rpartition("/")[0]

    def to_json(self) -> JsonObject:
        """Turn the record into its entry of ``images.json`` (the id is the key, not a field).

        Returns:
            The JSON object.
        """
        data: JsonObject = {
            "name": self.name,
            "aliases": list(self.aliases),
            "ext": self.extension,
            "source": self.source,
            "bytes": self.bytes,
            "w": self.width,
            "h": self.height,
            "added": self.added,
            "group": self.group,
        }
        if self.masks:
            data["masks"] = [mask.to_json() for mask in self.masks]
        if self.video is not None:
            data.update(self.video.to_json())
        return data

    @classmethod
    def from_json(cls, image_id: str, data: JsonObject) -> "ImageRecord":
        """Build a record from its entry of ``images.json``.

        Args:
            image_id: the key of the entry.
            data: the entry.

        Returns:
            The record.

        Raises:
            ValueError: if the id or the extension do not name a file of the store.
        """
        image_id, extension = checked_name(image_id, str(data["ext"]))
        return cls(
            id=image_id,
            name=str(data["name"]),
            aliases=tuple(str(name) for name in data.get("aliases", [])),
            extension=extension,
            source=str(data.get("source", "")),
            bytes=int(data["bytes"]),
            width=int(data["w"]),
            height=int(data["h"]),
            added=str(data["added"]),
            group=str(data.get("group", "")),
            masks=tuple(MaskRef.from_json(mask) for mask in data.get("masks", [])),
            video=VideoFrame.from_json(data),
        )


def frame_order(frame: int, time: float, image_id: str) -> tuple[int, float, str]:
    """Give the key that puts the frames of a video in order: the frame number, then the time, then the id.

    Args:
        frame: the number of the frame in the video.
        time: its time in the video, in seconds.
        image_id: the id of the image.

    Returns:
        The key to sort the frames of one video by.
    """
    return (frame, time, image_id)


def frames_of(records: Mapping[str, ImageRecord], video: str) -> list[str]:
    """Give the frames of one video in the order of the frames (``frame_order``).

    Args:
        records: the images, by id.
        video: the id of the video.

    Returns:
        The ids of its frames; empty for a video none of the images comes from.
    """
    found = [
        frame_order(record.video.frame, record.video.time, key)
        for key, record in records.items()
        if record.video is not None and record.video.video == video
    ]
    return [key for _frame, _time, key in sorted(found)]


@dataclass(frozen=True)
class Candidate:
    """A file to import.

    Attributes:
        path: where to read the bytes.
        name: the file name to record.
        group: the import folder to record.
        source: what to record as the origin (an upload has no path of its own); empty means ``path``.
        folder: the folder the file had inside an upload (the browser's relative path), used only to pair
            masks with images; empty means ``group``.
        video: the video and the frame a frame taken from a video comes from, or None.
    """

    path: Path
    name: str
    group: str
    source: str = ""
    folder: str = ""
    video: VideoFrame | None = None


@dataclass(frozen=True)
class Collected:
    """The files found for an import.

    Attributes:
        candidates: the files to try, in a stable order.
        ignored: files inside folders that are not images (by extension) and were left alone.
        ignored_names: the names of the first of them (up to ``IGNORED_KEPT``), to list them in the report.
        cancelled: whether the listing stopped because the job was asked to stop (the files are then only
            the ones found so far).
        unreadable: the subfolders that could not be listed (no permission, a path too long), by their path
            inside the folder chosen, with ``/``; their files are not in ``candidates``.
        data_folders: the data folders of the app found inside the folder chosen and left out (their copies
            and thumbnails are not images to import), by their path inside it, with ``/``.
    """

    candidates: list[Candidate]
    ignored: int
    ignored_names: tuple[str, ...] = ()
    cancelled: bool = False
    unreadable: tuple[str, ...] = ()
    data_folders: tuple[str, ...] = ()


@dataclass(frozen=True)
class Spooled:
    """Uploaded files copied to disk, waiting for the import.

    Attributes:
        folder: the temporary folder that holds them, until the import job moves it into its run folder.
        candidates: the files to import.
    """

    folder: Path
    candidates: list[Candidate]


@dataclass(frozen=True)
class Added:
    """An image new to the project.

    Attributes:
        id: the image id.
        name: the file name it came with.
    """

    id: str
    name: str


@dataclass(frozen=True)
class Duplicate:
    """A file whose bytes are already in the project.

    Attributes:
        id: the id of the image it repeats.
        name: the file name it came with.
        alias: True when the name was new and was added to the image as an alias.
        path: where the file was inside the import (folders with ``/``, then the name); empty means ``name``.
    """

    id: str
    name: str
    alias: bool
    path: str = ""


@dataclass(frozen=True)
class Refusal:
    """A file that was not imported.

    Attributes:
        name: the file name.
        code: the reason (``empty_file``, ``unsupported_type``, ``not_an_image``, ``corrupted_image``,
            ``truncated_image``, ``image_too_large`` or ``unreadable_file``); ``error.<code>`` is its text.
        params: values for the text of the code.
    """

    name: str
    code: str
    params: dict[str, str | int] = field(default_factory=dict)


@dataclass
class ImportReport:
    """What an import did.

    Attributes:
        added: new images.
        duplicates: files already in the project (aliases when the name was new).
        restored: files of images the project lists but whose original the store lacked (a project imported
            from an archive made without the images): their original is back in the store.
        refused: files that could not be imported, each with a reason.
        ignored: files of other types found while walking folders.
        ignored_names: the names of the first of them, to list them (the count always covers all).
        unreadable: the subfolders that could not be listed while walking folders (their path inside the
            folder chosen); their files are neither imported nor counted.
        data_folders: the data folders of the app found while walking folders and left out (their path inside
            the folder chosen).
        cancelled: True when the import stopped early because of the cancel check.
        masks: segmentation masks recognised and kept with their images (already kept ones included).
        masks_unsure: files that looked like a mask by name but not by content (or matched several images)
            and were imported as images instead.
        resolved: for each file that ended up as an image of the project (new or duplicate), the image id by
            the position of the file in the list given to ``ingest``; refused files and masks kept with their
            image are not in it.
        task: the task that got the added images, as the registration hook recorded it (``id``, ``name``,
            ``images`` and ``open``); None when there was none.
        taken: the images done, in order, each as the positions of its file and of the masks kept with it (an
            attempt that goes on after a stop leaves them out).
    """

    added: list[Added] = field(default_factory=list)
    duplicates: list[Duplicate] = field(default_factory=list)
    restored: list[Added] = field(default_factory=list)
    refused: list[Refusal] = field(default_factory=list)
    ignored: int = 0
    ignored_names: tuple[str, ...] = ()
    unreadable: tuple[str, ...] = ()
    data_folders: tuple[str, ...] = ()
    cancelled: bool = False
    masks: int = 0
    masks_unsure: int = 0
    resolved: dict[int, str] = field(default_factory=dict)
    task: JsonObject | None = None
    taken: list[tuple[int, ...]] = field(default_factory=list)


@dataclass
class ImportRun:
    """The state of one import.

    Attributes:
        known: every image of the project as the index will be written.
        report: the report being built.
        dirty: files changed since the last write of the index (new images and new aliases).
        root: the folder that holds every file of the import (a file is named by its path inside it); empty
            when there is none (files of several drives).
        saved: called with the report after each write of the index, so a job can keep in step what is safe
            on disk (an import that resumes after the app was killed knows the images it already added).
    """

    known: dict[str, ImageRecord]
    report: ImportReport
    dirty: int = 0
    root: str = ""
    saved: Finished | None = None
