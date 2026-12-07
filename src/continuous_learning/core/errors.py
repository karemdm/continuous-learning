"""Application errors: a stable code plus parameters, translated by the UI.

Every error the user can see has a ``code`` and ``params``; the API returns them as ``{detail, code, params}``
and the texts live in ``i18n/pt.json`` and ``i18n/en.json`` under ``error.<code>``.
"""

import json
import logging
from collections.abc import Sequence
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)

LANGUAGES: tuple[str, ...] = ("pt", "en")
DEFAULT_LANGUAGE = "en"
UNKNOWN_CODE = "unknown"

# Values for the placeholders of a text. A value may also be JSON (a dict or a list) that only the interface
# reads, like the current label inside ``label_conflict``; the texts use plain values only.
Params = dict[str, Any]

# Values that may hold a path of the file system or the text of a failure (an exception, the last lines of a
# worker): they go to the log only, never to a response, a job or a text of the interface.
PRIVATE_PARAMS: frozenset[str] = frozenset({"path", "parent", "stderr", "message"})
# Codes whose ``reason`` is the text of a failure, so private too (elsewhere it is a word like ``import``).
PRIVATE_REASON_CODES: frozenset[str] = frozenset(
    {
        "ml_python_unavailable",
        "weights_download_failed",
        "example_download_failed",
        "extra_install_failed",
        "extra_install_offline",
        "extra_install_git_missing",
        "extra_install_timeout",
    }
)


def private_keys(code: str, params: Params) -> list[str]:
    """Name the values of an error that must not reach the interface.

    Args:
        code: the error code.
        params: the values of the error.

    Returns:
        The names in ``params`` that are private for the code, in the order of ``params``.
    """
    return [
        name
        for name in params
        if name in PRIVATE_PARAMS or (name == "reason" and code in PRIVATE_REASON_CODES)
    ]


def public_params(code: str, params: Params) -> Params:
    """Drop the private values of an error (paths and failure texts).

    Args:
        code: the error code.
        params: the values of the error.

    Returns:
        A copy of ``params`` without the names ``private_keys`` gives.
    """
    hidden = set(private_keys(code, params))
    return {name: value for name, value in params.items() if name not in hidden}


class _SafeParams(dict[str, Any]):
    """Keeps an unknown ``{placeholder}`` as written instead of failing."""

    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


@lru_cache(maxsize=len(LANGUAGES))
def _texts(lang: str) -> dict[str, str]:
    """Read the texts of one language from the package data.

    Args:
        lang: a language in ``LANGUAGES``.

    Returns:
        The map of text key to text.
    """
    raw = (
        resources.files("continuous_learning")
        .joinpath("i18n")
        .joinpath(f"{lang}.json")
        .read_text(encoding="utf-8")
    )
    texts: dict[str, str] = json.loads(raw)
    return texts


def texts(lang: str) -> dict[str, str]:
    """Give all the texts of the interface in one language (errors, areas and screens).

    Args:
        lang: ``pt`` or ``en``; any other value falls back to the default language.

    Returns:
        A copy of the map of text key to text.
    """
    return dict(_texts(lang if lang in LANGUAGES else DEFAULT_LANGUAGE))


def _reason_text(texts: dict[str, str], reason: str) -> str:
    """Translate why a project is busy (``import``, ``export``), keeping any reason without a text as it is.

    Args:
        texts: the texts of one language.
        reason: the reasons joined by a comma, as ``Projects.busy_reason`` gives them.

    Returns:
        The reasons in words (``ui.reason.<name>`` texts), joined by a comma.
    """
    return ", ".join(texts.get(f"ui.reason.{part}", part) for part in reason.split(", "))


def message(code: str, params: Params | None = None, lang: str = DEFAULT_LANGUAGE) -> str:
    """Translate an error code.

    Args:
        code: the error code.
        params: values for the ``{param}`` placeholders of the text.
        lang: ``pt`` or ``en``; any other value falls back to the default language.

    Returns:
        The text; an unregistered code gives the generic text of the code ``unknown``.
    """
    texts = _texts(lang if lang in LANGUAGES else DEFAULT_LANGUAGE)
    values = _SafeParams(params or {})
    if isinstance(values.get("reason"), str):
        values["reason"] = _reason_text(texts, values["reason"])
    template = texts.get(f"error.{code}")
    if template is None:
        template = texts[f"error.{UNKNOWN_CODE}"]
        values["code"] = code
    return template.format_map(values)


class AppError(Exception):
    """Base of the errors shown to the user.

    Attributes:
        code: the stable error code.
        params: the values the text of the code needs.
    """

    def __init__(self, code: str, params: Params | None = None) -> None:
        self.code = code
        self.params: Params = dict(params or {})
        hidden = private_keys(code, self.params)
        if hidden:
            LOGGER.warning("%s: %s", code, "; ".join(f"{name}={self.params[name]}" for name in hidden))
        super().__init__(message(code, self.params))

    @property
    def public_params(self) -> Params:
        """The values of this error that may be shown: ``params`` without paths and failure texts."""
        return public_params(self.code, self.params)

    def translate(self, lang: str = DEFAULT_LANGUAGE) -> str:
        """Translate this error.

        Args:
            lang: ``pt`` or ``en``.

        Returns:
            The text of the error in that language.
        """
        return message(self.code, self.params, lang)


class DamagedFile(AppError):
    """A file is unreadable or is not valid JSON of the expected shape."""

    def __init__(self, path: Path) -> None:
        super().__init__("damaged_file", {"path": str(path)})


class UnsupportedFormatVersion(AppError):
    """A file was written by a newer version, or no migration reaches the current one."""

    def __init__(self, path: Path, found: int, supported: int) -> None:
        super().__init__(
            "unsupported_format_version", {"path": str(path), "found": found, "supported": supported}
        )


class WriteFailed(AppError):
    """A file stayed locked by another program through every retry."""

    def __init__(self, path: Path) -> None:
        super().__init__("write_failed", {"path": str(path)})


class DiskFull(AppError):
    """There is no space left on the disk."""

    def __init__(self, path: Path) -> None:
        super().__init__("disk_full", {"path": str(path)})


class InvalidPort(AppError):
    """The configured port is not a valid port number."""

    def __init__(self, value: str) -> None:
        super().__init__("invalid_port", {"value": value})


class InvalidLanguage(AppError):
    """The configured language is not supported."""

    def __init__(self, value: str) -> None:
        super().__init__("invalid_language", {"value": value, "allowed": ", ".join(LANGUAGES)})


class InvalidWorkspace(AppError):
    """The configured workspace path is not a valid folder path."""

    def __init__(self, value: str) -> None:
        super().__init__("invalid_workspace", {"value": value})


class WorkspaceInUse(AppError):
    """Another running instance holds the lock of the workspace."""

    def __init__(self, path: Path, pid: int, host: str) -> None:
        super().__init__("workspace_in_use", {"path": str(path), "pid": pid, "host": host})


class ProjectNotFound(AppError):
    """There is no project with the id."""

    def __init__(self, project_id: str) -> None:
        super().__init__("project_not_found", {"project": project_id})


class ProjectBusy(AppError):
    """The project is used by a running job, so the operation is refused."""

    def __init__(self, project: str, reason: str, project_id: str = "") -> None:
        super().__init__("project_busy", {"project": project, "reason": reason, "project_id": project_id})


class CacheBusy(AppError):
    """A job is queued or running, so the caches are not cleared (a job may be reading them)."""

    def __init__(self, reason: str) -> None:
        super().__init__("cache_busy", {"reason": reason})


class CacheNotClearable(AppError):
    """A cache folder is a link or lies outside the home of the application, so nothing is deleted."""

    def __init__(self, kind: str) -> None:
        super().__init__("cache_not_clearable", {"kind": kind})


class ImportInProgress(AppError):
    """An import into the project is already queued or running: a project takes one import at a time."""

    def __init__(self, project: str, project_id: str = "") -> None:
        super().__init__("import_in_progress", {"project": project, "project_id": project_id})


class TypeNotAvailable(AppError):
    """The annotation type is not implemented yet."""

    def __init__(self, annotation_type: str, available: str) -> None:
        super().__init__("type_not_available", {"type": annotation_type, "available": available})


class TypeNotFound(AppError):
    """The project does not have the annotation type (it may have been removed)."""

    def __init__(self, annotation_type: str) -> None:
        super().__init__("type_not_found", {"type": annotation_type})


class TypeExists(AppError):
    """The project already has the annotation type (a project has at most one of each)."""

    def __init__(self, annotation_type: str) -> None:
        super().__init__("type_exists", {"type": annotation_type})


class TypeRequired(AppError):
    """A new project needs at least one annotation type."""

    def __init__(self) -> None:
        super().__init__("type_required")


class LastType(AppError):
    """The annotation type is the only one of the project, and a project keeps at least one."""

    def __init__(self, annotation_type: str) -> None:
        super().__init__("type_last", {"type": annotation_type})


class TypeHasLabels(AppError):
    """The annotation type has labels; removing it deletes them, so the request confirms with their number."""

    def __init__(self, annotation_type: str, count: int) -> None:
        super().__init__("type_has_labels", {"type": annotation_type, "count": count})


class NameEmpty(AppError):
    """A name is empty after trimming."""

    def __init__(self) -> None:
        super().__init__("name_empty")


class NameTooLong(AppError):
    """A name or description is longer than allowed."""

    def __init__(self, length: int, maximum: int) -> None:
        super().__init__("name_too_long", {"length": length, "max": maximum})


class InvalidName(AppError):
    """A name has a character that cannot be part of a name, or is only dots."""

    def __init__(self, found: str) -> None:
        super().__init__("name_invalid", {"found": found})


class NameTaken(AppError):
    """Another project (or class of the project) already has the name."""

    def __init__(self, name: str) -> None:
        super().__init__("name_taken", {"name": name})


class ClassNotFound(AppError):
    """The project has no class with the id."""

    def __init__(self, project_id: str, class_id: str) -> None:
        super().__init__("class_not_found", {"project": project_id, "class": class_id})


class ClassInUse(AppError):
    """The class has labels, so it cannot be deleted."""

    def __init__(self, name: str, count: int) -> None:
        super().__init__("class_in_use", {"name": name, "count": count})


class ClassReserved(AppError):
    """The class is reserved (Normal of the anomaly type): it cannot be renamed, deleted or moved."""

    def __init__(self, name: str) -> None:
        super().__init__("class_reserved", {"name": name})


class LabelConflict(AppError):
    """A label was changed by someone else since the client read it (its ``rev`` is not the current one)."""

    def __init__(self, image_id: str, expected: int, current: Params) -> None:
        super().__init__(
            "label_conflict",
            {"image": image_id, "rev": expected, "current_rev": current.get("rev", 0), "current": current},
        )


class LabelProtected(AppError):
    """A bulk acceptance of model guesses may not replace a label that a person made or reviewed."""

    def __init__(self, image_id: str, source: str) -> None:
        super().__init__("label_protected", {"image": image_id, "source": source})


class NoReference(AppError):
    """An image has no reference label to use as an example (or a person already labelled it)."""

    def __init__(self, image_id: str) -> None:
        super().__init__("no_reference", {"image": image_id})


class NotReservable(AppError):
    """An image cannot be kept to measure: it has no label of the person, or it already has a reference."""

    def __init__(self, image_id: str) -> None:
        super().__init__("not_reservable", {"image": image_id})


class InvalidProvenance(AppError):
    """The provenance of a label is not one that can be stored as a label."""

    def __init__(self, value: str, allowed: str) -> None:
        super().__init__("invalid_provenance", {"value": value, "allowed": allowed})


class BoxInvalid(AppError):
    """A box of a label does not have the expected shape (four finite numbers, a unique id)."""

    def __init__(self, index: int) -> None:
        super().__init__("box_invalid", {"index": index})


class BoxDegenerate(AppError):
    """A box of a label has no area (a side of zero, negative or under one pixel of the image)."""

    def __init__(self, index: int) -> None:
        super().__init__("box_degenerate", {"index": index})


class BoxOutside(AppError):
    """A box of a label lies entirely outside the image (clamping it to the image leaves nothing)."""

    def __init__(self, index: int) -> None:
        super().__init__("box_outside", {"index": index})


class AbsentHasBoxes(AppError):
    """A class marked "not here" on an image has boxes on that image."""

    def __init__(self, class_id: str) -> None:
        super().__init__("absent_has_boxes", {"class": class_id})


class ShapeInvalid(AppError):
    """A polygon or mask of a label does not have the expected shape (pairs of numbers, a kind, one id)."""

    def __init__(self, index: int) -> None:
        super().__init__("shape_invalid", {"index": index})


class ShapeDegenerate(AppError):
    """A polygon or mask of a label has no area (under three vertices or one pixel, an empty mask)."""

    def __init__(self, index: int) -> None:
        super().__init__("shape_degenerate", {"index": index})


class MaskInvalid(AppError):
    """A mask sent for a label is not a PNG or run-length of the size of the image."""

    def __init__(self, index: int) -> None:
        super().__init__("mask_invalid", {"index": index})


class MaskTooLarge(AppError):
    """A PNG sent for one mask is larger than the server takes."""

    def __init__(self, index: int) -> None:
        super().__init__("mask_too_large", {"index": index})


class AbsentHasShapes(AppError):
    """A class marked "not here" on an image has polygons or masks on that image."""

    def __init__(self, class_id: str) -> None:
        super().__init__("absent_has_shapes", {"class": class_id})


class InvalidColor(AppError):
    """A colour is not a ``#rrggbb`` hex value."""

    def __init__(self, value: str) -> None:
        super().__init__("invalid_color", {"value": value})


class InvalidClassOrder(AppError):
    """A new class order does not list every class of the project exactly once."""

    def __init__(self, project_id: str) -> None:
        super().__init__("invalid_class_order", {"project": project_id})


class HostNotAllowed(AppError):
    """The ``Host`` header of a request is not this server (a defence against DNS rebinding)."""

    def __init__(self, host: str) -> None:
        super().__init__("host_not_allowed", {"host": host})


class OriginNotAllowed(AppError):
    """A request that changes data comes from a page of another site."""

    def __init__(self, origin: str) -> None:
        super().__init__("origin_not_allowed", {"origin": origin})


class InvalidRequest(AppError):
    """The body, query or path of a request does not have the expected shape."""

    def __init__(self, fields: str) -> None:
        super().__init__("invalid_request", {"fields": fields})


class ImageRefused(AppError):
    """A file of an import was refused; ``code`` says why (it is also the reason in the import report)."""

    def __init__(self, code: str, params: Params | None = None) -> None:
        if code not in IMAGE_REFUSAL_CODES:
            raise ValueError(f"{code} is not an image refusal code")
        super().__init__(code, params)


class ImageNotFound(AppError):
    """No project has an image with the id."""

    def __init__(self, image_id: str) -> None:
        super().__init__("image_not_found", {"image": image_id})


class FolderNotFound(AppError):
    """The folder to import does not exist or is not a folder."""

    def __init__(self, path: str) -> None:
        super().__init__("folder_not_found", {"path": path})


class FolderNotReadable(AppError):
    """The folder to import exists but this program may not read it."""

    def __init__(self, path: str) -> None:
        super().__init__("folder_not_readable", {"path": path})


class FolderIsSystem(AppError):
    """The folder chosen is a system folder (or in one): a warning the person can confirm."""

    def __init__(self, path: str) -> None:
        super().__init__("folder_is_system", {"path": path})


class FolderIsDriveRoot(AppError):
    """The folder chosen is the root of a drive: a warning the person can confirm."""

    def __init__(self, path: str) -> None:
        super().__init__("folder_is_drive_root", {"path": path})


class FileNotFound(AppError):
    """The file to import (a CSV) does not exist or is not a file."""

    def __init__(self, path: str) -> None:
        super().__init__("file_not_found", {"path": path})


class FileNotReadable(AppError):
    """The file to import exists but this program may not read it."""

    def __init__(self, path: str) -> None:
        super().__init__("file_not_readable", {"path": path})


class TableNotReadable(AppError):
    """The CSV is empty, has no header or is not text this program can read."""

    def __init__(self, path: str) -> None:
        super().__init__("table_not_readable", {"path": path})


class BoxFileNotReadable(AppError):
    """A file of boxes (COCO JSON, CVAT XML, a YOLO label) is too large, is not text or has not the format."""

    def __init__(self, path: str) -> None:
        super().__init__("box_file_not_readable", {"path": path})


class BoxFileUnsafe(AppError):
    """A CVAT XML declares a DOCTYPE or an entity, which is refused (entities could exhaust the memory)."""

    def __init__(self, path: str) -> None:
        super().__init__("box_file_unsafe", {"path": path})


class BoxFileUnsupported(AppError):
    """The file is not a kind of file of boxes this program reads (for example a CVAT video export)."""

    def __init__(self, path: str) -> None:
        super().__init__("box_file_unsupported", {"path": path})


class BoxFormatUnknown(AppError):
    """The format of a source of boxes was not named and cannot be told from its path."""

    def __init__(self, path: str) -> None:
        super().__init__("box_format_unknown", {"path": path})


class ColumnMissing(AppError):
    """A column chosen for the import is not in the CSV header."""

    def __init__(self, column: str, columns: Sequence[str] = ()) -> None:
        super().__init__("column_missing", {"column": column, "columns": ", ".join(columns)})


class TooFewColumns(AppError):
    """The CSV has fewer than the two columns an import needs (the file and the class)."""

    def __init__(self, columns: Sequence[str]) -> None:
        super().__init__("csv_too_few_columns", {"columns": ", ".join(columns), "count": len(columns)})


class ExportFolderNotEmpty(AppError):
    """The folder chosen for an export already has files: an export never overwrites anything."""

    def __init__(self, path: str) -> None:
        super().__init__("export_folder_not_empty", {"path": path})


class ExportFolderNotWritable(AppError):
    """This program is not allowed to write in the folder chosen for an export (permissions)."""

    def __init__(self, path: str) -> None:
        super().__init__("export_folder_not_writable", {"path": path})


class ExportParentNotFound(AppError):
    """The folder chosen for an export is new, but the folder above it does not exist."""

    def __init__(self, path: str, parent: str) -> None:
        super().__init__("export_parent_not_found", {"path": path, "parent": parent})


class ExportFolderInsideWorkspace(AppError):
    """The folder chosen for an export is inside the workspace of the app."""

    def __init__(self, path: str) -> None:
        super().__init__("export_folder_inside_workspace", {"path": path})


class NothingToExport(AppError):
    """No image of the project matches what was asked to export."""

    def __init__(self) -> None:
        super().__init__("nothing_to_export")


class ExportOutputFormat(AppError):
    """A format of polygons and masks that does not write the output asked for."""

    def __init__(self, export_format: str, output: str) -> None:
        super().__init__("export_output_format", {"format": export_format, "output": output})


class JobNotFound(AppError):
    """There is no job with the id (it may have left the history of finished jobs)."""

    def __init__(self, job_id: str) -> None:
        super().__init__("job_not_found", {"job": job_id})


class JobFinished(AppError):
    """The job already finished, so it cannot be cancelled."""

    def __init__(self, job_id: str, state: str) -> None:
        super().__init__("job_finished", {"job": job_id, "state": state})


class TaskNotFound(AppError):
    """The project has no task with this id (it may have been deleted)."""

    def __init__(self, task_id: int) -> None:
        super().__init__("task_not_found", {"task": task_id})


class TaskJobNotFound(AppError):
    """The task has no job with this number (jobs are numbered from 1 up to their count)."""

    def __init__(self, task_id: int, job: int, jobs: int) -> None:
        super().__init__("task_job_not_found", {"task": task_id, "job": job, "jobs": jobs})


class TaskNameEmpty(AppError):
    """A task name is empty after trimming."""

    def __init__(self) -> None:
        super().__init__("task_name_empty")


class TaskNameTooLong(AppError):
    """A task name has more characters than allowed."""

    def __init__(self, length: int, maximum: int) -> None:
        super().__init__("task_name_too_long", {"length": length, "max": maximum})


class TaskNameTaken(AppError):
    """Another task of the project already has the name."""

    def __init__(self, name: str) -> None:
        super().__init__("task_name_taken", {"name": name})


class JobSizeInvalid(AppError):
    """The images per job is not a whole number from 1 to the maximum."""

    def __init__(self, maximum: int) -> None:
        super().__init__("job_size_invalid", {"max": maximum})


class TaskClosed(AppError):
    """Images cannot be added to a task that is closed, and a closed task cannot be reopened."""

    def __init__(self, task_id: int) -> None:
        super().__init__("task_closed", {"task": task_id})


class TaskNotEmptyConfirm(AppError):
    """Deleting a task deletes its images: the request must confirm the number of images."""

    def __init__(self, task_id: int, images: int) -> None:
        super().__init__("task_not_empty_confirm", {"task": task_id, "images": images})


class JobNotEmptyConfirm(AppError):
    """Deleting a job deletes its images: the request must confirm the number of images."""

    def __init__(self, task_id: int, job: int, images: int) -> None:
        super().__init__("job_not_empty_confirm", {"task": task_id, "job": job, "images": images})


class WorkerCrashed(AppError):
    """A worker process ended without its final line; ``stderr`` holds its last lines, secrets masked."""

    def __init__(self, exit_code: int | None, stderr: str) -> None:
        super().__init__(
            "worker_crashed", {"exit_code": "?" if exit_code is None else exit_code, "stderr": stderr}
        )


class SamNotPrepared(AppError):
    """Click-to-segment was asked for masks on an image whose embedding is not computed yet."""

    def __init__(self, image_id: str) -> None:
        super().__init__("sam_not_prepared", {"image": image_id})


class SamDecodeFailed(AppError):
    """The warm worker of click-to-segment could not turn the prompt into masks (``reason`` says why)."""

    def __init__(self, reason: str) -> None:
        super().__init__("sam_decode_failed", {"reason": reason})


class WorkerTimeout(AppError):
    """A worker wrote nothing for longer than the watchdog allows, so its process tree was stopped."""

    def __init__(self, seconds: float) -> None:
        super().__init__("worker_timeout", {"seconds": round(seconds)})


class WorkerStalled(AppError):
    """A worker sent only heartbeats for longer than the watchdog allows: stuck, so it was stopped."""

    def __init__(self, seconds: float) -> None:
        super().__init__("worker_stalled", {"seconds": round(seconds)})


class WorkerProtocol(AppError):
    """A worker wrote a line that does not follow the protocol, so it was stopped."""

    def __init__(self, reason: str) -> None:
        super().__init__("worker_protocol", {"reason": reason})


class WorkerProtocolMismatch(AppError):
    """The worker speaks another version of the protocol than the server (an outdated install)."""

    def __init__(self, found: object, supported: int) -> None:
        super().__init__("worker_protocol_mismatch", {"found": str(found), "supported": supported})


class WorkerError(AppError):
    """The worker reported a failure of the family that has no code of its own."""

    def __init__(self, error: str, detail: str) -> None:
        super().__init__("worker_error", {"error": error, "message": detail})


class DeviceUnavailable(AppError):
    """The device asked for does not exist (or the ML Python cannot use it)."""

    def __init__(self, device: str) -> None:
        super().__init__("device_unavailable", {"device": device})


class MlPythonUnavailable(AppError):
    """The ML Python cannot be started or did not answer the device probe."""

    def __init__(self, path: str, reason: str) -> None:
        super().__init__("ml_python_unavailable", {"path": path, "reason": reason})


class FamilyNotFound(AppError):
    """There is no model family with the id (or its manifest is damaged)."""

    def __init__(self, family: str) -> None:
        super().__init__("family_not_found", {"family": family})


class FamilyNotInstalled(AppError):
    """The ML Python lacks packages the family needs; ``extra`` is what to install."""

    def __init__(self, family: str, extra: str, missing: Sequence[str]) -> None:
        super().__init__(
            "family_not_installed", {"family": family, "extra": extra, "missing": ", ".join(missing)}
        )


class FamilyDeviceNotSupported(AppError):
    """The family does not run on the device asked for (``no`` in its manifest)."""

    def __init__(self, family: str, device: str) -> None:
        super().__init__("family_device_not_supported", {"family": family, "device": device})


class FamilyRequiresGpu(AppError):
    """The family runs only on a GPU and no GPU can be used."""

    def __init__(self, family: str) -> None:
        super().__init__("family_requires_gpu", {"family": family})


class FamilyLicenceGate(AppError):
    """The family's licence must be accepted before it is used."""

    def __init__(self, family: str) -> None:
        super().__init__("family_licence_gate", {"family": family})


class FamilyParamsInvalid(AppError):
    """A parameter given for a family is unknown or outside what its schema allows."""

    def __init__(self, family: str, name: str) -> None:
        super().__init__("family_params_invalid", {"family": family, "field": name})


class ComponentNotFound(AppError):
    """There is no shared network (component) with the id or the variant (or its file is damaged)."""

    def __init__(self, component: str) -> None:
        super().__init__("component_not_found", {"component": component})


class ComponentNotInstalled(AppError):
    """The ML Python lacks packages a component needs; ``extra`` is what to install."""

    def __init__(self, component: str, extra: str, missing: Sequence[str]) -> None:
        super().__init__(
            "component_not_installed",
            {"component": component, "extra": extra, "missing": ", ".join(missing)},
        )


class WeightsConsentRequired(AppError):
    """The weights of a component are not downloaded and downloading them needs the person's consent."""

    def __init__(self, component: str, variant: str, size: int, licence: str) -> None:
        super().__init__(
            "weights_consent_required",
            {
                "component": component,
                "variant": variant,
                "bytes": size,
                "mb": round(size / 1_000_000),
                "licence": licence,
            },
        )


class NotEnoughExamples(AppError):
    """There are too few examples to learn from: at least two classes need two examples each."""

    def __init__(self, classes: int, minimum: int, per_class: int) -> None:
        super().__init__(
            "not_enough_examples", {"classes": classes, "minimum": minimum, "per_class": per_class}
        )


class DetectionVersionMissing(AppError):
    """A family that derives its masks from the boxes of a detection version has none to read."""

    def __init__(self) -> None:
        super().__init__("detection_version_missing", {})


class DetectionClassesMissing(AppError):
    """No class of the segmentation type has a class of the same name in the current detection version."""

    def __init__(self, version: int) -> None:
        super().__init__("detection_classes_missing", {"version": version})


class NotEnoughNormal(AppError):
    """The anomaly type has too few images labelled Normal to learn what Normal looks like."""

    def __init__(self, normal: int, minimum: int) -> None:
        super().__init__("not_enough_normal", {"normal": normal, "minimum": minimum})


class NoAnomalyMap(AppError):
    """An image has no score map to show: ``reason`` is ``kept_to_measure``, ``no_version`` or ``no_map``."""

    def __init__(self, image_id: str, reason: str) -> None:
        super().__init__("no_anomaly_map", {"image": image_id, "reason": reason})


class NoMeasureOverlay(AppError):
    """An image has no overlay of the measure to show: ``reason`` says why (``no_regions``, ``no_map``...)."""

    def __init__(self, image_id: str, reason: str) -> None:
        super().__init__("no_measure_overlay", {"image": image_id, "reason": reason})


class NoSuggestion(AppError):
    """An image has no suggestion to accept (none, "Don't know", or a person already labelled it)."""

    def __init__(self, image_id: str) -> None:
        super().__init__("no_suggestion", {"image": image_id})


class SuggestionChanged(AppError):
    """The suggestion a person answered was replaced by a newer version since the screen showed it."""

    def __init__(self, image_id: str, model: int | None, run: str | None, current: Params | None) -> None:
        super().__init__(
            "suggestion_changed", {"image": image_id, "model": model, "run": run, "suggestion": current}
        )


class NothingToUndo(AppError):
    """The last write of an image is not a review of a suggestion, so there is no review to take back."""

    def __init__(self, image_id: str) -> None:
        super().__init__("nothing_to_undo", {"image": image_id})


class FamilyNotTrainable(AppError):
    """The family asked to train does not train (its approach is not ``finetune``)."""

    def __init__(self, family: str) -> None:
        super().__init__("family_not_trainable", {"family": family})


class DerivedSourceMissing(AppError):
    """A family that derives boxes has no region model to derive them from."""

    def __init__(self, reason: str) -> None:
        super().__init__("derived_source_missing", {"reason": reason})


class FamilyNotMemory(AppError):
    """The family asked to learn from examples does not (it is not a ``memory`` classification family)."""

    def __init__(self, family: str) -> None:
        super().__init__("family_not_memory", {"family": family})


class RunNotFound(AppError):
    """No run of the annotation type has this job."""

    def __init__(self, job: str) -> None:
        super().__init__("run_not_found", {"job": job})


class ModelNotFound(AppError):
    """No model version has this number in the annotation type."""

    def __init__(self, model: int) -> None:
        super().__init__("model_not_found", {"model": model})


class ModelNotCurrent(AppError):
    """Only the current version writes suggestions, and this one is not it."""

    def __init__(self, model: int, current: int | None) -> None:
        super().__init__("model_not_current", {"model": model, "current": current})


class ModelIsCurrent(AppError):
    """The current version cannot be deleted: another one must be made current first."""

    def __init__(self, model: int) -> None:
        super().__init__("model_is_current", {"model": model})


class ModelInUse(AppError):
    """A job of the queue uses the version (a prediction, an export or the writing of its suggestions)."""

    def __init__(self, model: int, reason: str) -> None:
        super().__init__("model_in_use", {"model": model, "reason": reason})


class ModelNotPredictable(AppError):
    """A version of the memory family is not run again: learning again refreshes its suggestions."""

    def __init__(self, model: int) -> None:
        super().__init__("model_not_predictable", {"model": model})


class ModelNotExportable(AppError):
    """A memory version learned before its head was kept with it: learning again makes one that exports."""

    def __init__(self, model: int) -> None:
        super().__init__("model_not_exportable", {"model": model})


class AnomalyNotExportable(AppError):
    """The anomaly type keeps a bank of Normal patches, not a model with a head: it has no ONNX export."""

    def __init__(self, model: int) -> None:
        super().__init__("anomaly_not_exportable", {"model": model})


class ModelsNotComparable(AppError):
    """Two versions cannot be compared (no answers kept, another type, no common reference image)."""

    def __init__(self, a: int, b: int, reason: str) -> None:
        super().__init__("models_not_comparable", {"a": a, "b": b, "reason": reason})


class ErrorsNotAvailable(AppError):
    """The errors of a version cannot be shown: it was made before its answers were kept."""

    def __init__(self, number: int) -> None:
        super().__init__("errors_not_available", {"model": number})


class ExportNotInstalled(AppError):
    """The ML Python lacks what an ONNX export needs.

    Args:
        extra: the optional dependency group that installs it (``onnx``).
        missing: the packages that are missing.
    """

    def __init__(self, extra: str, missing: Sequence[str]) -> None:
        super().__init__("export_not_installed", {"extra": extra, "missing": ", ".join(missing)})


class InstallConsentRequired(AppError):
    """Installing the packages of an extra needs the person's consent.

    Args:
        extra: the extra to install (``sam``).
        licence: the licence of the family that needs it.
    """

    def __init__(self, extra: str, licence: str) -> None:
        super().__init__("install_consent_required", {"extra": extra, "licence": licence})


class ExtraInstallUnavailable(AppError):
    """The application cannot install the extra itself; the person runs the command in the ML environment."""

    def __init__(self, extra: str) -> None:
        super().__init__("extra_install_unavailable", {"extra": extra})


class ExtraInstallFailed(AppError):
    """Installing the extra failed; ``reason`` stays in the log (it can hold paths).

    ``cause`` is the general kind of the failure when known (``offline``, ``git_missing``, ``timeout``); it
    picks the code, so the text can say it without any detail. Empty is the generic failure.
    """

    def __init__(self, extra: str, reason: str, cause: str = "") -> None:
        code = f"extra_install_{cause}" if cause else "extra_install_failed"
        super().__init__(code, {"extra": extra, "reason": reason})


class MlEnvBusy(AppError):
    """The ML environment cannot change while a machine-learning job is waiting or running."""

    def __init__(self) -> None:
        super().__init__("ml_env_busy")


class MlEnvCreateFailed(AppError):
    """The ML environment of the application could not be made; the detail stays in the log."""

    def __init__(self) -> None:
        super().__init__("ml_env_create_failed")


class MlEnvExternal(AppError):
    """The ML Python is an environment the application does not manage and cannot install packages in."""

    def __init__(self) -> None:
        super().__init__("ml_env_external")


class UninstallConsentRequired(AppError):
    """Removing an extra, or rebuilding or deleting the ML environment, needs the person's consent.

    Args:
        extra: the extra to remove; empty for the environment.
        versions: how many versions of the projects use a family of the extra.
        current: how many of them are the current version of their type.
        projects: the names of the projects those versions belong to.
    """

    def __init__(self, extra: str, versions: int = 0, current: int = 0, projects: Sequence[str] = ()) -> None:
        super().__init__(
            "uninstall_consent_required",
            {"extra": extra, "versions": versions, "current": current, "projects": list(projects)},
        )


class ExtraInUse(AppError):
    """The current version of a type uses a family of the extra; removing it needs a reinforced consent.

    Args:
        extra: the extra to remove.
        versions: how many versions use a family of the extra.
        current: how many of them are the current version of their type.
        projects: the names of the projects those versions belong to.
    """

    def __init__(self, extra: str, versions: int, current: int, projects: Sequence[str]) -> None:
        super().__init__(
            "extra_in_use",
            {"extra": extra, "versions": versions, "current": current, "projects": list(projects)},
        )


class ExtraUninstallFailed(AppError):
    """Removing the packages of an extra failed; the detail stays in the log."""

    def __init__(self, extra: str) -> None:
        super().__init__("extra_uninstall_failed", {"extra": extra})


class WeightsDownloadFailed(AppError):
    """The weights could not be downloaded (no network, server error); nothing was kept."""

    def __init__(self, component: str, reason: str) -> None:
        super().__init__("weights_download_failed", {"component": component, "reason": reason})


class WeightsChecksumMismatch(AppError):
    """The downloaded weights are not the pinned file (size or SHA-256 differ); they were deleted."""

    def __init__(self, component: str, expected: str, found: str) -> None:
        super().__init__(
            "weights_checksum_mismatch", {"component": component, "expected": expected, "found": found}
        )


class ExampleNotFound(AppError):
    """There is no example project with the id."""

    def __init__(self, example: str) -> None:
        super().__init__("example_not_found", {"example": example})


class ExampleConsentRequired(AppError):
    """The example project is not downloaded and downloading it needs the person's consent."""

    def __init__(self, example: str, licence: str, source: str) -> None:
        super().__init__(
            "example_consent_required", {"example": example, "licence": licence, "source": source}
        )


class ExampleNotDownloaded(AppError):
    """A project cannot be made from an example whose images were not downloaded yet."""

    def __init__(self, example: str) -> None:
        super().__init__("example_not_downloaded", {"example": example})


class ExampleDownloadFailed(AppError):
    """The example could not be downloaded (no network, server error); nothing was kept."""

    def __init__(self, example: str, reason: str) -> None:
        super().__init__("example_download_failed", {"example": example, "reason": reason})


class ExampleInvalid(AppError):
    """The downloaded file is not the pinned one or does not hold what the catalogue says; it was deleted."""

    def __init__(self, example: str) -> None:
        super().__init__("example_invalid", {"example": example})


# Why a file of an import is refused (they appear in the import report, not as an HTTP failure).
IMAGE_REFUSAL_CODES: frozenset[str] = frozenset(
    {
        "empty_file",
        "unsupported_type",
        "not_an_image",
        "corrupted_image",
        "truncated_image",
        "image_too_large",
        "unreadable_file",
    }
)

# Codes of the ML plumbing (workers, devices, families). A worker may report any of them in an ``error`` line.
ML_ERROR_CODES: frozenset[str] = frozenset(
    {
        "worker_crashed",
        "worker_timeout",
        "worker_stalled",
        "worker_protocol",
        "worker_protocol_mismatch",
        "worker_error",
        "worker_operation_unknown",
        "device_unavailable",
        "ml_python_unavailable",
        "family_not_found",
        "family_not_installed",
        "family_device_not_supported",
        "family_requires_gpu",
        "family_licence_gate",
        "family_params_invalid",
        "component_not_found",
        "component_not_installed",
        "weights_consent_required",
        "weights_download_failed",
        "weights_checksum_mismatch",
        "family_not_trainable",
        "family_not_memory",
        "derived_source_missing",
        "export_not_installed",
        "install_consent_required",
        "extra_install_unavailable",
        "extra_install_failed",
        "extra_install_offline",
        "extra_install_git_missing",
        "extra_install_timeout",
        "ml_env_busy",
        "ml_env_create_failed",
        "ml_env_external",
        "uninstall_consent_required",
        "extra_in_use",
        "extra_uninstall_failed",
        "sam_not_prepared",
        "sam_decode_failed",
    }
)

# Every code that can be raised; the i18n parity test requires a text in each language for all of them.
ERROR_CODES: frozenset[str] = frozenset(
    {
        UNKNOWN_CODE,
        "damaged_file",
        "unsupported_format_version",
        "write_failed",
        "disk_full",
        "invalid_port",
        "invalid_language",
        "invalid_workspace",
        "workspace_in_use",
        "project_not_found",
        "project_busy",
        "import_in_progress",
        "type_not_available",
        "type_not_found",
        "type_exists",
        "type_required",
        "type_last",
        "type_has_labels",
        "name_empty",
        "name_too_long",
        "name_taken",
        "name_invalid",
        "class_not_found",
        "class_in_use",
        "class_reserved",
        "label_conflict",
        "label_protected",
        "no_reference",
        "not_reservable",
        "invalid_provenance",
        "box_invalid",
        "box_degenerate",
        "box_outside",
        "box_file_not_readable",
        "box_file_unsafe",
        "box_file_unsupported",
        "box_format_unknown",
        "absent_has_boxes",
        "shape_invalid",
        "shape_degenerate",
        "mask_invalid",
        "mask_too_large",
        "absent_has_shapes",
        "invalid_color",
        "invalid_class_order",
        "host_not_allowed",
        "origin_not_allowed",
        "invalid_request",
        "image_not_found",
        "folder_not_found",
        "folder_not_readable",
        "folder_is_system",
        "folder_is_drive_root",
        "file_not_found",
        "file_not_readable",
        "table_not_readable",
        "column_missing",
        "csv_too_few_columns",
        "export_folder_not_empty",
        "export_folder_inside_workspace",
        "export_folder_not_writable",
        "export_parent_not_found",
        "nothing_to_export",
        "export_output_format",
        "job_not_found",
        "job_finished",
        "task_not_found",
        "task_job_not_found",
        "task_name_empty",
        "task_name_too_long",
        "task_name_taken",
        "job_size_invalid",
        "task_closed",
        "task_not_empty_confirm",
        "job_not_empty_confirm",
        "interrupted",
        "not_enough_examples",
        "detection_version_missing",
        "detection_classes_missing",
        "not_enough_normal",
        "no_anomaly_map",
        "no_measure_overlay",
        "no_suggestion",
        "suggestion_changed",
        "nothing_to_undo",
        "model_not_found",
        "model_not_current",
        "model_is_current",
        "model_in_use",
        "cache_busy",
        "cache_not_clearable",
        "model_not_predictable",
        "model_not_exportable",
        "anomaly_not_exportable",
        "models_not_comparable",
        "errors_not_available",
        "run_not_found",
        "example_not_found",
        "example_consent_required",
        "example_not_downloaded",
        "example_download_failed",
        "example_invalid",
        *ML_ERROR_CODES,
        *IMAGE_REFUSAL_CODES,
        "not_found",
        "method_not_allowed",
    }
)
