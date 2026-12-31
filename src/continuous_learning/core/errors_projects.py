"""Errors of the workspace, projects, types, names and classes."""

from pathlib import Path

from continuous_learning.core.errors import LANGUAGES, AppError, Params
from continuous_learning.core.logs import LEVELS


class DamagedFile(AppError):
    """A file is unreadable or is not valid JSON of the expected shape.

    A file kept directly in a project folder (``project.json``, ``tasks.json``...) is named in
    the public ``file``, and so is a label (``labels/<image id>.json``); other files stay in the log only.
    """

    def __init__(self, path: Path) -> None:
        params: Params = {"path": str(path)}
        if path.parent.parent.name == "projects":
            params["file"] = path.name
        elif path.parent.name == "labels" and path.parent.parent.parent.name == "projects":
            params["file"] = f"labels/{path.name}"
        super().__init__("damaged_file", params)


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


class DiskSpaceLow(AppError):
    """The drive has too little free space to start work that writes; the path stays in the log."""

    def __init__(self, path: Path) -> None:
        super().__init__("disk_space_low", {"path": str(path)})


class InvalidPort(AppError):
    """The configured port is not a valid port number.

    ``where`` names where it was given: the ``--port`` option or the environment variable.
    """

    def __init__(self, value: str, where: str = "CONTINUOUS_LEARNING_PORT") -> None:
        super().__init__("invalid_port", {"value": value, "where": where})


class InvalidLanguage(AppError):
    """The configured language is not supported."""

    def __init__(self, value: str) -> None:
        super().__init__("invalid_language", {"value": value, "allowed": ", ".join(LANGUAGES)})


class InvalidLogLevel(AppError):
    """The configured log level is not one of the levels the log knows."""

    def __init__(self, value: str) -> None:
        super().__init__("invalid_log_level", {"value": value, "allowed": ", ".join(LEVELS)})


class InvalidWorkspace(AppError):
    """The configured workspace path is not a valid folder path."""

    def __init__(self, value: str) -> None:
        super().__init__("invalid_workspace", {"value": value})


class WorkspaceInUse(AppError):
    """Another running instance holds the lock of the workspace."""

    def __init__(self, path: Path, pid: int, host: str, port: int | None = None) -> None:
        super().__init__("workspace_in_use", {"path": str(path), "pid": pid, "host": host, "port": port})


class PortInUse(AppError):
    """Another program already listens on the port the server was asked to use."""

    def __init__(self, port: int) -> None:
        super().__init__("port_in_use", {"port": port})


class AppAlreadyRunning(AppError):
    """This application already runs on the port the server was asked to use."""

    def __init__(self, port: int, url: str) -> None:
        super().__init__("app_already_running", {"port": port, "url": url})


class AppOpenOnOtherPort(AppError):
    """The app of the data folder the server was asked to use already runs, on another port."""

    def __init__(self, port: int, url: str) -> None:
        super().__init__("app_open_on_other_port", {"port": port, "url": url})


class ServerNotListening(AppError):
    """No server answers on the port a command was given, and the workspace is held by another instance."""

    def __init__(self, port: int, pid: object, host: object) -> None:
        super().__init__("server_not_listening", {"port": port, "pid": pid, "host": host})


class ServerOnOtherHost(AppError):
    """The instance that holds the workspace of a command runs on another machine that shares the folder."""

    def __init__(self, host: object) -> None:
        super().__init__("server_on_other_host", {"host": host})


class ServerOnOtherPort(AppError):
    """The instance that holds the workspace of a command serves the app on another port."""

    def __init__(self, port: int, served: int) -> None:
        super().__init__("server_on_other_port", {"port": port, "served": served})


class ServerOtherWorkspace(AppError):
    """The server on the port a command was given works on another data folder than the command."""

    def __init__(self, port: int) -> None:
        super().__init__("server_other_workspace", {"port": port})


class ServerNotRunning(AppError):
    """Nothing of this application answers on the port a command was given."""

    def __init__(self, port: int) -> None:
        super().__init__("server_not_running", {"port": port})


class ServerLost(AppError):
    """The server a command was talking to stopped answering before the command ended."""

    def __init__(self, port: int) -> None:
        super().__init__("server_lost", {"port": port})


class JobNeedsServer(AppError):
    """A command without a server was asked to wait for a job that only the server starts."""

    def __init__(self, job_id: str) -> None:
        super().__init__("job_needs_server", {"job": job_id})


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


class TrashCopyNotFound(AppError):
    """The trash holds no deleted project under that name (it was restored or deleted for good)."""

    def __init__(self, copy_id: str) -> None:
        super().__init__("trash_copy_not_found", {"copy": copy_id})


class ProjectInList(AppError):
    """A copy in the trash cannot go back: a project with its id is in the list again."""

    def __init__(self, project: str) -> None:
        super().__init__("project_in_list", {"project": project})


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


class MultiLabelNeedsClassification(AppError):
    """Several classes per image were asked for a project without the classification type."""

    def __init__(self) -> None:
        super().__init__("multi_label_needs_classification")


class TypeUnknown(AppError):
    """The annotation type is none of the kinds the app knows."""

    def __init__(self, annotation_type: str, known: str) -> None:
        super().__init__("type_unknown", {"type": annotation_type, "available": known})


class TypeNotFound(AppError):
    """The project does not have the annotation type (it may have been removed)."""

    def __init__(self, annotation_type: str) -> None:
        super().__init__("type_not_found", {"type": annotation_type})


class TypeNotInProject(AppError):
    """A command named an annotation type the project does not have (the error lists the ones it has)."""

    def __init__(self, annotation_type: str, available: str) -> None:
        super().__init__("type_not_in_project", {"type": annotation_type, "available": available})


class TypeChoiceNeeded(AppError):
    """The project has several annotation types a command applies to, and none was named."""

    def __init__(self, available: str) -> None:
        super().__init__("type_choice_needed", {"available": available})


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


class TypeNotEmpty(AppError):
    """The annotation type has labels, suggestions or model versions, so it cannot change to another type."""

    def __init__(self, annotation_type: str) -> None:
        super().__init__("type_not_empty", {"type": annotation_type})


class NameEmpty(AppError):
    """A name is empty after trimming."""

    def __init__(self) -> None:
        super().__init__("name_empty")


class NameTooLong(AppError):
    """A name is longer than allowed."""

    def __init__(self, length: int, maximum: int) -> None:
        super().__init__("name_too_long", {"length": length, "max": maximum})


class TextTooLong(AppError):
    """A free text (a description, the instructions, a note) is longer than allowed."""

    def __init__(self, length: int, maximum: int) -> None:
        super().__init__("text_too_long", {"length": length, "max": maximum})


class InvalidName(AppError):
    """The name of a project, a class or a task has a character that cannot be part of it, or is only dots."""

    def __init__(self, found: str) -> None:
        super().__init__("name_invalid", {"found": found})


class HiddenCharacter(AppError):
    """A name or a tag, a view or a region has a control, text-direction or other invisible character."""

    def __init__(self, found: str) -> None:
        super().__init__("hidden_character", {"found": found})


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


class TemplateNotFound(AppError):
    """There is no saved template with the id."""

    def __init__(self, template_id: str) -> None:
        super().__init__("template_not_found", {"template": template_id})


class TemplateNameTaken(AppError):
    """Another saved template already has the name."""

    def __init__(self, name: str) -> None:
        super().__init__("template_name_taken", {"name": name})
