"""Errors of the project archive (export and import of a whole project)."""

from continuous_learning.core.errors import AppError


class ArchiveExists(AppError):
    """The file chosen for an archive already exists: an export never overwrites anything."""

    def __init__(self, path: str) -> None:
        super().__init__("archive_exists", {"path": path})


class ArchiveFolderNotFound(AppError):
    """The folder chosen to hold a new archive does not exist."""

    def __init__(self, path: str) -> None:
        super().__init__("archive_folder_not_found", {"path": path})


class ArchiveInvalid(AppError):
    """The file is not an archive of a project (not a ``.zip``, no manifest, or an unsafe name inside)."""

    def __init__(self, path: str) -> None:
        super().__init__("archive_invalid", {"path": path})


class ArchiveNewerFormat(AppError):
    """The archive was written by a newer version, in a format this version does not understand."""

    def __init__(self, found: int, supported: int) -> None:
        super().__init__("archive_newer_format", {"found": found, "supported": supported})


class ArchiveDamaged(AppError):
    """A file of the archive is missing, unlisted or does not match the hash of the manifest."""

    def __init__(self, path: str) -> None:
        super().__init__("archive_damaged", {"path": path})


class ArchiveFileTooLarge(AppError):
    """A JSON file of the archive is larger than the app reads."""

    def __init__(self, file: str, max_mb: int) -> None:
        super().__init__("archive_file_too_large", {"file": file, "max_mb": max_mb})
