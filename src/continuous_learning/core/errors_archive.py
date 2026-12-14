"""Errors of the project archive (export and import of a whole project)."""

from continuous_learning.core.errors import AppError


class ArchiveExists(AppError):
    """The file chosen for an archive already exists: an export never overwrites anything."""

    def __init__(self, path: str) -> None:
        super().__init__("archive_exists", {"path": path})
