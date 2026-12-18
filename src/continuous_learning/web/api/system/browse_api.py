"""The read-only listing behind the Browse button of the import dialogs."""

from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel

from continuous_learning.core.folder_browse import browse
from continuous_learning.web.api.typed_path import OptionalTypedPath

router = APIRouter(prefix="/api")


class EntryOut(BaseModel):
    """A subfolder, a drive or a wanted file of the listing."""

    name: str
    path: str
    kind: str


class BrowseOut(BaseModel):
    """Answer of ``GET /api/browse``: one folder, its parent, the home folder and the drives."""

    path: str
    parent: str | None
    home: str
    drives: list[str]
    entries: list[EntryOut]
    truncated: bool


@router.get("/browse")
def browse_folder(
    path: OptionalTypedPath = "",
    files: Literal["csv", "json", "xml", "zip"] | None = None,
    drives: bool = False,
) -> BrowseOut:
    """List the subfolders of one folder, and its files of one kind when asked.

    Nothing is changed and nothing below the folder is read. Hidden and system folders are left out.

    Args:
        path: the absolute path of the folder, as typed or pasted (quotes around it are dropped); empty
            starts at the home folder.
        files: ``csv``, ``json``, ``xml`` or ``zip`` to list the files with that extension too.
        drives: true to list the drives (Windows) instead of a folder.

    Returns:
        The listing.

    Raises:
        FolderNotFound: (422) if the path is not absolute, does not exist or is not a folder.
        FolderNotReadable: (422) if the folder cannot be read.
    """
    listing = browse(path or None, files, drives)
    return BrowseOut(
        path=listing.path,
        parent=listing.parent,
        home=listing.home,
        drives=listing.drives,
        entries=[EntryOut(name=item.name, path=item.path, kind=item.kind) for item in listing.entries],
        truncated=listing.truncated,
    )
