"""The listing behind the Browse button of the path fields, its quick places and the new folder of exports."""

from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel

from continuous_learning.core.folder_browse import browse
from continuous_learning.core.folder_create import create_folder
from continuous_learning.core.quick_places import quick_places
from continuous_learning.web.api.deps import ProjectsDep
from continuous_learning.web.api.projects.projects_api import Strict
from continuous_learning.web.api.typed_path import OptionalTypedPath, TypedPath

router = APIRouter(prefix="/api")


class EntryOut(BaseModel):
    """A subfolder, a drive or a wanted file of the listing, with the time it changed and a file's size."""

    name: str
    path: str
    kind: str
    modified: str | None
    size: int | None


class BrowseOut(BaseModel):
    """Answer of ``GET /api/browse``: one folder, its parent, the home folder, the drives, if it is empty."""

    path: str
    parent: str | None
    home: str
    drives: list[str]
    entries: list[EntryOut]
    truncated: bool
    empty: bool


class PlaceOut(BaseModel):
    """A quick place of the picker.

    ``key`` says what it is (``home``, ``desktop``, ``documents``, ``downloads``, ``pictures``, ``drive``,
    ``volume`` or ``data``), ``name`` is the end of its path.
    """

    key: str
    name: str
    path: str


class PlacesOut(BaseModel):
    """Answer of ``GET /api/browse/places``."""

    places: list[PlaceOut]


class NewFolderIn(Strict):
    """Body of ``POST /api/browse/folder``: the folder being browsed and the name of the new one."""

    parent: TypedPath
    name: str


class NewFolderOut(BaseModel):
    """Answer of ``POST /api/browse/folder``: the folder made."""

    path: str


@router.get("/browse")
def browse_folder(
    path: OptionalTypedPath = "",
    files: Literal["images", "csv", "json", "xml", "zip", "all"] | None = None,
    drives: bool = False,
) -> BrowseOut:
    """List the subfolders of one folder, and its files of one kind when asked.

    Nothing is changed and nothing below the folder is read. Hidden and system folders are left out.

    Args:
        path: the absolute path of the folder, as typed or pasted (quotes around it are dropped); empty
            starts at the home folder.
        files: ``images``, ``csv``, ``json``, ``xml`` or ``zip`` to list the files of that kind too,
            ``all`` to list every file.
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
        entries=[
            EntryOut(name=item.name, path=item.path, kind=item.kind, modified=item.modified, size=item.size)
            for item in listing.entries
        ],
        truncated=listing.truncated,
        empty=listing.empty,
    )


@router.get("/browse/places")
def browse_places() -> PlacesOut:
    """List the quick places of the picker: home, the folders of the person, the drives, the mounted volumes.

    Only folders that exist are given; nothing inside them is read.

    Returns:
        The places, in the order the picker shows them.
    """
    found = quick_places()
    return PlacesOut(places=[PlaceOut(key=item.key, name=item.name, path=item.path) for item in found])


@router.post("/browse/folder", status_code=201)
def new_folder(body: NewFolderIn, projects: ProjectsDep) -> NewFolderOut:
    """Make one new, empty folder in the folder being browsed (the New folder button of the export dialogs).

    Args:
        body: the folder being browsed (absolute) and one plain name.
        projects: the projects (their workspace is the data folder of the app, where nothing is made).

    Returns:
        The absolute path of the new folder.

    Raises:
        FolderNameInvalid: (422) if the name is not one plain folder name.
        FolderNotFound: (422) if the folder being browsed is not absolute, does not exist or is not a folder.
        ExportFolderInsideWorkspace: (422) if the new folder would be in the data folder of the app.
        FolderExists: (409) if something of that name is already there.
        ExportFolderNotWritable: (422) if the system refuses to create it.
    """
    return NewFolderOut(path=create_folder(body.parent, body.name, projects.workspace.root))
