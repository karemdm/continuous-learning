"""Views: filters of the Data page saved with a name, to come back to them ("Night, to review").

A view keeps what the list of images is filtered by (the state or review segment, the classes, the level,
the tags, the file name search and the marks: flagged, checked, geometry issues, open notes) as the page gives
it; the server checks its shape (``web/api/images``) but never reads it to filter. Names are per project, free
text up to ``NAME_MAX`` characters and unique without regard to case. Views are stored in
``<project>/views.json``::

    {"format_version": 1, "next": 3, "views": [{"id": "v001", "name": "<name>", "filter": {...}}, ...]}

in the order they were saved; an id is never given twice. A view only helps to find images: no reader that
learns, measures or counts reads it.
"""

import unicodedata
from dataclasses import dataclass
from typing import Any

from continuous_learning.core.errors_data import ViewNameEmpty, ViewNameTaken, ViewNameTooLong, ViewNotFound
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.media.side_files import SideFile, SideFormat
from continuous_learning.projects.project_models import refuse_hidden
from continuous_learning.projects.projects import Projects

VIEWS_FILE = "views.json"
FORMAT_VERSION = 1
NAME_MAX = 60


@dataclass(frozen=True)
class View:
    """A saved filter.

    Attributes:
        id: the id, ``v001`` and so on.
        name: the name as typed (spaces trimmed).
        filter: what the list is filtered by, as the page gave it.
    """

    id: str
    name: str
    filter: dict[str, Any]


@dataclass
class ViewFile:
    """The views of a project as the file holds them.

    Attributes:
        next: the number of the next id.
        views: the views, in the order they were saved.
    """

    next: int
    views: list[View]


def view_name(text: str) -> str:
    """Clean a view name typed by a person: in NFC, spaces at the ends removed, runs of spaces made one.

    Args:
        text: what was typed.

    Returns:
        The name.

    Raises:
        ViewNameEmpty: if nothing is left.
        ViewNameTooLong: if it has more than ``NAME_MAX`` characters.
        HiddenCharacter: if it has a control, text-direction or other invisible character.
    """
    name = " ".join(unicodedata.normalize("NFC", text).split())
    if not name:
        raise ViewNameEmpty()
    if len(name) > NAME_MAX:
        raise ViewNameTooLong(len(name), NAME_MAX)
    refuse_hidden(name)
    return name


def list_views(projects: Projects, project_id: str) -> list[View]:
    """List the views of a project.

    Args:
        projects: the projects of the workspace.
        project_id: the project id.

    Returns:
        The views in the order they were saved; none when the file is missing or cannot be read.
    """
    return _store(projects, project_id).load(project_id).views


def add_view(projects: Projects, project_id: str, text: str, filter_: dict[str, Any]) -> View:
    """Save a filter as a view.

    Args:
        projects: the projects of the workspace.
        project_id: the project id.
        text: the name as typed.
        filter_: what the list is filtered by.

    Returns:
        The view.

    Raises:
        ViewNameEmpty: if the name is empty.
        ViewNameTooLong: if it is too long.
        ViewNameTaken: if another view has the name in any case.
    """
    name = view_name(text)
    with projects.lock(project_id):
        store = _store(projects, project_id)
        found = store.load(project_id)
        _check_free(found.views, name, None)
        view = View(f"v{found.next:03d}", name, dict(filter_))
        store.save(project_id, ViewFile(found.next + 1, [*found.views, view]))
        return view


def rename_view(
    projects: Projects, project_id: str, view_id: str, text: str | None, filter_: dict[str, Any] | None = None
) -> View:
    """Rename a view (a change of case alone is a rename too), or give it new filters.

    The page gives new filters when the values that no longer exist left the view.

    Args:
        projects: the projects of the workspace.
        project_id: the project id.
        view_id: the view.
        text: the new name as typed; None keeps the name.
        filter_: the new filters; None keeps them.

    Returns:
        The view changed.

    Raises:
        ViewNotFound: if the project has no such view.
        ViewNameEmpty: if the name is empty.
        ViewNameTooLong: if it is too long.
        ViewNameTaken: if another view has the name in any case.
    """
    name = None if text is None else view_name(text)
    with projects.lock(project_id):
        store = _store(projects, project_id)
        found = store.load(project_id)
        old = _find(found.views, view_id)
        if name is not None:
            _check_free(found.views, name, view_id)
        renamed = View(
            old.id, old.name if name is None else name, old.filter if filter_ is None else dict(filter_)
        )
        views = [renamed if view.id == view_id else view for view in found.views]
        store.save(project_id, ViewFile(found.next, views))
        return renamed


def rename_tag_in_views(projects: Projects, project_id: str, tag: str, new_name: str) -> int:
    """Follow a renamed tag in the views that use it; the file is written only when one does.

    Args:
        projects: the projects of the workspace.
        project_id: the project id.
        tag: the old name, in any case.
        new_name: the new name (a view that had both keeps it once).

    Returns:
        How many views changed.
    """
    old = tag.casefold()
    with projects.lock(project_id):
        store = _store(projects, project_id)
        found = store.load(project_id)
        views: list[View] = []
        changed = 0
        for view in found.views:
            tags = view.filter.get("tags")
            if isinstance(tags, list) and any(str(name).casefold() == old for name in tags):
                kept: list[str] = []
                for name in tags:
                    next_name = new_name if str(name).casefold() == old else str(name)
                    if not any(item.casefold() == next_name.casefold() for item in kept):
                        kept.append(next_name)
                view = View(view.id, view.name, {**view.filter, "tags": kept})
                changed += 1
            views.append(view)
        if changed:
            store.save(project_id, ViewFile(found.next, views))
        return changed


def remove_view(projects: Projects, project_id: str, view_id: str) -> View:
    """Delete a view (images and tags are never touched).

    Args:
        projects: the projects of the workspace.
        project_id: the project id.
        view_id: the view.

    Returns:
        The view deleted.

    Raises:
        ViewNotFound: if the project has no such view.
    """
    with projects.lock(project_id):
        store = _store(projects, project_id)
        found = store.load(project_id)
        gone = _find(found.views, view_id)
        store.save(project_id, ViewFile(found.next, [view for view in found.views if view.id != view_id]))
        return gone


def _find(views: list[View], view_id: str) -> View:
    """Find a view by id.

    Args:
        views: the views of the project.
        view_id: the id.

    Returns:
        The view.

    Raises:
        ViewNotFound: if none has the id.
    """
    for view in views:
        if view.id == view_id:
            return view
    raise ViewNotFound(view_id)


def _check_free(views: list[View], name: str, keep: str | None) -> None:
    """Refuse a name another view has, in any case.

    Args:
        views: the views of the project.
        name: the clean name.
        keep: the id of the view being renamed (its own name is free for it), or None.

    Raises:
        ViewNameTaken: if another view has the name.
    """
    if any(view.name.casefold() == name.casefold() and view.id != keep for view in views):
        raise ViewNameTaken(name)


def _store(projects: Projects, project_id: str) -> SideFile[ViewFile]:
    """Give the store of the views file, checking that the project exists.

    Args:
        projects: the projects of the workspace.
        project_id: the project id.

    Returns:
        The store of ``<project>/views.json``.

    Raises:
        ProjectNotFound: if there is no such project.
    """
    projects.get(project_id)
    return SideFile(projects, VIEW_FORMAT)


def _parse(data: JsonObject) -> ViewFile:
    """Read the views from the content of the file.

    Args:
        data: the JSON object of the file.

    Returns:
        The views.
    """
    views = [View(str(item["id"]), str(item["name"]), dict(item["filter"])) for item in data["views"]]
    return ViewFile(max(int(data["next"]), 1), views)


def _dump(found: ViewFile) -> JsonObject:
    """Give the content of the file (kept with no view, so an id is never given twice).

    Args:
        found: the views.

    Returns:
        ``next`` and ``views``.
    """
    items = [{"id": view.id, "name": view.name, "filter": view.filter} for view in found.views]
    return {"next": found.next, "views": items}


def _copy(found: ViewFile) -> ViewFile:
    """Copy the views so the caller may change them.

    Args:
        found: the views.

    Returns:
        A copy.
    """
    return ViewFile(found.next, list(found.views))


def _forget(found: ViewFile, gone: set[str]) -> bool:
    """Keep the views when images are deleted for good: a view names no image.

    Args:
        found: the views.
        gone: the ids of the images.

    Returns:
        False.
    """
    return False


VIEW_FORMAT: SideFormat[ViewFile] = SideFormat(
    VIEWS_FILE, FORMAT_VERSION, _parse, _dump, _copy, lambda: ViewFile(1, []), _forget
)
