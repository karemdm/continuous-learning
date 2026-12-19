"""Views: filters of the Data page saved with a name, to come back to them ("Night, to review").

A view keeps what the list of images is filtered by (the state or review segment, the classes, the level,
the tags and the file name search) as the page gives it; the server checks its shape (``web/api/images``) but
never reads it to filter. Names are per project, free text up to ``NAME_MAX`` characters and unique without
regard to case. Views are stored in ``<project>/views.json``::

    {"format_version": 1, "next": 3, "views": [{"id": "v001", "name": "<name>", "filter": {...}}, ...]}

in the order they were saved; an id is never given twice. A view only helps to find images: no reader that
learns, measures or counts reads it.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_data import ViewNameEmpty, ViewNameTaken, ViewNameTooLong, ViewNotFound
from continuous_learning.core.storage import read_json, write_json
from continuous_learning.data.media.side_files import refuse_unreadable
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


def view_name(text: str) -> str:
    """Clean a view name typed by a person: spaces at the ends removed, runs of spaces made one.

    Args:
        text: what was typed.

    Returns:
        The name.

    Raises:
        ViewNameEmpty: if nothing is left.
        ViewNameTooLong: if it has more than ``NAME_MAX`` characters.
    """
    name = " ".join(text.split())
    if not name:
        raise ViewNameEmpty()
    if len(name) > NAME_MAX:
        raise ViewNameTooLong(len(name), NAME_MAX)
    return name


def list_views(projects: Projects, project_id: str) -> list[View]:
    """List the views of a project.

    Args:
        projects: the projects of the workspace.
        project_id: the project id.

    Returns:
        The views in the order they were saved; none when the file is missing or cannot be read.
    """
    return _read(_path(projects, project_id))[1]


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
        path = _path(projects, project_id)
        counter, views = _read(path)
        _check_free(views, name, None)
        view = View(f"v{counter:03d}", name, dict(filter_))
        _write(path, counter + 1, [*views, view])
        return view


def rename_view(projects: Projects, project_id: str, view_id: str, text: str) -> View:
    """Rename a view (a change of case alone is a rename too).

    Args:
        projects: the projects of the workspace.
        project_id: the project id.
        view_id: the view.
        text: the new name as typed.

    Returns:
        The view renamed.

    Raises:
        ViewNotFound: if the project has no such view.
        ViewNameEmpty: if the name is empty.
        ViewNameTooLong: if it is too long.
        ViewNameTaken: if another view has the name in any case.
    """
    name = view_name(text)
    with projects.lock(project_id):
        path = _path(projects, project_id)
        counter, views = _read(path)
        old = _find(views, view_id)
        _check_free(views, name, view_id)
        renamed = View(old.id, name, old.filter)
        _write(path, counter, [renamed if view.id == view_id else view for view in views])
        return renamed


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
        path = _path(projects, project_id)
        counter, views = _read(path)
        gone = _find(views, view_id)
        _write(path, counter, [view for view in views if view.id != view_id])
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


def _path(projects: Projects, project_id: str) -> Path:
    """Give the file of a project, checking that the project exists.

    Args:
        projects: the projects of the workspace.
        project_id: the project id.

    Returns:
        ``<project>/views.json``.
    """
    projects.get(project_id)
    return projects.path_of(project_id) / VIEWS_FILE


def _read(path: Path) -> tuple[int, list[View]]:
    """Read a file.

    Args:
        path: the file.

    Returns:
        The number of the next id and the views; ``(1, [])`` when the file is missing or damaged (a view is
        only a shortcut, so nothing the model needs is lost).
    """
    if not path.is_file():
        return 1, []
    try:
        data = read_json(path, FORMAT_VERSION)
        views = [View(str(item["id"]), str(item["name"]), dict(item["filter"])) for item in data["views"]]
        counter = max(int(data["next"]), 1)
    except (AppError, KeyError, TypeError, ValueError, AttributeError):
        return 1, []
    return counter, views


def _write(path: Path, counter: int, views: list[View]) -> None:
    """Write the file of a project.

    Args:
        path: the file.
        counter: the number of the next id.
        views: the views, in the order they were saved.

    Raises:
        DamagedFile: if the file on disk cannot be read (it is kept as it is).
        UnsupportedFormatVersion: if the file on disk was written by a newer version (it is kept).
    """
    refuse_unreadable(path, FORMAT_VERSION)
    items = [{"id": view.id, "name": view.name, "filter": view.filter} for view in views]
    write_json(path, {"format_version": FORMAT_VERSION, "next": counter, "views": items})
