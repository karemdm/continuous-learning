"""Routes of the image tags: list them, put one on images, take it off, rename it.

A tag is a free word on images ("bad lighting", "supplier B"); it never changes what a model learns or
measures, so these routes are allowed while a job uses the project. See ``data/media/tags.py``.
"""

from fastapi import APIRouter
from pydantic import BaseModel, Field

from continuous_learning.data.media.saved_views import rename_tag_in_views
from continuous_learning.data.media.tags import tag_name
from continuous_learning.web.api.deps import ImagesDep, TagsDep
from continuous_learning.web.api.images.images_schemas import REMOVE_MAX
from continuous_learning.web.api.schemas import IdsOut, Strict

router = APIRouter(prefix="/api")

TEXT_MAX = 200  # what a body may carry; the tag itself is checked by ``tag_name`` (40 characters)


class TagOut(BaseModel):
    """A tag and how many images have it."""

    name: str
    images: int


class TagsOut(BaseModel):
    """The tags of a project, sorted by name without regard to case."""

    tags: list[TagOut]


class TagIdsIn(Strict):
    """Body of ``POST .../tags/add`` and ``.../tags/remove``: the images and the tag."""

    ids: list[str] = Field(max_length=REMOVE_MAX)
    tag: str = Field(max_length=TEXT_MAX)


class TagRenameIn(Strict):
    """Body of ``PATCH .../tags``: the tag and its new name."""

    tag: str = Field(max_length=TEXT_MAX)
    to: str = Field(max_length=TEXT_MAX)


class TagRenamedOut(BaseModel):
    """The name the images have now and how many images have it renamed."""

    name: str
    images: int


@router.get("/projects/{project_id}/tags")
def list_tags(project_id: str, images: ImagesDep, tags: TagsDep) -> TagsOut:
    """List the tags of a project with how many images have each.

    Args:
        project_id: the project id.
        images: the image store (it says the project exists).
        tags: the tag store.

    Returns:
        The tags; 404 ``project_not_found``.
    """
    images.projects.get(project_id)
    return TagsOut(tags=[TagOut(name=name, images=count) for name, count in tags.counts(project_id)])


@router.post("/projects/{project_id}/tags/add")
def add_tag(project_id: str, body: TagIdsIn, images: ImagesDep, tags: TagsDep) -> IdsOut:
    """Put a tag on images; a tag that exists in another case keeps its name.

    Args:
        project_id: the project id.
        body: the ids (ids the project does not list are ignored) and the tag.
        images: the image store.
        tags: the tag store.

    Returns:
        The ids that got the tag now; 422 ``tag_name_empty``, ``tag_name_too_long`` or ``hidden_character``.
    """
    listed = images.load(project_id)
    return IdsOut(ids=tags.add(project_id, [key for key in body.ids if key in listed], body.tag))


@router.post("/projects/{project_id}/tags/remove")
def remove_tag(project_id: str, body: TagIdsIn, images: ImagesDep, tags: TagsDep) -> IdsOut:
    """Take a tag off images.

    Args:
        project_id: the project id.
        body: the ids (ids without the tag are ignored) and the tag, in any case.
        images: the image store (it says the project exists).
        tags: the tag store.

    Returns:
        The ids that had the tag; 422 ``tag_name_empty`` or ``tag_name_too_long``.
    """
    images.projects.get(project_id)
    return IdsOut(ids=tags.remove(project_id, body.ids, body.tag))


@router.patch("/projects/{project_id}/tags")
def rename_tag(project_id: str, body: TagRenameIn, images: ImagesDep, tags: TagsDep) -> TagRenamedOut:
    """Rename a tag on every image and in the views; renaming it to another tag that exists joins the two.

    Args:
        project_id: the project id.
        body: the tag and its new name.
        images: the image store (it says the project exists).
        tags: the tag store.

    Returns:
        The new name and how many images have it renamed; 404 ``tag_not_found``; 422 ``tag_name_empty``,
        ``tag_name_too_long`` or ``hidden_character`` (the new name).
    """
    images.projects.get(project_id)
    name, count = tags.rename(project_id, body.tag, body.to)
    rename_tag_in_views(images.projects, project_id, tag_name(body.tag), name)
    return TagRenamedOut(name=name, images=count)
