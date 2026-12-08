"""Routes of the annotation types: the catalogue, and the types of a project (list, add, remove).

Removing an annotation type empties its labels and deletes its classes, which cannot be undone: an annotation
type with labels answers 409 ``type_has_labels`` with the number of labelled images in ``params.count`` until
the request sends that same number in ``confirm``.
"""

from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request, Response, status
from pydantic import BaseModel

from continuous_learning.projects.annotation_types import AnnotationTypes, TypeInfo, catalogue
from continuous_learning.web.api.projects.projects_api import ClassOut, Strict, class_out

router = APIRouter(prefix="/api")


class TypeKindOut(BaseModel):
    """A kind of annotation type and whether it can be added to a project now."""

    id: str
    available: bool


class TypeOut(BaseModel):
    """An annotation type of a project, with its classes in display order and its labelled images."""

    id: str
    available: bool
    classes: list[ClassOut]
    labeled: int


class TypeCreate(Strict):
    """Body of ``POST /api/projects/{id}/types``."""

    type: str


def get_types(request: Request) -> AnnotationTypes:
    """Give the annotation types of the open workspace.

    Args:
        request: the request.

    Returns:
        The ``AnnotationTypes`` kept in the application state.
    """
    types: AnnotationTypes = request.app.state.types
    return types


TypesDep = Annotated[AnnotationTypes, Depends(get_types)]


def type_out(info: TypeInfo) -> TypeOut:
    """Turn an annotation type of the domain into its JSON shape.

    Args:
        info: the annotation type.

    Returns:
        The response model.
    """
    return TypeOut(
        id=info.id,
        available=info.available,
        classes=[class_out(item) for item in info.classes],
        labeled=info.labeled,
    )


@router.get("/types")
def list_type_kinds() -> list[TypeKindOut]:
    """List every kind of annotation type in display order, with its availability.

    The interface shows the kinds that are not available yet as disabled.

    Returns:
        The kinds of annotation type.
    """
    return [TypeKindOut(id=kind.id, available=kind.available) for kind in catalogue()]


@router.get("/projects/{project_id}/types")
def list_project_types(project_id: str, types: TypesDep) -> list[TypeOut]:
    """List the annotation types of a project in display order.

    Args:
        project_id: the project id.
        types: the annotation type store.

    Returns:
        The annotation types with their classes and number of labelled images.
    """
    return [type_out(info) for info in types.list_types(project_id)]


@router.post("/projects/{project_id}/types", status_code=status.HTTP_201_CREATED)
def add_project_type(project_id: str, body: TypeCreate, types: TypesDep) -> TypeOut:
    """Add an annotation type to a project.

    Args:
        project_id: the project id.
        body: the annotation type id.
        types: the annotation type store.

    Returns:
        The new annotation type (201); 422 ``type_not_available``, 409 ``type_exists``.
    """
    return type_out(types.add(project_id, body.type))


@router.get("/projects/{project_id}/types/{annotation_type}")
def get_project_type(project_id: str, annotation_type: str, types: TypesDep) -> TypeOut:
    """Read one annotation type of a project.

    Args:
        project_id: the project id.
        annotation_type: the annotation type id.
        types: the annotation type store.

    Returns:
        The annotation type; 404 ``type_not_found`` when the project does not have it.
    """
    return type_out(types.info(project_id, annotation_type))


@router.delete("/projects/{project_id}/types/{annotation_type}", status_code=status.HTTP_204_NO_CONTENT)
def remove_project_type(
    project_id: str,
    annotation_type: str,
    types: TypesDep,
    confirm: Annotated[int | None, Query(ge=0)] = None,
) -> Response:
    """Remove an annotation type, its classes and its labels.

    Args:
        project_id: the project id.
        annotation_type: the annotation type id.
        types: the annotation type store.
        confirm: the number of labelled images the person was shown (required when the type has labels).

    Returns:
        An empty 204 response; 409 ``type_has_labels`` (with ``params.count``), ``type_last`` or
        ``project_busy``; 404 ``type_not_found``.
    """
    types.remove(project_id, annotation_type, confirm)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
