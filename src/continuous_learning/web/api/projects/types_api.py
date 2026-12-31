"""Routes of the annotation types: the catalogue, and the types of a project (list, add, change, remove).

Removing an annotation type empties its labels and deletes its classes, which cannot be undone: an annotation
type with labels answers 409 ``type_has_labels`` with the number of labelled images in ``params.count`` until
the request sends that same number in ``confirm``.
"""

from typing import Annotated

from fastapi import APIRouter, Query, Request, Response, status
from pydantic import BaseModel

from continuous_learning.projects.annotation_types import TypeInfo, catalogue
from continuous_learning.projects.type_specs import LabelKind, TrainKind, type_spec
from continuous_learning.web.api.deps import TypesDep
from continuous_learning.web.api.projects.projects_api import ClassOut, class_out, defect_name_for
from continuous_learning.web.api.schemas import Strict

router = APIRouter(prefix="/api")


class TypeKindOut(BaseModel):
    """A kind of annotation type that can be added to a project, with the traits the interface branches on.

    ``label`` is the shape of its label (``class``, ``boxes`` or ``shapes``), ``masks`` is True when it works
    with segmentation masks, and ``trains`` says how a model of it is made (``learn`` or ``train``).
    """

    id: str
    label: LabelKind
    masks: bool
    trains: TrainKind


def kind_out(annotation_type: str) -> TypeKindOut:
    """Give a kind of annotation type with its traits.

    Args:
        annotation_type: the annotation type id.

    Returns:
        The response model.
    """
    spec = type_spec(annotation_type)
    return TypeKindOut(id=annotation_type, label=spec.label, masks=spec.masks, trains=spec.trains)


class TypeOut(TypeKindOut):
    """An annotation type of a project, with its traits, its classes in display order and its labelled images.

    ``changeable`` is True while the type holds no label, reference, suggestion or model version, so another
    type can take its place (``POST .../types/{type}/change``). ``references`` counts the images kept to
    measure in the type: they are not work to label, so its progress counts ``labeled`` against the images
    minus them. ``multi_label`` is True when an image of the classification type can have several classes.
    """

    available: bool
    classes: list[ClassOut]
    labeled: int
    changeable: bool
    references: int
    multi_label: bool = False


class TypeKindListOut(BaseModel):
    """Answer of ``GET /api/types``: the kinds in display order."""

    types: list[TypeKindOut]


class TypeListOut(BaseModel):
    """Answer of ``GET /api/projects/{id}/types``: the types of the project in display order."""

    types: list[TypeOut]


class TypeCreate(Strict):
    """Body of ``POST /api/projects/{id}/types``."""

    type: str


class TypePatch(Strict):
    """Body of ``PATCH /api/projects/{id}/types/{type}``: one class per image (False) or several (True)."""

    multi_label: bool


def type_out(info: TypeInfo) -> TypeOut:
    """Turn an annotation type of the domain into its JSON shape.

    Args:
        info: the annotation type.

    Returns:
        The response model.
    """
    return TypeOut(
        **kind_out(info.id).model_dump(),
        available=info.available,
        classes=[class_out(item) for item in info.classes],
        labeled=info.labeled,
        changeable=info.changeable,
        references=info.references,
        multi_label=info.multi_label,
    )


@router.get("/types")
def list_type_kinds() -> TypeKindListOut:
    """List every kind of annotation type in display order.

    Returns:
        The kinds of annotation type with their traits.
    """
    return TypeKindListOut(types=[kind_out(kind) for kind in catalogue()])


@router.get("/projects/{project_id}/types")
def list_project_types(project_id: str, types: TypesDep) -> TypeListOut:
    """List the annotation types of a project in display order.

    Args:
        project_id: the project id.
        types: the annotation type store.

    Returns:
        The annotation types with their classes and number of labelled images.
    """
    return TypeListOut(types=[type_out(info) for info in types.list_types(project_id)])


@router.post("/projects/{project_id}/types", status_code=status.HTTP_201_CREATED)
def add_project_type(project_id: str, body: TypeCreate, types: TypesDep, request: Request) -> TypeOut:
    """Add an annotation type to a project.

    Args:
        project_id: the project id.
        body: the annotation type id.
        types: the annotation type store.
        request: the request (its language names the first defect class of an anomaly type).

    Returns:
        The new annotation type (201); 422 ``type_not_available``, 409 ``type_exists``.
    """
    return type_out(types.add(project_id, body.type, defect_name_for(request)))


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


@router.post("/projects/{project_id}/types/{annotation_type}/change")
def change_project_type(
    project_id: str, annotation_type: str, body: TypeCreate, types: TypesDep, request: Request
) -> TypeOut:
    """Put another annotation type in the place of one that holds no work; the classes are kept.

    Args:
        project_id: the project id.
        annotation_type: the annotation type the project has.
        body: the annotation type that takes its place.
        types: the annotation type store.
        request: the request (its language names the first defect class of an anomaly type).

    Returns:
        The new annotation type; 409 ``type_not_empty``, ``type_exists`` or ``project_busy``; 404
        ``type_not_found``; 422 ``type_not_available``.
    """
    return type_out(types.change(project_id, annotation_type, body.type, defect_name_for(request)))


@router.patch("/projects/{project_id}/types/{annotation_type}")
def patch_project_type(project_id: str, annotation_type: str, body: TypePatch, types: TypesDep) -> TypeOut:
    """Choose one class or several classes per image for the classification type, while it holds no work.

    Args:
        project_id: the project id.
        annotation_type: the annotation type id.
        body: the choice.
        types: the annotation type store.

    Returns:
        The annotation type; 409 ``type_not_empty`` or ``project_busy``; 404 ``type_not_found``; 422
        ``type_not_available`` for a type other than classification.
    """
    return type_out(types.set_multi_label(project_id, annotation_type, body.multi_label))
