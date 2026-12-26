"""Every JSON request body refuses a value of the wrong type and an unknown field.

A body model derives from ``Strict`` (strict mode, unknown fields forbidden), and so does every model
nested in it: ``true`` or ``"5"`` never becomes a number, ``1`` or ``"yes"`` never becomes true. The only
lax spot allowed is a tuple, which a JSON array can only fill laxly; the numbers inside it stay strict.
Multipart forms are left out: a form field is always text.
"""

import importlib
import inspect
import pkgutil
import typing
from collections.abc import Iterator

import pytest
from fastapi import params
from fastapi.routing import APIRoute
from pydantic import BaseModel, ValidationError, types
from pydantic.fields import FieldInfo

import continuous_learning.web.api as api_package
from continuous_learning.web.api.models.sam_api import SamDecodeIn
from continuous_learning.web.api.projects.projects_api import Strict
from continuous_learning.web.api.system.cleanup_api import StorageSettingsIn


def api_routes() -> Iterator[APIRoute]:
    for found in pkgutil.walk_packages(api_package.__path__, f"{api_package.__name__}."):
        router = getattr(importlib.import_module(found.name), "router", None)
        if router is not None:
            yield from (route for route in router.routes if isinstance(route, APIRoute))


def json_body_models() -> dict[type[BaseModel], str]:
    models: dict[type[BaseModel], str] = {}
    for route in api_routes():
        field = route.body_field
        if field is None or isinstance(field.field_info, (params.Form, params.File)):
            continue
        for candidate in (field.field_info.annotation, *typing.get_args(field.field_info.annotation)):
            if inspect.isclass(candidate) and issubclass(candidate, BaseModel):
                models.setdefault(candidate, f"{sorted(route.methods)[0]} {route.path}")
    return models


def annotations_in(annotation: object) -> Iterator[object]:
    yield annotation
    for argument in typing.get_args(annotation):
        yield from annotations_in(argument)


def nested_models(model: type[BaseModel]) -> Iterator[type[BaseModel]]:
    yield model
    for field in model.model_fields.values():
        for annotation in annotations_in(field.annotation):
            if inspect.isclass(annotation) and issubclass(annotation, BaseModel):
                yield from nested_models(annotation)


def is_lax(metadata: list[object]) -> bool:
    for item in metadata:
        if isinstance(item, FieldInfo) and is_lax(item.metadata):
            return True
        if isinstance(item, types.Strict) and not item.strict:
            return True
    return False


def lax_spots(model: type[BaseModel]) -> Iterator[str]:
    for name, field in model.model_fields.items():
        if is_lax(field.metadata):
            yield name
        for annotation in annotations_in(field.annotation):
            if typing.get_origin(annotation) is not typing.Annotated:
                continue
            inner, *metadata = typing.get_args(annotation)
            if is_lax(metadata) and typing.get_origin(inner) is not tuple:
                yield name


BODIES = json_body_models()


def test_the_bodies_are_found():
    assert len(BODIES) > 50 and SamDecodeIn in BODIES and StorageSettingsIn in BODIES


@pytest.mark.parametrize("model", list(BODIES), ids=[f"{BODIES[m]} {m.__name__}" for m in BODIES])
def test_a_body_and_its_parts_refuse_wrong_types_and_unknown_fields(model):
    for part in nested_models(model):
        assert issubclass(part, Strict), f"{part.__name__} does not derive from Strict"
        assert part.model_config.get("strict") is True and part.model_config.get("extra") == "forbid"
        assert not list(lax_spots(part)), f"{part.__name__} reads {list(lax_spots(part))} laxly"


@pytest.mark.parametrize(
    "value", [{"job_max_minutes": True}, {"job_max_minutes": "5"}, {"clear_weights_after_learning": 1}]
)
def test_a_wrong_type_is_refused_not_converted(value):
    with pytest.raises(ValidationError):
        StorageSettingsIn.model_validate(value)


def test_a_tuple_takes_a_json_array_and_its_numbers_stay_strict():
    read = SamDecodeIn.model_validate({"image_id": "a", "points": [[0.5, 0.5, 1]], "box": [0, 0, 1, 1]})
    assert read.points == [(0.5, 0.5, 1)] and read.box == (0, 0, 1, 1)
    with pytest.raises(ValidationError):
        SamDecodeIn.model_validate({"image_id": "a", "points": [[0.5, 0.5, True]]})
