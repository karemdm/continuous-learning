"""Request and answer shapes that several routers share.

``Strict`` is the base of every request body, ``TYPE_PATH`` the path of the routes of one type of a project,
and ``IdsOut`` the answer of the routes that change a list of images. Routers import them from here, never
from one another.
"""

from pydantic import BaseModel, ConfigDict

TYPE_PATH = "/projects/{project_id}/types/{annotation_type}"


class Strict(BaseModel):
    """Base of the JSON request bodies: an unknown field or a value of the wrong type is refused.

    The answer is 422 ``invalid_request``: ``true`` or ``"5"`` is not a number, ``1`` or ``"yes"`` is not a
    yes or no, a number is not a text.
    """

    model_config = ConfigDict(extra="forbid", strict=True)


class IdsOut(BaseModel):
    """The ids a trash route changed."""

    ids: list[str]
