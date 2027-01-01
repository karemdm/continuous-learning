"""The class choices of an import preview and apply, shared by the import routers.

A preview proposes what to do with each name it found (``SuggestionOut``); the apply takes what the person
chose (``ChoiceIn``), turned into the domain's ``ClassChoice`` by ``choices_of``.
"""

from typing import Literal

from pydantic import BaseModel

from continuous_learning.data.importing.classification.labeled_plan import ClassChoice
from continuous_learning.web.api.schemas import Strict

CHOICES_MAX = 20_000


class SuggestionOut(BaseModel):
    """What the preview proposes for a name: an existing class or a new one."""

    action: str
    class_id: str | None
    name: str | None


class ChoiceIn(Strict):
    """What to do with a name found: map it to a class, create a class or ignore it."""

    name: str
    action: Literal["existing", "new", "ignore", "unlabeled"]
    class_id: str | None = None
    new_name: str | None = None


def choices_of(body: list[ChoiceIn]) -> list[ClassChoice]:
    """Turn the choices of a request into the domain's.

    Args:
        body: the choices as received.

    Returns:
        The same choices as ``ClassChoice``.
    """
    return [ClassChoice(item.name, item.action, item.class_id, item.new_name) for item in body]
