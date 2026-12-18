r"""A path a person typed or pasted in a dialog: ``TypedPath`` cleans it before a route reads it.

Windows Explorer's "Copy as path" puts double quotes around the path, and a paste can bring spaces or a line
break at the ends. Those are removed, so ``"C:\data\photos"`` reads as ``C:\data\photos``; quotes inside
the path stay.
"""

from typing import Annotated

from pydantic import BeforeValidator, Field

QUOTES = "\"'"


def clean_typed_path(value: object) -> object:
    """Remove the spaces and the matching quotes around a typed path.

    Args:
        value: the value of the field as received.

    Returns:
        The text without spaces at the ends and without one or more pairs of the same quote around it; any
        other value unchanged (the model refuses it).
    """
    if not isinstance(value, str):
        return value
    text = value.strip()
    while len(text) >= 2 and text[0] == text[-1] and text[0] in QUOTES:
        text = text[1:-1].strip()
    return text


TypedPath = Annotated[str, BeforeValidator(clean_typed_path), Field(min_length=1)]
OptionalTypedPath = Annotated[str | None, BeforeValidator(clean_typed_path)]
