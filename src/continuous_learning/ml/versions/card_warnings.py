"""The warnings a version keeps on its card, and the parameters they say the worker changed.

A worker writes ``warning`` lines that do not stop its job (``ml/core/runner.py`` gathers them in
``Outcome.warnings``). The card of a version keeps their number, ``warnings``, and the ones
meant for the person, ``warned``: one entry per code, ``{code, params, count}``, in the order they first came.

- Only the codes of ``KEPT`` are kept, each with the parameters ``KEPT`` names; a value is a number, a
  boolean or a short word, so a path, a message or a secret never reaches a card.
- ``params`` are the ones of the last line of the code (a batch halved twice keeps the size it ended with).
- ``count`` is the number of different lines of the code: an unreadable image read again at every epoch
  counts once, and a batch halved twice counts twice.

A card is never rewritten, so an older card has the number alone; ``shown_warnings`` reads it as
no warning kept. The parameters the person asked stay in ``params`` of the card and of the run;
``params_used`` gives the values the worker used instead, read from the warnings kept (``batch_reduced``
gives ``batch_size``).
"""

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from continuous_learning.core.storage import JsonObject

BATCH_REDUCED = "batch_reduced"
KEPT: dict[str, tuple[str, ...]] = {
    BATCH_REDUCED: ("batch_size", "asked"),  # the batch was halved: the images per batch now, and asked
    "warm_start_skipped": ("reason",),  # the version to start from was not used (``classes``, ``unreadable``)
    "bank_sampled": ("kept", "patches"),  # the bank keeps some of the patches of the examples
    "bad_image": (),  # an image could not be read and was left out; its id is not kept
    "epochs_extended": ("asked", "epochs", "steps"),  # more epochs run than asked, to the minimum
}
USED: dict[str, tuple[str, str]] = {BATCH_REDUCED: ("batch_size", "batch_size")}  # code: (parameter, value)
WORD = re.compile(r"^[a-z][a-z0-9_]{0,39}$")


def safe_value(value: object) -> bool:
    """Tell whether a value of a warning can go on a card.

    Args:
        value: the value.

    Returns:
        True for a boolean, a finite number or a short lowercase word.
    """
    if isinstance(value, bool | int):
        return True
    if isinstance(value, float):
        return value == value and abs(value) != float("inf")
    return isinstance(value, str) and WORD.match(value) is not None


def kept_params(code: str, params: object) -> JsonObject:
    """Keep the parameters of a warning that its code names and whose value is safe.

    Args:
        code: the code of the warning (one of ``KEPT``).
        params: its parameters.

    Returns:
        The parameters kept.
    """
    if not isinstance(params, Mapping):
        return {}
    return {name: params[name] for name in KEPT.get(code, ()) if safe_value(params.get(name))}


def kept_warnings(lines: Sequence[Mapping[str, Any]]) -> list[JsonObject]:
    """Give the warnings of a worker a card keeps: one per code meant for the person.

    Args:
        lines: the fields of each ``warning`` line (and non-fatal ``error`` line), in order.

    Returns:
        ``[{code, params, count}]`` in the order the codes first came.
    """
    seen: dict[str, set[str]] = {}
    last: dict[str, JsonObject] = {}
    for line in lines:
        code = line.get("code")
        if not isinstance(code, str) or code not in KEPT:
            continue
        params = line.get("params")
        seen.setdefault(code, set()).add(json.dumps(params, sort_keys=True, default=str))
        last[code] = kept_params(code, params)
    return [{"code": code, "params": last[code], "count": len(found)} for code, found in seen.items()]


def warning_fields(lines: Sequence[Mapping[str, Any]]) -> JsonObject:
    """Give the fields of a card about the warnings of its worker.

    Args:
        lines: the warnings of the worker (``Outcome.warnings``).

    Returns:
        ``{warnings, warned}``: how many lines came, and the ones kept (``kept_warnings``).
    """
    return {"warnings": len(lines), "warned": kept_warnings(lines)}


def card_warnings(card: Mapping[str, Any]) -> list[JsonObject]:
    """Read the warnings a card kept, checked as when they were written.

    Args:
        card: a version card.

    Returns:
        ``[{code, params, count}]``; empty for a card made before they were kept (it has the number alone).
    """
    found = card.get("warned")
    if not isinstance(found, list):
        return []
    read: list[JsonObject] = []
    for item in found:
        code = item.get("code") if isinstance(item, Mapping) else None
        if not isinstance(code, str) or code not in KEPT:
            continue
        count = item.get("count")
        number = count if isinstance(count, int) and not isinstance(count, bool) and count > 0 else 1
        read.append({"code": code, "params": kept_params(code, item.get("params")), "count": number})
    return read


def params_used(warned: Sequence[Mapping[str, Any]]) -> JsonObject:
    """Give the parameters the worker used instead of the ones asked, from the warnings kept.

    Args:
        warned: the warnings kept (``card_warnings``).

    Returns:
        Parameter to the value used, for example ``{"batch_size": 2}``; empty when nothing changed.
    """
    used: JsonObject = {}
    for item in warned:
        name, key = USED.get(str(item.get("code")), ("", ""))
        params = item.get("params")
        if name and isinstance(params, Mapping) and key in params:
            used[name] = params[key]
    return used


def shown_warnings(card: Mapping[str, Any] | None) -> JsonObject:
    """Give what the screens read about the warnings of a version: the ones kept and the parameters used.

    Args:
        card: a version card, or None for a run without a version.

    Returns:
        ``{warned, params_used}``; ``[]`` and ``{}`` without a card or for a card made before they were kept.
    """
    warned = [] if card is None else card_warnings(card)
    return {"warned": warned, "params_used": params_used(warned)}
