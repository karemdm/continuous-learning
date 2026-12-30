"""The checks of the fields of a family manifest and of its parameters schema.

``require``, ``subset`` and ``texts`` read one field of a manifest and raise ``ManifestError`` when it breaks
the contract. ``validate_params`` checks the parameters schema against the subset of JSON Schema the families
use (``integer``, ``number``, ``boolean``, ``string`` with ``enum``, ``minimum``, ``maximum``, ``default``)
plus the ``x-`` keywords (``x-only-with`` names the values of other parameters a parameter is used with);
``value_fits`` tells whether one value is allowed by the schema of a parameter.
"""

from collections.abc import Iterable
from typing import Any

from continuous_learning.core.errors import LANGUAGES, FieldError
from continuous_learning.ml.envs.devices import DEVICE_KINDS

PARAM_TYPES: dict[str, tuple[type, ...]] = {
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "string": (str,),
}
PARAM_KEYS = frozenset(
    {
        "type",
        "enum",
        "minimum",
        "maximum",
        "default",
        "x-label",
        "x-help",
        "x-default-by-device",
        "x-advanced",
        "x-fingerprint",
        "x-tuned",
        "x-auto",
        "x-step",
        "x-enum-labels",
        "x-only-with",
    }
)
FINGERPRINTS = frozenset({"extractor", "config"})


class ManifestError(FieldError):
    """A manifest breaks the contract."""


def require(
    data: dict[str, Any],
    key: str,
    kind: type | tuple[type, ...],
    prefix: str = "",
    error: type[FieldError] = ManifestError,
) -> Any:
    """Read a required field of a given JSON type.

    Args:
        data: the JSON object.
        key: the field.
        kind: the accepted Python types.
        prefix: the path of ``data`` in the file, for the error.
        error: the error raised for a field that is missing or of another type (a manifest's by default).

    Returns:
        The value.

    Raises:
        FieldError: (``error``) if the field is missing or of another type.
    """
    value = data.get(key)
    if value is None or not isinstance(value, kind) or (isinstance(value, bool) and kind is int):
        raise error(prefix + key, "missing or of the wrong type")
    return value


def subset(values: Iterable[Any], allowed: frozenset[str], name: str) -> tuple[str, ...]:
    """Check that every value is one of the allowed strings.

    Args:
        values: the values.
        allowed: what is allowed.
        name: the field, for the error.

    Returns:
        The values as a tuple.

    Raises:
        ManifestError: on a value that is not allowed.
    """
    items = tuple(values)
    for item in items:
        if item not in allowed:
            raise ManifestError(name, f"{item!r} is not one of {sorted(allowed)}")
    return items


def texts(value: Any, name: str) -> dict[str, str]:
    """Check a text given in every language of the app.

    Args:
        value: ``{"pt": ..., "en": ...}``.
        name: the field, for the error.

    Returns:
        The texts.

    Raises:
        ManifestError: if a language is missing or empty.
    """
    if not isinstance(value, dict) or not all(
        isinstance(value.get(lang), str) and value[lang] for lang in LANGUAGES
    ):
        raise ManifestError(name, f"needs a text in {', '.join(LANGUAGES)}")
    return {lang: str(value[lang]) for lang in LANGUAGES}


def value_fits(spec: dict[str, Any], value: Any) -> bool:
    """Tell whether a value is allowed by the schema of one parameter.

    Args:
        spec: the schema of the parameter.
        value: the value.

    Returns:
        True when the type, the ``enum`` and the range allow it; a number with ``x-auto`` also allows None
        (left to the model).
    """
    if value is None and spec.get("x-auto") is True:
        return True
    types = PARAM_TYPES[spec["type"]]
    if not isinstance(value, types) or (isinstance(value, bool) and spec["type"] != "boolean"):
        return False
    if "enum" in spec and value not in spec["enum"]:
        return False
    if "minimum" in spec and value < spec["minimum"]:
        return False
    return not ("maximum" in spec and value > spec["maximum"])


def _enum_labels(spec: dict[str, Any], where: str) -> None:
    """Check the texts of the ``enum`` values: one per value, keyed by the value written as text.

    Args:
        spec: the schema of the parameter.
        where: the field, for the error.

    Raises:
        ManifestError: if there is no ``enum``, a key is not one of its values, or a text misses a language.
    """
    labels = spec["x-enum-labels"]
    if "enum" not in spec or not isinstance(labels, dict) or set(labels) != {str(v) for v in spec["enum"]}:
        raise ManifestError(where, "needs one text for each enum value, keyed by the value")
    for key, value in labels.items():
        texts(value, f"{where}.{key}")


def validate_param(name: str, spec: Any) -> None:
    """Check the schema of one parameter against the allowed subset.

    Args:
        name: the parameter.
        spec: its schema.

    Raises:
        ManifestError: if it uses a keyword or type outside the subset, or a default it does not allow.
    """
    where = f"params.{name}"
    if not isinstance(spec, dict):
        raise ManifestError(where, "is not an object")
    unknown = sorted(set(spec) - PARAM_KEYS)
    if unknown:
        raise ManifestError(where, f"keywords outside the subset: {unknown}")
    if spec.get("type") not in PARAM_TYPES:
        raise ManifestError(f"{where}.type", f"must be one of {sorted(PARAM_TYPES)}")
    if "enum" in spec and (not isinstance(spec["enum"], list) or not spec["enum"]):
        raise ManifestError(f"{where}.enum", "must be a non-empty list")
    if "x-auto" in spec and (spec["x-auto"] is not True or spec["type"] != "number"):
        raise ManifestError(f"{where}.x-auto", "must be true, and only on a number")
    if "x-step" in spec:
        step = spec["x-step"]
        if (
            isinstance(step, bool)
            or not isinstance(step, (int, float))
            or step <= 0
            or spec["type"] != "number"
        ):
            raise ManifestError(f"{where}.x-step", "must be a number above 0, and only on a number")
    for bound in ("minimum", "maximum"):
        if bound in spec and (isinstance(spec[bound], bool) or not isinstance(spec[bound], (int, float))):
            raise ManifestError(f"{where}.{bound}", "must be a number")
    if "default" not in spec or not value_fits(spec, spec["default"]):
        raise ManifestError(f"{where}.default", "missing or not allowed by the schema")
    by_device = spec.get("x-default-by-device", {})
    if not isinstance(by_device, dict):
        raise ManifestError(f"{where}.x-default-by-device", "is not an object")
    for kind, value in by_device.items():
        if kind not in DEVICE_KINDS or not value_fits(spec, value):
            raise ManifestError(f"{where}.x-default-by-device.{kind}", "unknown device or value not allowed")
    texts(spec.get("x-label"), f"{where}.x-label")
    if "x-help" in spec:
        texts(spec["x-help"], f"{where}.x-help")
    if "x-enum-labels" in spec:
        _enum_labels(spec, f"{where}.x-enum-labels")
    if spec.get("x-fingerprint", "config") not in FINGERPRINTS:
        raise ManifestError(f"{where}.x-fingerprint", f"must be one of {sorted(FINGERPRINTS)}")
    for flag in ("x-advanced", "x-tuned"):
        if not isinstance(spec.get(flag, False), bool):
            raise ManifestError(f"{where}.{flag}", "must be true or false")


def validate_params(schema: Any) -> dict[str, Any]:
    """Check a parameters schema.

    Args:
        schema: the ``params`` block.

    Returns:
        The schema.

    Raises:
        ManifestError: if it is not an object schema of allowed parameters.
    """
    if not isinstance(schema, dict) or schema.get("type") != "object":
        raise ManifestError("params", "must be an object schema")
    properties = schema.get("properties", {})
    if not isinstance(properties, dict):
        raise ManifestError("params.properties", "is not an object")
    for name, spec in properties.items():
        validate_param(name, spec)
        _only_with(name, spec, properties)
    return dict(schema)


def _only_with(name: str, spec: dict[str, Any], properties: dict[str, Any]) -> None:
    """Check that a parameter used only with some values of others names parameters and values that exist.

    Args:
        name: the parameter.
        spec: its schema (``x-only-with`` is ``{other parameter: the value it needs}``).
        properties: every parameter of the schema.

    Raises:
        ManifestError: if it is not an object, or names itself, an unknown parameter or a value not allowed.
    """
    where = f"params.{name}.x-only-with"
    needs = spec.get("x-only-with", {})
    if not isinstance(needs, dict):
        raise ManifestError(where, "is not an object")
    for other, value in needs.items():
        if other == name or other not in properties or not value_fits(properties[other], value):
            raise ManifestError(f"{where}.{other}", "unknown parameter or value not allowed")
