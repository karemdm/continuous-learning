"""Errors of labels, boxes, shapes and requests."""

from continuous_learning.core.errors import AppError, Params


class LabelConflict(AppError):
    """A label was changed by someone else since the client read it (its ``rev`` is not the current one)."""

    def __init__(self, image_id: str, expected: int, current: Params) -> None:
        super().__init__(
            "label_conflict",
            {"image": image_id, "rev": expected, "current_rev": current.get("rev", 0), "current": current},
        )


class LabelProtected(AppError):
    """A bulk acceptance of model guesses may not replace a label that a person made or reviewed."""

    def __init__(self, image_id: str, source: str) -> None:
        super().__init__("label_protected", {"image": image_id, "source": source})


class NoReference(AppError):
    """An image has no reference label to use as an example (or a person already labelled it)."""

    def __init__(self, image_id: str) -> None:
        super().__init__("no_reference", {"image": image_id})


class NotReservable(AppError):
    """An image cannot be kept to measure: it has no label of the person, or it already has a reference."""

    def __init__(self, image_id: str) -> None:
        super().__init__("not_reservable", {"image": image_id})


class LastExample(AppError):
    """Keeping an image to measure would leave a class with no image to teach: it stays an example."""

    def __init__(self, image_id: str, class_id: str) -> None:
        super().__init__("last_example", {"image": image_id, "class": class_id})


class InvalidProvenance(AppError):
    """The provenance of a label is not one that can be stored as a label."""

    def __init__(self, value: str, allowed: str) -> None:
        super().__init__("invalid_provenance", {"value": value, "allowed": allowed})


class BoxInvalid(AppError):
    """A box of a label does not have the expected shape (four finite numbers, a unique id)."""

    def __init__(self, index: int) -> None:
        super().__init__("box_invalid", {"index": index})


class BoxDegenerate(AppError):
    """A box of a label has no area (a side of zero, negative or under one pixel of the image)."""

    def __init__(self, index: int) -> None:
        super().__init__("box_degenerate", {"index": index})


class BoxOutside(AppError):
    """A box of a label lies entirely outside the image (clamping it to the image leaves nothing)."""

    def __init__(self, index: int) -> None:
        super().__init__("box_outside", {"index": index})


class AbsentHasBoxes(AppError):
    """A class marked "not here" on an image has boxes on that image."""

    def __init__(self, class_id: str) -> None:
        super().__init__("absent_has_boxes", {"class": class_id})


class ShapeInvalid(AppError):
    """A polygon or mask of a label does not have the expected shape (pairs of numbers, a kind, one id)."""

    def __init__(self, index: int) -> None:
        super().__init__("shape_invalid", {"index": index})


class ShapeDegenerate(AppError):
    """A polygon or mask of a label has no area (under three vertices or one pixel, an empty mask)."""

    def __init__(self, index: int) -> None:
        super().__init__("shape_degenerate", {"index": index})


class MaskInvalid(AppError):
    """A mask sent for a label is not a PNG or run-length of the size of the image."""

    def __init__(self, index: int) -> None:
        super().__init__("mask_invalid", {"index": index})


class MaskTooLarge(AppError):
    """A PNG sent for one mask is larger than the server takes."""

    def __init__(self, index: int) -> None:
        super().__init__("mask_too_large", {"index": index})


class AbsentHasShapes(AppError):
    """A class marked "not here" on an image has polygons or masks on that image."""

    def __init__(self, class_id: str) -> None:
        super().__init__("absent_has_shapes", {"class": class_id})


class NotMultiLabel(AppError):
    """Several classes were set on an image of a project that takes one class per image."""

    def __init__(self, project_id: str) -> None:
        super().__init__("not_multi_label", {"project": project_id})


class InvalidColor(AppError):
    """A colour is not a ``#rrggbb`` hex value."""

    def __init__(self, value: str) -> None:
        super().__init__("invalid_color", {"value": value})


class InvalidClassOrder(AppError):
    """A new class order does not list every class of the project exactly once."""

    def __init__(self, project_id: str) -> None:
        super().__init__("invalid_class_order", {"project": project_id})


class HostNotAllowed(AppError):
    """The ``Host`` header of a request is not this server (a defence against DNS rebinding)."""

    def __init__(self, host: str) -> None:
        super().__init__("host_not_allowed", {"host": host})


class OriginNotAllowed(AppError):
    """A request that changes data, or reads the API, comes from a page of another site."""

    def __init__(self, origin: str) -> None:
        super().__init__("origin_not_allowed", {"origin": origin})


class RequestTooLarge(AppError):
    """The body of a request is larger than the server reads."""

    def __init__(self) -> None:
        super().__init__("request_too_large")


class InvalidRequest(AppError):
    """The body, query or path of a request does not have the expected shape."""

    def __init__(self, fields: str) -> None:
        super().__init__("invalid_request", {"fields": fields})
