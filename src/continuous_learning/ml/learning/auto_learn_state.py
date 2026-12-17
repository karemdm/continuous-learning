"""The state of the automatic learning of a type, as the card of Learn shows it, and its minimum of examples.

A type learns again on its own only above a minimum: ``MIN_SUPPORT`` examples for the classes of whole images,
``MIN_BOX_SUPPORT`` images marked Complete or No object for boxes, polygons and masks, and the Normal images
the anomaly type needs for a threshold.
"""

from dataclasses import dataclass

from continuous_learning.labeling.classes.constants import OBJECT_TYPES
from continuous_learning.ml.embeddings.heads import LIKELY_MIN_SUPPORT
from continuous_learning.ml.learning.state import LearnState
from continuous_learning.projects.project_models import ANOMALY

MIN_SUPPORT = LIKELY_MIN_SUPPORT  # examples a type needs before it learns on its own
MIN_BOX_SUPPORT = 10  # Complete or No object images a type of boxes needs before it learns on its own
DAMAGED = "damaged_file"
OFF = "off"  # the states of ``AutoState``
COUNTING = "counting"
BELOW_MIN = "below_min"
NO_VERSION = "no_version"
QUEUED = "queued"
RUNNING_STATE = "running"
PINNED = "pinned"
NOT_EMBEDDED = "not_embedded"
NO_WEIGHTS = "no_weights"
ERROR = "error"
READY = "ready"


@dataclass(frozen=True)
class AutoState:
    """What the setting is doing now, for the card of Learn.

    Attributes:
        enabled: whether the type learns again on its own.
        every: the new examples that start a learning.
        state: ``off``, ``counting``, ``below_min`` (fewer than ``MIN_SUPPORT`` examples), ``no_version``
            (nobody made the first version yet), ``queued``, ``running``, ``pinned`` (a version was made
            current), ``not_embedded``, ``no_weights``, ``error`` or, only inside a check, ``ready``.
        count: the new examples since the newest version.
        since: the number of the newest version, or None; while a learning waits or runs, the version it
            builds on (the one before ``next``).
        support: the examples now.
        missing: the images without an embedding (``not_embedded``).
        current: the pinned version (``pinned``).
        next: the number the running learning will make (``running``).
        reason: the code of the last failure (``error``).
    """

    enabled: bool
    every: int
    state: str
    count: int = 0
    since: int | None = None
    support: int = 0
    missing: int = 0
    current: int | None = None
    next: int | None = None
    reason: str | None = None


def below_min(annotation_type: str, learn: LearnState) -> bool:
    """Tell whether a type has too few examples to learn on its own.

    Args:
        annotation_type: the annotation type.
        learn: its learn state.

    Returns:
        True when it cannot learn, and below ``MIN_SUPPORT`` examples (classes), ``MIN_BOX_SUPPORT``
        complete images (boxes) or while the anomaly type has fewer than ``MIN_NORMAL`` images labelled Normal
        (its learn state then gives a ``reason``: no threshold, so no suggestion).
    """
    if not learn.can_learn:
        return True
    if annotation_type in OBJECT_TYPES:
        return learn.support < MIN_BOX_SUPPORT
    if annotation_type == ANOMALY:
        return learn.reason is not None
    return learn.support < MIN_SUPPORT
