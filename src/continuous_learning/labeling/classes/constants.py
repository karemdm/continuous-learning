"""The words and groups of annotation types the labels use: provenance, ``via``, states and roles."""

from typing import Final, Literal

from continuous_learning.projects.project_models import CLASSIFICATION
from continuous_learning.projects.type_specs import types_with_label

FORMAT_VERSION = 2
LEGACY_VERSION = 1  # a file with only the classification block (what the released versions write)
CLASS_FILTER_MAX = 50  # the most class ids a list or a summary takes in one filter
LABELS_FOLDER = "labels"
TYPES_KEY = "types"  # the blocks of the annotation types other than classification
# Annotation types whose label is the class of the whole image: only they take a class (set, bulk, import,
# suggestion).
IMAGE_CLASS_TYPES: frozenset[str] = types_with_label("class")
# Annotation types a classifier learns (the class of the whole image, trained with the class examples).
CLASSIFIER_TYPES: frozenset[str] = frozenset({CLASSIFICATION})
# Annotation types whose label is a set of boxes: only they take boxes, ``complete`` and ``absent``.
BOX_TYPES: frozenset[str] = types_with_label("boxes")
# Annotation types whose label is a set of polygons and masks, with ``complete`` and ``absent``.
SHAPE_TYPES: frozenset[str] = types_with_label("shapes")
# Annotation types whose label is a set of objects: they have the states of boxes (``box_status``).
OBJECT_TYPES: frozenset[str] = BOX_TYPES | SHAPE_TYPES
HUMAN = "human"
CORRECTED = "corrected"
CONFIRMED = "confirmed"
ACCEPTED_BATCH = "accepted_batch"
# The provenances a stored label can have (a suggestion of a model is never a label).
LABEL_SOURCES: tuple[str, ...] = (HUMAN, CORRECTED, CONFIRMED, ACCEPTED_BATCH)
# A person saw and decided these: they are part of the support and a bulk acceptance never replaces them.
REVIEWED_SOURCES: frozenset[str] = frozenset({HUMAN, CORRECTED, CONFIRMED})
UNLABELED = "unlabeled"
LABELED = "labeled"
BATCH = "batch"  # ``via`` of a label set for a whole selection
IMPORT = "import"  # ``via`` of a label that came with an imported dataset (the source is ``human``)
REFERENCE_SOURCE = "import"  # ``source`` of a reference label: it came with an imported dataset
MEASURE_SOME = "measure_some"  # ``via`` of a reference kept after teaching from a few
MEASURE_ALL = "measure_all"  # ``via`` of a reference when every label of the import is kept to measure
MEASURE_HAND = "measure_hand"  # ``via`` of a reference a person made by keeping labelled images to measure
# What ``Labels.import_classes`` did with each image
SET = "set"  # it had no class
REPLACED = "replaced"  # it had another class and the import replaced it
KEPT = "kept"  # it had another class and the import left it
SAME = "same"  # it already had this class
SUGGESTION_KIND = "class"
SUGGESTION_ID = "s1"
DIGITS = 6  # coordinates and measures of a label are rounded to 1e-6, as in the label hash
# A new suggestion that overlaps a rejected box or mask of its class this much is left out
REJECTED_IOU = 0.5
HISTORY_MAX = 50  # the most replaced classes the history of an image keeps (the oldest go first)
LabelState = Literal["all", "unlabeled", "labeled"]
# What an image of an annotation type of boxes is: marked complete, with at least one box, or neither (empty)
BoxMarks = Literal["complete", "boxes", "empty"]
# The role of an image in the evaluation of a project: what it is for
ROLE_TAUGHT: Final = "taught"  # learning learns from it (``filters.teaches``)
ROLE_MEASURE: Final = "measure"  # has a reference label and no person labelled it: it is kept to measure
ROLE_IN_PROGRESS: Final = "in_progress"  # work that does not teach: bulk-accepted, or not marked complete
ROLE_UNLABELED: Final = "unlabeled"  # nothing yet, or a reference that a person saw and cleared
Role = Literal["taught", "measure", "in_progress", "unlabeled"]
# The order in which a group of copies prefers to keep its images: a taught one first
ROLE_ORDER: tuple[Role, ...] = (ROLE_TAUGHT, ROLE_MEASURE, ROLE_IN_PROGRESS, ROLE_UNLABELED)
