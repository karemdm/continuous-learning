"""The words and groups of annotation types the labels use: provenance, ``via``, states and roles."""

from typing import Literal

from continuous_learning.projects.projects import (
    ANOMALY,
    CLASSIFICATION,
    DETECTION,
    SEGMENTATION,
)

FORMAT_VERSION = 2
LEGACY_VERSION = 1  # a file with only the classification block (what the released versions write)
CLASS_FILTER_MAX = 50  # the most class ids a list or a summary takes in one filter
LABELS_FOLDER = "labels"
# The saved index of classification; another annotation type saves to labels.<type>.index.json
CACHE_FILE = "labels.index.json"
TYPES_KEY = "types"  # the blocks of the annotation types other than classification
# Annotation types whose label is the class of the whole image: only they take a class (set, bulk, import,
# suggestion).
IMAGE_CLASS_TYPES: frozenset[str] = frozenset({CLASSIFICATION, ANOMALY})
# Annotation types a classifier learns (the class of the whole image, trained with the class examples).
CLASSIFIER_TYPES: frozenset[str] = frozenset({CLASSIFICATION})
# Annotation types whose label is a set of boxes: only they take boxes, ``complete`` and ``absent``.
BOX_TYPES: frozenset[str] = frozenset({DETECTION})
# Annotation types whose label is a set of polygons and masks, with ``complete`` and ``absent``.
SHAPE_TYPES: frozenset[str] = frozenset({SEGMENTATION})
# Annotation types whose label is a set of objects: they have the states of boxes (``box_status``).
OBJECT_TYPES: frozenset[str] = BOX_TYPES | SHAPE_TYPES
HUMAN = "human"
CORRECTED = "corrected"
CONFIRMED = "confirmed"
ACCEPTED_BATCH = "accepted_batch"
MODEL = "model"
REJECTED = "rejected"
# Every provenance of D5; only the first four can be the source of a stored label.
SOURCES: tuple[str, ...] = (HUMAN, CORRECTED, CONFIRMED, ACCEPTED_BATCH, MODEL, REJECTED)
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
# What ``Labels.import_class`` did with one image
SET = "set"  # it had no class
REPLACED = "replaced"  # it had another class and the import replaced it
KEPT = "kept"  # it had another class and the import left it
SAME = "same"  # it already had this class
SUGGESTION_KIND = "class"
SUGGESTION_ID = "s1"
HISTORY_MAX = 50  # the most replaced classes the history of an image keeps (the oldest go first)
CLICK = "click"  # ``via`` of a class picked with the pointer on the Label screen
KEY = "key"  # ``via`` of a class picked with a key on the Label screen
EDIT_VIAS: tuple[str, ...] = (CLICK, KEY)  # what a client may say about how a person set or cleared a class
LabelState = Literal["all", "unlabeled", "labeled"]
# What an image of an annotation type of boxes is: marked complete, with at least one box, or neither (empty)
BoxMarks = Literal["complete", "boxes", "empty"]
# The role of an image in the evaluation of a project: what it is for
ROLE_REFERENCE = "reference"  # has a reference label and no person labelled it: it measures
ROLE_SUPPORT = "support"  # has a class: it teaches
ROLE_UNLABELED = "unlabeled"  # nothing yet, or a reference that a person saw and cleared
Role = Literal["reference", "support", "unlabeled"]
