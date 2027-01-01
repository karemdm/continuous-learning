"""Labels with provenance and revision: one JSON file per image, never overwritten by a model.

``projects/<id>/labels/<image_id>.json`` holds everything known about one image. An image with nothing yet has
no file (it reads as revision 0). The file is shaped for every annotation type (see below), so adding boxes,
polygons or masks needs no migration::

    {"format_version": 1, "image_id": "a1b2c3d4e5f60718", "rev": 7, "state": "labeled",
     "image_classes": [{"class": "c002", "source": "human", "at": "2026-12-01T10:00:00+00:00",
                        "via": "batch"}],
     "objects": [],
     "suggestions": [{"id": "s1", "kind": "class", "class": "c003", "score": 0.64, "model": 4, "run": "r2"}],
     "rejected_suggestions": [],
     "updated": {"by": "human", "at": "2026-12-01T10:00:00+00:00"}}

- ``image_classes``: the class of the whole image (classification). ``class`` is the stable class id, so
  renaming or recolouring a class never touches a label. Today it has at most one item.
- ``objects``: items with a ``kind`` (``box``, ``polygon``, ``mask``), a ``class`` and a ``source``: the
  label of an annotation type of boxes or of polygons and masks.
- ``source`` is the provenance: ``human``, ``corrected``, ``confirmed`` and ``accepted_batch`` can be
  stored as a label; ``model`` and ``rejected`` only live in ``suggestions`` and ``rejected_suggestions``,
  apart from the labels, so a guess can never replace what a person decided.
- ``rev`` counts the changes to the labels (class or objects). Every write says which ``rev`` it saw; another
  value is a ``label_conflict`` that carries the current label. Writing a suggestion does not change ``rev``,
  so a model job never makes a person's edit fail. ``updated`` is the light history: who (the provenance) and
  when of the last change, and ``via`` how it was made when known (``click`` or ``key`` on the Label screen,
  ``accept``, ``correct``, ``reject`` and ``undo`` of a review, ``batch`` for a selection, ``import`` for an
  imported dataset, ``interpolate`` for the boxes filled between the keyframes of a track).
- ``history`` (only once a class was replaced or cleared): the classes the image had before, oldest first,
  each with who replaced it and when (``{"class", "source", "at", "via"?, "replaced_at", "replaced_by",
  "replaced_via"?}``), so a changed label can always be traced. It keeps the last ``HISTORY_MAX`` items. The
  released versions read only the keys they know, so a format 1 file with a history stays readable by them.
- ``none_answer`` (several classes per image, only while the image is "none of these" and that answered a
  suggestion): ``{"source", "from"}``, the provenance a class keeps, so the review of a round counts it.
- ``state``: ``labeled`` when there is a class or an object, else ``unlabeled``. A cleared label keeps its
  file (and its ``rev``), so a ``rev`` is never reused.

**Annotation types.** Labels belong to an annotation type of the project. The block above (``rev``, ``state``,
``image_classes``, ``objects``, ``suggestions``, ``rejected_suggestions``, ``updated``) is the label of one
annotation type; the root of the file is the block of ``classification`` (the shape of format 1, unchanged)
and every other annotation type has the same block under ``types.<type>``::

    {"format_version": 2, "image_id": "a1b2c3d4e5f60718", "rev": 7, "state": "labeled",
     "image_classes": [...], "objects": [], "suggestions": [], "rejected_suggestions": [], "updated": {...},
     "types": {"detection": {"rev": 2, "state": "labeled", "image_classes": [],
                             "objects": [{"id": "o1", ...}], "suggestions": [], "rejected_suggestions": [],
                             "updated": {...}}}}

**Boxes** (``detection``). Its block holds the boxes in ``objects`` (``boxes.py`` checks them and keeps their
provenance), and two negative signals of the family contract (docs/models/README.md 2.4): ``complete`` (every
object of every class is drawn, so the rest of the image is background) and ``absent`` (class ids marked "not
here"). Both are written only when set, so the other blocks keep their shape; without them a missing box is
unknown, never a negative::

    "types": {"detection": {"rev": 3, "state": "labeled", "objects": [{"id": "o1", "kind": "box", ...}],
                            "complete": true, "absent": ["c004"], ...}}

Each annotation type has its own ``rev``, so editing the boxes of an image never makes a class edit fail with
a conflict. A file without ``types`` is written as format 1, exactly as the released versions write it (and
read by them); a file with the block of another annotation type is written as format 2, which older versions
refuse instead of dropping the block. Reading needs no migration: format 1 is format 2 without ``types``.

**Reference labels.** A label that came with an imported dataset can be kept *to measure* instead of to teach.
It lives in its own optional ``reference`` block of the annotation type (a role, not a provenance), so
``image_classes`` keeps meaning "what the project learns from"::

    "reference": {"class": "c002", "source": "import", "at": "2026-12-01T10:00:00+00:00",
                  "via": "measure_some", "seen_at": "2026-12-02T09:00:00+00:00"}

``via`` is the choice of the import that kept it (``measure_some`` or ``measure_all``); ``seen_at``
appears when a person labels the image: it then leaves the evaluation and the pair (the person's class and the
reference's) feeds the agreement statistic. The support never reads the block, the image stays ``unlabeled``
for the person, and a reference does not change ``rev``. The reference of an annotation type of boxes has no
``class``: it holds the boxes the dataset gave the image in ``objects`` (``{id, kind, class, bbox}``, see
``boxes.reference_objects``) and ``complete`` when the dataset says that all of them are drawn; the Label
screen never shows them, the dataset view of the boxes never reads them and a person who saves the boxes of
the image sets ``seen_at``. A file with a reference is written as format 2 (an
older version refuses it instead of dropping the block); a file without any is byte for byte what the
released versions write.

**Several classes per image.** In a project whose classification type lets an image have several classes
(``Project.multi_label``), ``image_classes`` holds one item per class, each with its own provenance, and
``complete`` with no class means "none of these": the image is labelled with none of the classes. Setting one
class adds it to the others; ``set_classes`` writes the whole set, and the classes it loses go to ``history``.

The support of a training (``derive_support``) is derived from the labels and never stored. The index that
makes counts and filters fast is in ``label_index.py`` (one index per annotation type). Removing an image from
a project removes its label file (every annotation type); a label of an image that the project no longer lists
(a crash between the two steps) is ignored everywhere.
"""

from continuous_learning.labeling.classes.answers import ClassAnswers
from continuous_learning.labeling.classes.drop import SuggestionDrops
from continuous_learning.labeling.classes.imports import ClassImports
from continuous_learning.labeling.classes.moves import ObjectMoves
from continuous_learning.labeling.classes.queries import LabelQueries
from continuous_learning.labeling.classes.suggestions import ClassSuggestions
from continuous_learning.labeling.followed import FollowLabels
from continuous_learning.labeling.shapes.imports import ShapeImports
from continuous_learning.labeling.suggestion_tracks import SuggestionTracks


class Labels(
    ClassAnswers,
    ClassImports,
    LabelQueries,
    ClassSuggestions,
    ShapeImports,
    SuggestionDrops,
    ObjectMoves,
    FollowLabels,
    SuggestionTracks,
):
    """The labels of the annotation types of the projects of a workspace.

    Writes run under the lock of the project (the one that class changes and deletes also use), so a class
    cannot be deleted while a label is being set to it. Labels stay editable while a job runs: only a project
    that is being deleted refuses them (it is gone by the time the lock is free). Every method takes the
    ``annotation_type`` (``classification`` by default); a project without that type gives ``type_not_found``.

    Attributes:
        projects: the project store.
        images: the image store (a label needs an image the project lists).
    """
