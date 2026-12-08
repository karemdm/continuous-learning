from continuous_learning.labeling.boxes.box_answers import BoxAnswers
from continuous_learning.labeling.classes.queries import LabelQueries
from continuous_learning.labeling.classes.store import LabelStore
from continuous_learning.labeling.labels import Labels
from continuous_learning.labeling.shapes.shape_answers import ShapeAnswers


def test_labels_has_the_methods_of_every_part():
    assert issubclass(Labels, (LabelStore, LabelQueries, BoxAnswers, ShapeAnswers))
    for name in (
        "get",
        "set_class",
        "set_boxes",
        "set_shapes",
        "review",
        "suggest",
        "list_images",
        "support",
    ):
        assert callable(getattr(Labels, name))


def test_every_method_has_one_definition_along_the_parts():
    owners: dict[str, list[str]] = {}
    for part in Labels.__mro__[1:-1]:
        for name in vars(part):
            if not name.startswith("__"):
                owners.setdefault(name, []).append(part.__name__)
    assert {name: parts for name, parts in owners.items() if len(parts) > 1} == {}
