from types import SimpleNamespace

import pytest

from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.core.errors_ml import RegionNotFound
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.ml.curation import selection
from continuous_learning.ml.curation.regions import new_region
from continuous_learning.ml.curation.selection import region_ids, selected_ids, summarize


def entry(class_id, suggested=None, reference=None):
    return LabelEntry(
        image_id="x",
        rev=0,
        class_id=class_id,
        source=None if class_id is None else "human",
        suggested=suggested,
        reference=reference,
    )


def stores(ids=("a", "b", "c", "d")):
    images = SimpleNamespace(active=lambda _: dict.fromkeys(ids))
    tasks = SimpleNamespace(
        get=lambda _pid, number: SimpleNamespace(images=("a", "b") if number == 1 else ("c", "d"))
    )
    return images, tasks


def test_a_list_of_ids_keeps_the_active_images_in_import_order_and_the_task_scope(tmp_path):
    images, tasks = stores()
    assert selected_ids(images, tasks, "p1", "classification", ["c", "a", "zz"], None, None) == [
        "a",
        "c",
    ]
    assert selected_ids(images, tasks, "p1", "classification", ["c", "a"], None, 1) == ["a"]


def test_exactly_one_of_ids_and_cluster_is_needed():
    images, tasks = stores()
    for ids, cluster in ((None, None), (["a"], 0)):
        with pytest.raises(InvalidRequest):
            selected_ids(images, tasks, "p1", "classification", ids, cluster, None)


def test_a_cluster_selects_the_images_of_that_cluster_of_the_map(monkeypatch):
    images, tasks = stores()
    seen = {}

    def fake_members(*args):
        seen["args"] = args
        return {"b", "c"}

    monkeypatch.setattr(selection, "cluster_members", fake_members)
    assert selected_ids(images, tasks, "p1", "classification", None, 1, 2) == ["c"]
    assert seen["args"][1:] == ("p1", "classification", 1)  # the cluster, not the whole map
    assert selected_ids(images, tasks, "p1", "classification", None, 1, None) == ["b", "c"]


def test_the_summary_counts_roles_classes_and_tasks_and_a_reference_stays_blind():
    measure = entry(None, reference="C")
    page = [("a", entry("A")), ("b", entry("B")), ("c", entry(None)), ("d", measure), ("e", None)]
    summary = summarize(page, {"a": 1, "b": 1, "c": 2, "d": 2})
    assert (summary["count"], summary["taught"], summary["measure"], summary["unlabeled"]) == (5, 2, 1, 2)
    assert summary["classes"] == ["A", "B"] and summary["tasks"] == {"1": 2, "2": 2}


def test_an_image_whose_objects_are_marked_complete_is_taught_with_the_classes_of_its_objects():
    boxes = LabelEntry(
        image_id="a", rev=1, class_id=None, source=None, boxes=(("A", 2), ("B", 1)), complete=True
    )
    drawing = LabelEntry(image_id="b", rev=1, class_id=None, source=None, boxes=(("C", 1),), objects=1)
    summary = summarize([("a", boxes), ("b", drawing)], {})
    assert (summary["taught"], summary["in_progress"], summary["unlabeled"]) == (1, 1, 0)
    assert summary["classes"] == ["A", "B"]


def test_the_summary_counts_the_images_send_to_review_would_queue():
    # Send to review says "None has a suggestion" or how many change
    page = [("a", entry(None, "A")), ("b", entry("B", "A")), ("c", entry(None)), ("d", entry(None, "A", "A"))]
    assert summarize(page, {})["suggested"] == 1  # a labeled one and one kept to measure never count


def test_regions_select_the_union_of_what_they_hold_and_refuse_an_unknown_one(tmp_path):
    images = SimpleNamespace(
        active=lambda _: dict.fromkeys(["a", "b", "c", "d"]),
        projects=SimpleNamespace(path_of=lambda _: tmp_path),
    )
    new_region(tmp_path, None, None, None, None, None, ["a", "b", "gone"])
    new_region(tmp_path, None, None, None, None, None, ["b", "d"])
    both = selected_ids(images, SimpleNamespace(), "p1", "classification", None, None, None, ["r1", "r2"])
    assert both == ["a", "b", "d"]
    assert region_ids(tmp_path, ["r2", "r1"]) == ["b", "d", "a", "gone"]
    with pytest.raises(RegionNotFound):
        selected_ids(images, SimpleNamespace(), "p1", "classification", None, None, None, ["r9"])
