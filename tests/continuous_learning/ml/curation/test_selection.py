from types import SimpleNamespace

import pytest

from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.ml.curation import selection
from continuous_learning.ml.curation.regions import RegionNotFound, new_region
from continuous_learning.ml.curation.selection import role_of, selected_ids, summarize


def entry(class_id, suggested=None, reference=None):
    return LabelEntry(
        image_id="x", rev=0, class_id=class_id, source=None, suggested=suggested, reference=reference
    )


def stores(ids=("a", "b", "c", "d")):
    images = SimpleNamespace(active=lambda _: dict.fromkeys(ids))
    labels = SimpleNamespace()
    tasks = SimpleNamespace(
        get=lambda _pid, number: SimpleNamespace(images=("a", "b") if number == 1 else ("c", "d"))
    )
    return images, labels, tasks


def test_a_list_of_ids_keeps_the_active_images_in_import_order_and_the_task_scope(tmp_path):
    images, labels, tasks = stores()
    assert selected_ids(images, labels, tasks, "p1", "classification", ["c", "a", "zz"], None, None) == [
        "a",
        "c",
    ]
    assert selected_ids(images, labels, tasks, "p1", "classification", ["c", "a"], None, 1) == ["a"]


def test_exactly_one_of_ids_and_cluster_is_needed():
    images, labels, tasks = stores()
    for ids, cluster in ((None, None), (["a"], 0)):
        with pytest.raises(InvalidRequest):
            selected_ids(images, labels, tasks, "p1", "classification", ids, cluster, None)


def test_a_cluster_selects_the_images_of_that_cluster_of_the_map(monkeypatch):
    images, labels, tasks = stores()
    seen = {}

    def fake_map(*args):
        seen["args"] = args
        return {"ids": ["a", "b", "c"], "cluster": [0, 1, 1]}

    monkeypatch.setattr(selection, "build_map", fake_map)
    assert selected_ids(images, labels, tasks, "p1", "classification", None, 1, 2) == ["c"]
    assert seen["args"][-1] == 2  # the task scope reaches the map
    assert selected_ids(images, labels, tasks, "p1", "classification", None, 1, None) == ["b", "c"]


def test_the_summary_counts_roles_classes_and_tasks_and_a_reference_stays_blind():
    page = [("a", entry("A")), ("b", entry("B")), ("c", entry(None)), ("d", entry("A")), ("e", None)]
    summary = summarize(page, {"d"}, {"a": 1, "b": 1, "c": 2, "d": 2})
    assert (summary["count"], summary["taught"], summary["measure"], summary["unlabeled"]) == (5, 2, 1, 2)
    assert summary["classes"] == 2 and summary["tasks"] == {"1": 2, "2": 2}
    assert role_of(entry("A"), {"a"}, "a") == "measure" and role_of(None, set(), "x") == "unlabeled"


def test_the_summary_counts_the_images_send_to_review_would_queue():
    # issue #1421 (action bar): Send to review says "None has a suggestion" or how many change
    page = [("a", entry(None, "A")), ("b", entry("B", "A")), ("c", entry(None)), ("d", entry(None, "A", "A"))]
    assert summarize(page, {"d"}, {})["suggested"] == 1  # a labeled one and one kept to measure never count


def test_regions_select_the_union_of_what_they_hold_and_refuse_an_unknown_one(tmp_path):
    images = SimpleNamespace(
        active=lambda _: dict.fromkeys(["a", "b", "c", "d"]),
        projects=SimpleNamespace(path_of=lambda _: tmp_path),
    )
    new_region(tmp_path, None, None, None, None, None, ["a", "b", "gone"])
    new_region(tmp_path, None, None, None, None, None, ["b", "d"])
    both = selected_ids(
        images, SimpleNamespace(), SimpleNamespace(), "p1", "classification", None, None, None, ["r1", "r2"]
    )
    assert both == ["a", "b", "d"]
    with pytest.raises(RegionNotFound):
        selected_ids(
            images, SimpleNamespace(), SimpleNamespace(), "p1", "classification", None, None, None, ["r9"]
        )
