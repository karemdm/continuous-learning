import inspect

from continuous_learning.ml.detection.measured_boxes import write_measured_boxes
from continuous_learning.ml.measure import compare, compare_boxes, compare_boxes_cache
from continuous_learning.ml.measure.compare_boxes_cache import (
    compare_key,
    compare_path,
    read_cached,
    write_cached,
)
from continuous_learning.ml.versions.models import reserve_number, write_card
from continuous_learning.projects.evaluate_options import write_leave_out_difficult


def two_versions(project):
    for _ in range(2):
        number = reserve_number(project)
        write_card(project, number, {"type": "detection", "classes": ["cat"]})
        write_measured_boxes(project, number, {"i1": {"boxes": []}})


def test_a_kept_comparison_is_given_back_only_while_its_key_holds(tmp_path):
    two_versions(tmp_path)
    stamps = {"i1": (1, 10)}
    key = compare_key(tmp_path, "detection", 1, 2, stamps)
    assert read_cached(tmp_path, 1, 2, key) is None
    write_cached(tmp_path, 1, 2, key, {"verdict": "better"})
    assert compare_path(tmp_path, 1, 2).name == "1-2.json"
    assert read_cached(tmp_path, 1, 2, key) == {"verdict": "better"}
    assert read_cached(tmp_path, 2, 1, key) is None  # the pair has an order
    assert compare_key(tmp_path, "detection", 1, 2, {"i1": (2, 10)}) != key  # a label changed
    assert compare_key(tmp_path, "detection", 1, 2, stamps, resamples=10) != key
    write_leave_out_difficult(tmp_path, "detection", True)
    assert compare_key(tmp_path, "detection", 1, 2, stamps) != key  # the Evaluate option changed
    write_leave_out_difficult(tmp_path, "detection", False)
    assert compare_key(tmp_path, "detection", 1, 2, stamps) == key
    write_measured_boxes(tmp_path, 2, {"i1": {"boxes": []}, "i2": {"boxes": []}})  # measured again
    assert read_cached(tmp_path, 1, 2, compare_key(tmp_path, "detection", 1, 2, stamps)) is None


def test_a_damaged_cache_file_is_ignored(tmp_path):
    two_versions(tmp_path)
    path = compare_path(tmp_path, 1, 2)
    path.parent.mkdir(parents=True)
    path.write_text("{not json", encoding="utf-8")
    assert read_cached(tmp_path, 1, 2, "k") is None


def test_comparing_never_makes_a_version_current():
    for module in (compare, compare_boxes, compare_boxes_cache):
        assert "write_current" not in inspect.getsource(module)
