from continuous_learning.ml.curation.leaks import Leak, find_leaks


def test_a_group_with_a_taught_and_a_measure_image_is_a_leak():
    groups = [["b", "a", "c"], ["d", "e"], ["f", "g"]]
    leaks = find_leaks(groups, taught={"a", "d", "e"}, measure={"c", "g"})
    assert leaks == [Leak("a", ("a",), ("c",), ("a", "b", "c"))]


def test_no_taught_or_no_measure_image_is_no_leak():
    assert find_leaks([["a", "b"]], taught={"a", "b"}, measure=set()) == []
    assert find_leaks([["a", "b"]], taught=set(), measure={"a"}) == []
    assert find_leaks([], {"a"}, {"b"}) == []
