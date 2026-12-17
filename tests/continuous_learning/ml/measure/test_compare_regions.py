import numpy as np

from continuous_learning.ml.measure.compare_regions import shared_codes


def test_the_classes_of_a_map_are_put_in_the_classes_both_versions_know():
    codes = np.array([[-1, 0, 1], [2, 1, 0]])
    mapped = shared_codes(codes, ["a", "b", "c"], {"b": 0, "c": 1})
    assert mapped.tolist() == [[-1, -1, 0], [1, 0, -1]]
