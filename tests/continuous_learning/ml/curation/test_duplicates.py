import numpy as np

from continuous_learning.ml.curation.duplicates import duplicate_groups, members_of, similar_groups


def unit(*rows):
    matrix = np.array(rows, dtype=np.float32)
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


def test_duplicate_groups_keep_only_groups_of_two_or_more():
    by_image = {"a": "a", "b": "a", "c": "c", "d": "d", "e": "d"}
    assert members_of(by_image) == {"a": ["a", "b"], "c": ["c"], "d": ["d", "e"]}
    assert duplicate_groups(by_image) == [["a", "b"], ["d", "e"]]


def test_the_similar_band_lists_images_that_join_two_duplicate_groups():
    # a/b are copies (cos ~1), c is alike but not a copy of them (cos ~0.93), d is unrelated
    vectors = unit([1, 0, 0], [1, 0.01, 0], [1, 0.4, 0], [0, 0, 1])
    by_image = {"a": "a", "b": "a", "c": "c", "d": "d"}
    found, skipped = similar_groups(["a", "b", "c", "d"], vectors, by_image, threshold=0.9)
    assert found == [["a", "b", "c"]] and skipped == 0


def test_a_band_group_inside_one_duplicate_group_is_no_finding_and_a_huge_one_is_skipped():
    vectors = unit([1, 0], [1, 0.01], [1, 0.3], [1, 0.31])
    same = {"a": "a", "b": "a", "c": "c", "d": "c"}
    assert similar_groups(["a", "b", "c", "d"], vectors, {"a": "a", "b": "a", "c": "a", "d": "a"}) == ([], 0)
    assert similar_groups(["a", "b", "c", "d"], vectors, same, max_size=3) == ([], 1)
    assert similar_groups([], np.zeros((0, 0), dtype=np.float32), {}) == ([], 0)
