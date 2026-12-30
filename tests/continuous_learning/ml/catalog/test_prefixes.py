from continuous_learning.ml.catalog.families import PREFIXES
from continuous_learning.ml.catalog.prefixes import TEST_PREFIX


def test_the_test_prefix_is_not_the_prefix_of_a_real_functionality():
    assert all(TEST_PREFIX not in prefixes for prefixes in PREFIXES.values())
