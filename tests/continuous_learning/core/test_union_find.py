from continuous_learning.core.union_find import root_of


def test_root_of_follows_a_list_of_indexes_and_halves_the_path() -> None:
    parent = [0, 0, 1, 2]
    assert root_of(parent, 3) == 0
    assert parent[3] == 1


def test_root_of_works_on_a_mapping_of_ids() -> None:
    parent = {"a": "a", "b": "a", "c": "b"}
    assert root_of(parent, "c") == "a"
    assert root_of(parent, "a") == "a"
