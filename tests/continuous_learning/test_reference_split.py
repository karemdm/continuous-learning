import pytest

from continuous_learning.reference_split import (
    MEASURE_ALL,
    TEACH_ALL,
    TEACH_SOME,
    Labelled,
    choose_taught,
    default_seed,
)


def items(spec):
    """Labelled images of ``spec``: {class: {group: count}}."""
    found = []
    for class_id, groups in spec.items():
        for group, count in groups.items():
            found.extend(Labelled(f"{class_id}-{group}-{n}", class_id, group) for n in range(count))
    return found


def test_teaching_from_a_few_takes_the_same_number_of_each_class_or_all_of_a_small_class():
    found = items({"c1": {"a": 30}, "c2": {"a": 4}, "c3": {"a": 12}})
    taught = choose_taught(found, TEACH_SOME, 10, 7)
    per_class = {c: sum(1 for i in taught if i.startswith(c)) for c in ("c1", "c2", "c3")}
    assert per_class == {"c1": 10, "c2": 4, "c3": 10}


def test_the_other_two_purposes_teach_with_everything_or_nothing():
    found = items({"c1": {"a": 5}, "c2": {"a": 5}})
    assert choose_taught(found, TEACH_ALL, 1, 7) == {item.image_id for item in found}
    assert choose_taught(found, MEASURE_ALL, 1, 7) == set()


def test_the_draw_is_reproducible_and_does_not_depend_on_the_order_of_the_files():
    found = items({"c1": {"a": 20, "b": 20}, "c2": {"a": 20}})
    first = choose_taught(found, TEACH_SOME, 5, 7)
    assert choose_taught(list(reversed(found)), TEACH_SOME, 5, 7) == first
    assert choose_taught(found, TEACH_SOME, 5, 8) != first  # another seed, another draw


def test_the_examples_of_a_class_are_spread_over_its_groups():
    found = items({"c1": {"a": 50, "b": 50, "c": 50}})
    taught = choose_taught(found, TEACH_SOME, 9, 3)
    groups = {i.split("-")[1] for i in taught}
    assert len(taught) == 9 and groups == {"a", "b", "c"}
    assert sorted(sum(1 for i in taught if f"-{g}-" in i) for g in groups) == [3, 3, 3]
    few = choose_taught(items({"c1": {"a": 1, "b": 20}}), TEACH_SOME, 5, 3)
    assert len(few) == 5 and sum(1 for i in few if "-a-" in i) == 1  # a small group gives what it has


@pytest.mark.parametrize("project", ["p0001", "p0002"])
def test_the_default_seed_is_stable_and_belongs_to_the_project(project):
    assert default_seed(project) == default_seed(project)
    assert 0 <= default_seed(project) < 2**32
    assert default_seed("p0001") != default_seed("p0002")
